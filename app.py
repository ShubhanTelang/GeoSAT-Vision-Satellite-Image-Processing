"""GeoSAT Vision | competition edition. Local-first, explainable planning assistant."""
from __future__ import annotations
import os, uuid, time, json, math, io, zipfile
from dotenv import load_dotenv
from pathlib import Path
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from processor import load_image, rgb_to_data_url, stage_landcover, _classify_landcover, LAND_COVER_COLORS, chatbot_response
from mission_engine import MISSIONS,create_spatial_evidence,make_analytics,rank_mission,render_mission_overlay,csv_for_mission

ROOT=Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')

def gemini_enabled():
    key=os.getenv('GEMINI_API_KEY','').strip()
    return bool(key) and key not in {'PASTE_YOUR_GEMINI_API_KEY_HERE','PASTE_YOUR_REAL_KEY_HERE','your_google_ai_studio_api_key'}
app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=90*1024*1024
UPLOAD=ROOT/'runtime'; UPLOAD.mkdir(exist_ok=True)
JOBS={}
CLASSES=list(LAND_COVER_COLORS)

def context(job):
    v=JOBS.get(job)
    if not v: raise ValueError('Session not found. Please upload the image again.')
    return v

def classify(rgb):
    color,pct,overlay=_classify_landcover(rgb)
    # Exact palette matching avoids a large H×W×6 temporary allocation.
    label=np.full(color.shape[:2],5,dtype=np.uint8)
    for idx, rgb_color in enumerate(LAND_COVER_COLORS.values()):
        label[np.all(color==np.asarray(rgb_color,dtype=np.uint8),axis=2)]=idx
    return label,pct,color,overlay

def summary(p):
    v=sorted(p.items(),key=lambda x:-x[1]); return f"{v[0][0]} is the largest mapped category ({v[0][1]:.1f}%)." if v else ''

def findings(p, metadata):
    out=[]
    if p.get('Snow / Cloud',0)>20: out.append('Bright regions may be cloud or snow. This RGB view cannot reliably distinguish them.')
    if p.get('Water',0)>12 and p.get('Built-up',0)>8: out.append('Water and built-up surfaces coexist in this scene; review drainage buffers using georeferenced data.')
    if p.get('Bare land',0)>20: out.append('Substantial bare-looking cover. Confirm whether it is soil, exposed rock, or construction before intervention.')
    if p.get('Vegetation',0)>30: out.append('Vegetated cover is prominent; protect existing green infrastructure and check seasonal persistence.')
    if metadata.get('raw_band_count',3)>3: out.append('Multiband image supplied. Display-band RGB analysis is provisional; sensor band mapping is required for spectral validation.')
    if not out: out=['The scene contains a mixed land-cover pattern. Review image source, season and local conditions before planning.']
    return out

@app.get('/')
def index(): return render_template('index.html')

@app.get('/api/health')
def health():return jsonify(ok=True,gemini=gemini_enabled(),model=os.getenv('GEMINI_MODEL','gemini-2.5-flash'),port=int(os.getenv('PORT','5000')))

@app.post('/api/analyze')
def analyze():
    f=request.files.get('image')
    if not f or not f.filename:return jsonify(error='Select a satellite image first.'),400
    name=secure_filename(f.filename)
    if Path(name).suffix.lower() not in ['.png','.jpg','.jpeg','.tif','.tiff']:
        return jsonify(error='Use PNG, JPEG, or TIFF.'),400
    uid=uuid.uuid4().hex[:14]
    path=UPLOAD/(uid+'_'+name)
    f.save(path)
    try:
        loaded=load_image(path)
        rgb=loaded.rgb
        # display/visual enhancement only; preserve original band-neutral RGB for classification
        lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
        l,a,b=cv2.split(lab); clahe=cv2.createCLAHE(clipLimit=1.7,tileGridSize=(8,8))
        enhanced=cv2.cvtColor(cv2.merge((clahe.apply(l),a,b)),cv2.COLOR_LAB2RGB)
        denoised=cv2.bilateralFilter(enhanced,5,33,33)
        labels,pct,cmap,overlay=classify(rgb)
        # actual classifier is RGB heuristic, not trained; cloud/snow intentionally grouped
        gray=cv2.cvtColor(denoised,cv2.COLOR_RGB2GRAY)
        edges=cv2.Canny(gray,75,150)
        boundaries=cv2.cvtColor(edges,cv2.COLOR_GRAY2RGB)
        binary=cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
        morphology=cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        height,width=rgb.shape[:2]
        evidence=create_spatial_evidence(labels,CLASSES)
        JOBS[uid]=dict(rgb=rgb,labels=labels,pct=pct,meta=loaded.metadata,evidence=evidence,created=time.time())
        if len(JOBS)>15:
            oldest=sorted(JOBS,key=lambda k:JOBS[k]['created'])[:-15]
            for k in oldest:JOBS.pop(k,None)
        return jsonify(job_id=uid,metadata=loaded.metadata,percentages=pct,analytics=make_analytics(evidence,pct),lead=summary(pct),findings=findings(pct,loaded.metadata),
          quality={'method':'RGB rules-based exploratory classification','validated':False,'ground_sample_distance':'unknown / not assumed',
          'resolution_warning':'The displayed image is resized for responsiveness. Percentages are fractions of the processed image pixels, not verified ground area.',
          'confidence':'Not calibrated; model confidence is intentionally not reported.'},
          stages=[{'title':'Input acquisition','detail':'Validated image and recorded metadata','image':rgb_to_data_url(rgb)},
            {'title':'Balanced enhancement','detail':'CLAHE contrast adjustment','image':rgb_to_data_url(enhanced)},
            {'title':'Edge-preserving smoothing','detail':'Bilateral filter for clearer contours','image':rgb_to_data_url(denoised)},
            {'title':'Object boundaries','detail':'Canny edge preview','image':rgb_to_data_url(boundaries)},
            {'title':'Binary mask','detail':'Otsu threshold and light morphological cleaning','image':rgb_to_data_url(cv2.cvtColor(morphology,cv2.COLOR_GRAY2RGB))},
            {'title':'Land-cover interpretation','detail':'Rules-based colour grouping','image':rgb_to_data_url(overlay)}],
          map=rgb_to_data_url(cmap),overlay=rgb_to_data_url(overlay),original=rgb_to_data_url(rgb))
    except Exception as e:
        return jsonify(error=f'Could not analyze image: {str(e)}'),400
    finally:
        try:path.unlink(missing_ok=True)
        except Exception:pass


@app.get('/api/mission/options')
def mission_options():
    return jsonify(missions={k:{z:v for z,v in val.items() if z!='color'} for k,val in MISSIONS.items()})

@app.post('/api/mission/plan')
def mission_plan():
    data=request.get_json(silent=True) or {}
    try:
        st=context(data.get('job_id'))
        kind=data.get('mission','water_buffer')
        weights=data.get('weights',[55,30,15])
        plan=rank_mission(st['evidence'],kind,weights, data.get('count',5))
        st['mission']=plan
        image=render_mission_overlay(st['rgb'],st['evidence'],plan['ranked'],plan['shortlist'])
        return jsonify(**plan,overlay=rgb_to_data_url(image),width=int(st['rgb'].shape[1]),height=int(st['rgb'].shape[0]))
    except (ValueError,KeyError,TypeError,OverflowError) as e:
        return jsonify(error=str(e)),400

@app.get('/api/mission/export/<job_id>')
def mission_export(job_id):
    try:
        st=context(job_id)
        plan=st.get('mission')
        if not plan: return jsonify(error='Run the GeoAction planner before exporting.'),400
        image=render_mission_overlay(st['rgb'],st['evidence'],plan['ranked'],plan['shortlist'])
        ok,png=cv2.imencode('.png',cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('Could not render the action map.')
        summary_data={'project':'GeoSAT Vision / GeoAction', 'mission':{k:v for k,v in plan.items() if k!='ranked'},
             'source_metadata':st['meta'], 'classification_percentages':st['pct'],
             'evidence_method':'Unvalidated display-RGB classification; 8x8 working-image tiles',
             'geo_reference': 'none assumed; coordinates are working-image pixels only'}
        instructions=(f"GeoAction screening package\n\nMission: {plan['title']}\n"
             "These are IMAGE-GRID cells, not surveyed parcels. Cell R1C1 is top-left.\n"
             "See ranked_sites.csv for coordinates relative to the processed image.\n"
             "The site map has cell overlays and shortlist rank numbers.\n"
             "NO verified location, physical distance, land ownership, suitability, or risk assessment is implied.\n"
             "Verify actual conditions with georeferenced data and a field survey before any intervention.\n")
        payload=io.BytesIO()
        with zipfile.ZipFile(payload,'w',compression=zipfile.ZIP_DEFLATED) as arc:
            arc.writestr('README_FIRST.txt',instructions)
            arc.writestr('ranked_sites.csv',csv_for_mission(plan,st['meta']))
            arc.writestr('action_plan.json',json.dumps(summary_data,indent=2,default=str))
            arc.writestr('priority_zone_map.png',png.tobytes())
        payload.seek(0)
        return send_file(payload,mimetype='application/zip',as_attachment=True,download_name='GeoAction_Evidence_Pack.zip')
    except Exception as e:return jsonify(error=str(e)),404

@app.post('/api/mission/brief')
def mission_brief():
    data=request.get_json(silent=True) or {}
    try:
        st=context(data.get('job_id'))
        plan=st.get('mission')
        if not plan: return jsonify(error='Run GeoAction planning before requesting a brief.'),400
        top=plan['shortlist'][:4]
        question=('Prepare a practical field reconnaissance brief for the current spatial mission. '
            'Use the actual ranked image cell numbers, proportions, and proposed field checks. '
            'Structure as OBSERVED EVIDENCE, SCREENED SITES, FIELD TASKS, DECISION GATES. '
            'Never invent geographic locations, meters, expected climate impact, policies or eligibility. '
            'Keep concise. Mission details: '+json.dumps({
                'name':plan['title'],'goal':plan['goal'],'algorithm':plan['method'],
                'rankings':[{'cell':t['id'],'score':t['score'],'shares':t['shares'],'reasons':t['reasons']} for t in top],
                'warnings':plan['warnings']}))
        text=None; source='Offline rules-based field brief'
        if gemini_enabled():
            try:
                text=gemini_reply(st,'Field reconnaissance',question,[])
                source='Gemini API · scene-grounded field brief'
            except Exception:source='Offline field brief · Gemini unavailable'
        if not text:
            if source.startswith('Gemini API'):source='Offline rules-based field brief'
            lines=[f"MISSION: {plan['title']}",f"PURPOSE: {plan['goal']}","",
                'OBSERVED: RGB class labels and pixel proximity are unvalidated indicators.',
                'FIELD PRIORITIES:']
            for i,t in enumerate(top,1):
                lines.append(f"{i}. {t['id']} (screening score {t['score']}/100; {plan['eligible_class']} {t['usable_share_pct']}%).")
            lines.extend(['', 'FIELD TASKS:',plan['action'],
                 'DECISION GATES: independently verify land cover, access, restrictions, land ownership, seasonal change and physical feasibility before making a site decision.',
                 'Screening scores are relative, not probabilities or validated risk metrics.'])
            text='\n'.join(lines)
        return jsonify(reply=text,source=source)
    except Exception as e:return jsonify(error=str(e)),400

@app.post('/api/gemini/test')
def gemini_test():
    if not gemini_enabled():return jsonify(ok=False,message='No Gemini key configured in .env.'),400
    try:
        # Same path as the actual adviser, to verify model + credential validity.
        import requests
        model=os.getenv('GEMINI_MODEL','gemini-2.5-flash')
        res=requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
             headers={'x-goog-api-key':os.environ['GEMINI_API_KEY'],'Content-Type':'application/json'},
             json={'contents':[{'role':'user','parts':[{'text':'Reply with only: GeoSAT ready'}]}],
                   'generationConfig':{'maxOutputTokens':40}},timeout=18)
        res.raise_for_status()
        return jsonify(ok=True,message=f'Gemini API responded successfully via {model}.')
    except Exception as e:
        # Do not echo auth values or full URLs (potential secrets) back to UI.
        return jsonify(ok=False,message='Gemini request failed. Check your API key, model, network access and quota.',detail_type=type(e).__name__),502


SCENARIOS={
 'restoration':{'name':'Vegetation restoration','from':['Bare land'],'to':'Vegetation','target':1,'description':'Convert suitable bare-looking patches into hypothetical vegetation cover. Soil, tenure and water feasibility remain unverified.'},
 'wetland':{'name':'Riparian buffer restoration','from':['Bare land','Built-up'],'to':'Vegetation','target':1,'description':'Prioritize the currently visible edge of mapped water. This is an illustrative pixel-distance buffer, NOT a legal or physical distance.'},
 'urban':{'name':'Compact development','from':['Bare land'],'to':'Built-up','target':2,'description':'Explore concentrating hypothetical growth on bare-looking areas away from mapped water.'},
}
@app.post('/api/scenario')
def scenario():
    data=request.get_json(silent=True) or {}
    try:
        st=context(data.get('job_id')); kind=data.get('type','restoration'); s=SCENARIOS[kind]
        fraction=max(0,min(25,float(data.get('intensity',8))))
        labels=st['labels']; rgb=st['rgb']; work=labels.copy()
        eligible=np.isin(labels,[CLASSES.index(k) for k in s['from']]); h,w=labels.shape
        water=(labels==CLASSES.index('Water')).astype(np.uint8)
        # spatial plausibility screens, but no real terrain, hydrology or soil analysis
        dist=cv2.distanceTransform((1-water).astype(np.uint8),cv2.DIST_L2,3)
        if kind=='wetland':
            if water.sum()==0:return jsonify(error='No water detected: the riparian scenario cannot be meaningfully shown.'),400
            score=-dist
        elif kind=='urban': score=dist.astype(np.float32)
        else:
            smooth=cv2.GaussianBlur(eligible.astype(np.float32),(0,0),5)
            score=smooth+np.maximum(dist,0)/(max(h,w)*5)
        candidates=np.flatnonzero(eligible)
        count=min(len(candidates),int(round(fraction/100*labels.size)))
        if count:
            scores=score.ravel()[candidates]
            chosen=candidates[np.argpartition(scores,-count)[-count:]] if count<len(candidates) else candidates
            work.ravel()[chosen]=s['target']
        palette=np.array(list(LAND_COVER_COLORS.values()),dtype=np.uint8)
        cmap=palette[work]; overlay=cv2.addWeighted(rgb,.42,cmap,.58,0)
        pct={name:round(float((work==i).sum())*100/work.size,2) for i,name in enumerate(CLASSES)}
        change={k:round(pct[k]-st['pct'][k],2) for k in CLASSES}
        return jsonify(name=s['name'],description=s['description'],image=rgb_to_data_url(overlay),percentages=pct,delta=change,
            affected_pixels=int(count),actual_change_pct=round(count*100/labels.size,2),
            guardrails=['Excludes water and snow/cloud pixels from conversion.','Visual planning hypothesis only; no climate, soils, legal zoning, ownership, hazards or ecosystem impact inputs.',
                        'Changes are illustrated at working-image pixel scale; do not interpret as hectares.','Not a future forecast or a scientifically validated intervention model.'])
    except Exception as e:return jsonify(error=str(e)),400

TOPICS=['Agriculture','Habitation','Flood & water','Forestry','Disaster risk','Conservation','Infrastructure','Tourism']

def local_reply(p,category,question):
    ans=chatbot_response(p,category=category or None,question=question or None)
    if category and not question:
        ans += '\n\nPLANNING NEXT STEP: verify the date/season, local climate, terrain, legal constraints and ground reference samples. Treat RGB classes as provisional.'
    return ans

def gemini_reply(st,category,question,history):
    import requests
    key=os.getenv('GEMINI_API_KEY','')
    if not gemini_enabled():return None
    model=os.getenv('GEMINI_MODEL','gemini-2.5-flash')
    system=("You are GeoAdvisor for GeoSAT Vision, a cautious Earth-observation planning assistant. "
      "You are given ONLY provisional RGB rules-based cover estimates from one image, NOT scientifically validated classification. "
      "Never claim you've accessed current weather, soil maps, local laws or external real-time data. Do not fabricate locations, hectares, dates, sensor band meanings, or predictive accuracy. "
      "Explain implications beyond percentages; distinguish observation, hypothesis, and verification. Give practical DO / AVOID / VERIFY advice. "
      "Cold/snow examples: don't propose tropical crops in snowy terrain. If unknown, explicitly say unknown. "
      "The user may ask questions about one uploaded scene. Be specific to the numeric evidence, concise, and conversational.")
    content={"percentages":st['pct'],"metadata":st['meta'],"category":category,"question":question,
      "recent_turns":(history or [])[-6:],"image_evidence":"RGB heuristic; no location inferred", "mission_context":{k:st.get("mission",{}).get(k) for k in ["title","goal","shortlist","warnings"]} if st.get("mission") else None}
    url=f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    body={'systemInstruction':{'parts':[{'text':system}]},
      'contents':[{'role':'user','parts':[{'text':json.dumps(content,default=str)}]}],
      'generationConfig':{'temperature':0.35,'maxOutputTokens':700}}
    if os.getenv('GEMINI_GROUNDING','0')=='1':
        body['tools']=[{'googleSearch':{}}]
    response=requests.post(url,headers={'x-goog-api-key':key,'Content-Type':'application/json'},json=body,timeout=22)
    response.raise_for_status()
    candidate=response.json()['candidates'][0]
    answer='\n'.join(p['text'] for p in candidate['content']['parts'] if 'text' in p).strip()
    grounded=candidate.get('groundingMetadata',{}).get('groundingChunks',[])
    sources=[]
    for chunk in grounded:
        web=chunk.get('web',{});uri=web.get('uri');title=web.get('title','Source')
        if uri and uri not in [v[1] for v in sources]:sources.append((title,uri))
    if sources:answer+='\n\nWEB SOURCES (verify applicability to your location):\n'+'\n'.join(f'- {title}: {uri}' for title,uri in sources[:4])
    elif os.getenv('GEMINI_GROUNDING','0')=='1':answer+='\n\nNo verifiable web sources were returned for this response.'
    return answer

@app.post('/api/advisor')
def advisor():
    data=request.get_json(silent=True) or {}
    try:
        st=context(data.get('job_id')); category=str(data.get('category',''))[:90]; question=str(data.get('question',''))[:900]
        ans=None; source='Local evidence-based guide'
        if gemini_enabled():
            try:
                ans=gemini_reply(st,category,question,data.get('history',[])); source='Gemini API · contextual AI response'
            except Exception:
                source='Local guide · Gemini unavailable'
        if not ans:ans=local_reply(st['pct'],category,question)
        return jsonify(reply=ans,source=source)
    except Exception as e:return jsonify(error=str(e)),400

@app.get('/api/report/<job_id>')
def report(job_id):
    try:
        st=context(job_id)
        return jsonify(project='GeoSAT Vision • Decision Intelligence',metadata=st['meta'],percentages=st['pct'],findings=findings(st['pct'],st['meta']),
          disclaimer='Exploratory RGB rules-based estimates; not ground-truth validated. Scenario Lab illustrates changes, not forecasts.')
    except Exception as e:return jsonify(error=str(e)),404

if __name__=='__main__':app.run(host='127.0.0.1',port=int(os.getenv('PORT','5000')),debug=False,threaded=True)
