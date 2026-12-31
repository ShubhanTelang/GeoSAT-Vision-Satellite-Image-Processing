/* GeoAction: visual analytics and explainable geospatial field-screening UX.
   Works offline; Gemini is optional, server-side only. */
(()=>{
'use strict';
const byId=id=>document.getElementById(id);
const COLORS={'Water':'#2a7ed6','Vegetation':'#31974f','Built-up':'#bbbbbb','Bare land':'#c69149','Snow / Cloud':'#ecf4f8','Shadow / Other':'#454c58'};
const goals={
 water_buffer:'Screen existing vegetated image regions beside mapped water for shoreline and drainage-buffer protection surveys.',
 urban_canopy:'Prioritize built-looking regions with lower green cover for on-site shade and tree planting feasibility checks.',
 land_restoration:'Locate bare-looking pockets and screen ecological adjacency before surveying possible planting sites.',
 habitat_watch:'Prioritize green-looking regions for local biodiversity observation and disturbance monitoring.'
};
let evidence=null,plan=null,activeCell=null;
const notify=msg=>typeof toast==='function'?toast(msg):alert(msg);
function numeric(v,d=1){return Number(v||0).toFixed(d)}
function newEl(tag,cls,text){const x=document.createElement(tag);if(cls)x.className=cls;if(text!==undefined)x.textContent=text;return x}
function classChip(name,pct){const row=newEl('div','heat-share');const dot=newEl('i');dot.style.background=COLORS[name]||'#888';row.append(dot,newEl('span','',name),newEl('b','',`${numeric(pct)}%`));return row}
function renderAnalytics(d){
 evidence=d.analytics;
 const entries=Object.entries(d.percentages);
 let upto=0;const stops=[];
 for(const [name,p] of entries){const a=upto;upto+=p;stops.push(`${COLORS[name]} ${a}% ${upto}%`)}
 byId('landDonut').style.background=`conic-gradient(${stops.join(',')})`;
 byId('donutLegend').replaceChildren();
 entries.forEach(([name,p])=>byId('donutLegend').append(classChip(name,p)));
 byId('stripProfile').replaceChildren();
 evidence.profiles.forEach(row=>{
    const holder=newEl('div','strip-row');holder.append(newEl('span','strip-label',row.label));
    const bar=newEl('div','strip-bar');
    for(const [name,p] of Object.entries(row.shares)){
      const span=newEl('div','strip-seg');span.style.width=`${p}%`;span.style.background=COLORS[name];
      span.title=`${name}: ${numeric(p)}%`;bar.append(span);
    }
    holder.append(bar);byId('stripProfile').append(holder);
 });
 const select=byId('heatClass');select.replaceChildren();
 Object.keys(COLORS).forEach(name=>{const option=newEl('option','',name);option.value=name;select.append(option)});
 select.value='Vegetation';
 drawHeat();
}
function drawHeat(){
 if(!evidence)return;
 const name=byId('heatClass').value;
 const grid=byId('heatGrid');grid.replaceChildren();grid.style.gridTemplateColumns=`repeat(${evidence.cols},minmax(0,1fr))`;
 const [r,g,b]=(COLORS[name].match(/[0-9a-f]{2}/gi)||[]).map(v=>parseInt(v,16));
 evidence.tiles.forEach(t=>{
  const level=t.shares[name]/100;
  const cell=newEl('button','heat-cell',t.id);
  cell.type='button';cell.title=`${t.id} • ${name}: ${numeric(t.shares[name])}%`;
  cell.style.backgroundColor=`rgba(${r},${g},${b},${(0.1+level*.87).toFixed(3)})`;
  cell.style.color=level>.60&&name!=='Snow / Cloud'?'white':'#17343b';
  if(activeCell===t.id)cell.classList.add('is-active');
  cell.addEventListener('click',()=>{activeCell=t.id;updateHeatInspector(t,name);drawHeat()});grid.append(cell);
 });
 const selected=evidence.tiles.find(t=>t.id===activeCell);
 if(selected)updateHeatInspector(selected,name);
 else{
   const high=[...evidence.tiles].sort((a,b)=>b.shares[name]-a.shares[name])[0];
   if(high){activeCell=high.id;updateHeatInspector(high,name);const b=[...grid.children].find(n=>n.textContent===high.id);if(b)b.classList.add('is-active')}
 }
}
function updateHeatInspector(tile,name){
 const inspector=byId('heatInspector');inspector.replaceChildren();
 inspector.append(newEl('span','inspector-kicker',`IMAGE CELL / ${tile.id}`),newEl('h4','',`${numeric(tile.shares[name])}% ${name}`));
 const whole=analysis?.percentages?.[name]||0;
 inspector.append(newEl('p','',`Whole image: ${numeric(whole)}% · Difference: ${tile.shares[name]-whole>=0?'+':''}${numeric(tile.shares[name]-whole)} percentage points.`));
 Object.entries(tile.shares).forEach(([k,v])=>inspector.append(classChip(k,v)));
 inspector.append(newEl('p','micro-note','Image grid reference only. This is not a surveyed site or a verified geographic coordinate.'));
}
function normalizedWeights(){const ids=['opWeight','spWeight','clWeight'];return ids.map(k=>Number(byId(k).value))}
function setButtonBusy(btn,busy,text){btn.disabled=busy;btn.textContent=text}
async function runMission(){
 if(!job){notify('Analyze a satellite image first.');return}
 const btn=byId('missionBtn');setButtonBusy(btn,true,'Screening all 64 zones…');
 try{
  const req={job_id:job,mission:byId('missionType').value,count:Number(byId('zoneCount').value),weights:normalizedWeights()};
  const res=await fetch('/api/mission/plan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(req)});
  const d=await res.json();if(!res.ok)throw Error(d.error||'Could not screen this image.');
  plan=d;const map=byId('missionOutput');map.replaceChildren();
  const head=newEl('div','map-heading');head.append(newEl('b','',d.title),newEl('small','',`${d.eligible_count} eligible cells · ${d.selected_count} priority zones`));map.append(head);
  const wrap=newEl('div','mission-map-wrap');const img=newEl('img','mission-map');img.id='missionMap';img.alt='Selected image cells highlighted on a satellite image';img.src=d.overlay;wrap.append(img);
  const focus=newEl('div','mission-map-focus');focus.id='missionMapFocus';wrap.append(focus);
  wrap.addEventListener('click',e=>{
     const rect=img.getBoundingClientRect();if(!rect.width||!rect.height)return;
     const col=Math.max(0,Math.min(7,Math.floor((e.clientX-rect.left)/rect.width*8)));
     const row=Math.max(0,Math.min(7,Math.floor((e.clientY-rect.top)/rect.height*8)));
     selectZone(`R${row+1}C${col+1}`);
  });map.append(wrap);
  map.append(newEl('p','map-footnote','Tap any grid cell to inspect its actual values. Mint numbered cells are selected priorities; gold is the inspected cell.'));
  byId('missionResults').classList.remove('hidden');
  byId('planTitle').textContent=d.title;
  byId('planSummary').textContent=`${d.selected_count} top-ranked zones / ${d.eligible_count} eligible cells · ${numeric(d.screened_share_pct)}% of image pixels fall inside shortlisted cells. This is screening coverage, not intervention coverage.`;
  byId('missionBriefBox').classList.add('hidden');
  byId('missionBriefBox').replaceChildren();
  renderShortlist();
  if(d.shortlist.length){selectZone(d.shortlist[0].id)}else{byId('priorityInspector').textContent='No qualifying cells were found. Select a different mission or use clearer imagery.'}
  notify(d.shortlist.length?'GeoAction ranked the image zones.':'No qualifying cells for this mission.');
 }catch(err){notify(err.message)}finally{setButtonBusy(btn,false,'Find priority zones ↗');if(job)btn.disabled=false}
}
function renderShortlist(){
 const list=byId('priorityList');list.replaceChildren();
 if(!plan)return;
 list.append(newEl('div','inspector-kicker',`RANKED SHORTLIST · ${plan.selected_count} OF ${plan.eligible_count} ELIGIBLE`));
 plan.shortlist.forEach((t,i)=>{
  const btn=newEl('button','rank-card'+(t.id===activeCell?' selected':''));btn.type='button';
  const mark=newEl('span','rank-number',String(i+1));
  const middle=newEl('span','rank-info');middle.append(newEl('b','',`Cell ${t.id}`),newEl('small','',`${plan.eligible_class}: ${numeric(t.usable_share_pct)}%`));
  const score=newEl('strong','rank-score',`${numeric(t.score)} / 100`);
  btn.append(mark,middle,score);btn.addEventListener('click',()=>selectZone(t.id));list.append(btn);
 });
}
function selectZone(id){
 activeCell=id;const t=plan?.ranked.find(k=>k.id===id);const raw=evidence?.tiles.find(k=>k.id===id);
 if(!raw)return;
 const el=byId('priorityInspector');el.replaceChildren();
 const idx=plan.shortlist.findIndex(p=>p.id===id);
 el.append(newEl('span','inspector-kicker',`CELL ${id} · ${idx>=0?'SHORTLIST RANK '+(idx+1):'OTHER SCREENED AREA'}`));
 el.append(newEl('h3','',t?`${numeric(t.score)} / 100 screening score`:'Outside this mission’s eligibility screen'));
 el.append(newEl('p','',t?`Eligible-class share: ${numeric(t.usable_share_pct)}%. This relative ranking is computed from transparent heuristic criteria; it is not a probability of real-world success.`:'This image cell does not pass this mission’s minimum visible-cover / spatial relevance checks.'));
 const metrics=newEl('div','score-bars');
 if(t)Object.entries(t.scores).forEach(([name,val])=>{
    const line=newEl('div','score-line');line.append(newEl('div','score-label',`${name} · ${numeric(val)}`));
    const track=newEl('div','score-track');const fill=newEl('span');fill.style.width=`${val}%`;track.append(fill);line.append(track);metrics.append(line);
 });
 el.append(metrics);
 el.append(newEl('b','inspector-subtitle','CELL LAND COVER'));
 Object.entries(raw.shares).filter(([name,v])=>v>0.2).sort((a,b)=>b[1]-a[1]).forEach(([name,pct])=>el.append(classChip(name,pct)));
 el.append(newEl('b','inspector-subtitle','REQUIRED ON-SITE CHECK'));
 el.append(newEl('p','',plan.action));
 const focus=byId('missionMapFocus');const bbox=raw.bbox;
 if(focus){focus.style.display='block';focus.style.left=`${100*bbox[0]/plan.width}%`;focus.style.top=`${100*bbox[1]/plan.height}%`;
   focus.style.width=`${100*(bbox[2]-bbox[0])/plan.width}%`;focus.style.height=`${100*(bbox[3]-bbox[1])/plan.height}%`}
 renderShortlist();
}
window.resetGeoAction=()=>{
 evidence=null;plan=null;activeCell=null;
 byId('missionBtn').disabled=true;byId('missionResults').classList.add('hidden');
 byId('missionOutput').innerHTML='<div class="mission-empty"><span>⌖</span><h3>Ready for a new image</h3><p>Complete scene analysis to enable spatial prioritization.</p></div>';
};
window.onGeoAnalysis=d=>{
 plan=null;activeCell=null;byId('missionBtn').disabled=false;
 byId('missionResults').classList.add('hidden');
 byId('missionOutput').innerHTML='<div class="mission-empty"><span>⊞</span><h3>64 grid cells ready to screen</h3><p>Choose your mission, adjust the criterion weights, and find priority zones using actual scene evidence.</p><div class="empty-mini"><span>Custom weights</span><span>Ranked shortlist</span><span>Exportable field plan</span></div></div>';
 renderAnalytics(d);
};
byId('heatClass').addEventListener('change',()=>{activeCell=null;drawHeat()});
byId('missionType').addEventListener('change',()=>{byId('missionGoal').textContent=goals[byId('missionType').value]});
['opWeight','spWeight','clWeight','zoneCount'].forEach(id=>{
 byId(id).addEventListener('input',()=>{byId(id+'Val').textContent=byId(id).value});
});
byId('missionBtn').addEventListener('click',runMission);
byId('missionExport').addEventListener('click',()=>{if(job&&plan)window.location.href='/api/mission/export/'+job});
byId('missionBrief').addEventListener('click',async()=>{
 if(!job||!plan)return;const btn=byId('missionBrief');btn.disabled=true;btn.textContent='Drafting site brief…';
 const box=byId('missionBriefBox');box.classList.remove('hidden');box.textContent='Preparing a grounded reconnaissance checklist…';
 try{const res=await fetch('/api/mission/brief',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({job_id:job})});const d=await res.json();if(!res.ok)throw Error(d.error||'Brief failed');
   box.replaceChildren(newEl('span','inspector-kicker',d.source),newEl('p','',d.reply));
 }catch(e){box.textContent=e.message}finally{btn.disabled=false;btn.textContent='✦ Draft field brief'}
});
byId('geminiTest').addEventListener('click',async()=>{
 const b=byId('geminiTest');b.disabled=true;byId('geminiTestStatus').textContent='Testing server connection…';
 try{const res=await fetch('/api/gemini/test',{method:'POST'});const data=await res.json();byId('geminiTestStatus').textContent=data.message;byId('geminiTestStatus').className=data.ok?'test-pass':'test-fail'}
 catch(e){byId('geminiTestStatus').textContent='Connection check could not complete.'}
 finally{b.disabled=false}
});
})();
