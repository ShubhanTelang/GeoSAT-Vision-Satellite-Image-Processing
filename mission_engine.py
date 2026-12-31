"""Explainable raster-cell screening. Never treats RGB categories as validated maps.

Mission ranking uses aggregate land-cover and pixel-space proximity measures,
not remotely sourced roads, hydrology, terrain, crop data or ML forecasts.
"""
from __future__ import annotations
import csv
import io
import json
import math
from typing import Any
import cv2
import numpy as np

GRID_ROWS = 8
GRID_COLS = 8
MISSIONS = {
    'urban_canopy': {
        'title': 'Urban cooling opportunity',
        'goal': 'Screen built-looking places with limited vegetation for field checks on shade and planting potential.',
        'action': 'Verify surface type, public access, underground services, and planting space.',
        'eligible': 'Built-up',
        'color': (27, 193, 170),
    },
    'water_buffer': {
        'title': 'Water-edge protection',
        'goal': 'Find vegetated land close to mapped water for shoreline / drainage-buffer protection checks.',
        'action': 'Verify the actual shoreline, land ownership, buffer rules, erosion and habitat conditions.',
        'eligible': 'Vegetation',
        'color': (49, 171, 231),
    },
    'land_restoration': {
        'title': 'Bare-land restoration',
        'goal': 'Find bare-looking pockets near existing vegetation for possible restoration site surveys.',
        'action': 'Verify soil, access, land use, seasonal imagery, water supply and legal permission.',
        'eligible': 'Bare land',
        'color': (227, 177, 92),
    },
    'habitat_watch': {
        'title': 'Habitat monitoring',
        'goal': 'Identify vegetated image regions near water or other green areas for ground monitoring.',
        'action': 'Check biodiversity, species, protected status, disturbances and seasonal persistence.',
        'eligible': 'Vegetation',
        'color': (119, 208, 113),
    }
}


def _dist(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance (in working-image pixels) to the nearest True pixel."""
    if not np.any(mask):
        return np.full(mask.shape, float(max(mask.shape)), dtype=np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)


def _norm01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def create_spatial_evidence(labels: np.ndarray, classes: list[str], rows: int = GRID_ROWS, cols: int = GRID_COLS) -> dict:
    h, w = labels.shape
    yi = np.linspace(0, h, rows + 1, dtype=int)
    xi = np.linspace(0, w, cols + 1, dtype=int)
    idx = {k: classes.index(k) for k in classes}
    water = labels == idx['Water']
    urban = labels == idx['Built-up']
    vegetation = labels == idx['Vegetation']
    near_scale = max(8, min(h / rows, w / cols) * 0.65)
    dist_w = _dist(water)
    dist_u = _dist(urban)
    dist_v = _dist(vegetation)
    tiles = []
    for r in range(rows):
        for c in range(cols):
            x0, y0, x1, y1 = int(xi[c]), int(yi[r]), int(xi[c+1]), int(yi[r+1])
            sub = labels[y0:y1, x0:x1]
            counts = np.bincount(sub.ravel(), minlength=len(classes))
            composition = {name: round(100 * int(counts[k]) / sub.size, 2) for k, name in enumerate(classes)}
            # Contact measure is sampled only for land, not inside bodies of water.
            land = (~water[y0:y1, x0:x1])
            water_contact = (dist_w[y0:y1, x0:x1] < near_scale) & land
            edge_exposure = float(water_contact.mean())
            tile = dict(id=f'R{r+1}C{c+1}', row=r, col=c, bbox=[x0,y0,x1,y1],
                center_px=[round((x0+x1)/2,1),round((y0+y1)/2,1)], pixel_count=int(sub.size),
                shares=composition, dominance=max(composition,key=composition.get),
                land_share=round(100*float(land.mean()),2),
                water_contact=round(edge_exposure,4),
                water_near=round(float(np.exp(-dist_w[y0:y1,x0:x1] / near_scale).mean()),4),
                built_near=round(float(np.exp(-dist_u[y0:y1,x0:x1] / near_scale).mean()),4),
                vegetation_near=round(float(np.exp(-dist_v[y0:y1,x0:x1] / near_scale).mean()),4))
            tiles.append(tile)
    return {'rows':rows,'cols':cols,'size':[w,h], 'tiles':tiles}


def make_analytics(evidence: dict, percentages: dict[str,float]) -> dict:
    tiles = evidence['tiles']
    # Show a spatial transect using category share per horizontal strip.
    profiles = []
    for row in range(evidence['rows']):
        items = [v for v in tiles if v['row']==row]
        weights = sum(v['pixel_count'] for v in items)
        profile = {k:round(sum(v['shares'][k]*v['pixel_count'] for v in items)/weights,2) for k in percentages}
        profiles.append({'label':f'Band {row+1}','shares':profile})
    return dict(rows=evidence['rows'],cols=evidence['cols'],
       tiles=[{k:v for k,v in tile.items() if k in {'id','row','col','bbox','shares','dominance','water_contact'}} for tile in tiles],
       profiles=profiles,
       total_pixels=evidence['size'][0]*evidence['size'][1],
       description='Each grid cell summarizes actual processed image pixels; rows are image strips, not geographic latitude bands.')


def _components(tile: dict, mission: str) -> tuple[float,float,float]:
    s = {k: v/100. for k,v in tile['shares'].items()}
    built, green, bare, water = (s[k] for k in ['Built-up','Vegetation','Bare land','Water'])
    clarity = _norm01(1 - s['Snow / Cloud'] - s['Shadow / Other'])
    if mission == 'urban_canopy':
        opportunity = built * (1-.55*green)
        relevance = (.55*tile['built_near']+.45*(1-green))
        safety = clarity * (1-water)
        eligible = built >= .025
    elif mission == 'water_buffer':
        # Both existing vegetation and proximity to mapped water are required.
        opportunity = green * (1-water)
        relevance = tile['water_contact']*.80 + tile['water_near']*.20
        safety = clarity * (1-.45*built)
        eligible = green >= .08 and tile['water_contact'] >= .01 and (1-water) >= .15
    elif mission == 'land_restoration':
        opportunity = bare
        relevance = .70*tile['vegetation_near']+.30*(1-water)
        safety = clarity * (1-built) * (1-water)
        eligible = bare >= .008
    else:
        opportunity = green
        relevance = .55*tile['vegetation_near']+.45*tile['water_near']
        safety = clarity * (1-built)
        eligible = green >= .10
    return (_norm01(opportunity),_norm01(relevance),_norm01(safety)) if eligible else (0.,0.,0.)


def rank_mission(evidence: dict, mission: str, weights: list[float], top_n: int = 5) -> dict:
    if mission not in MISSIONS: raise ValueError('Unrecognized mission type.')
    if not isinstance(weights,list) or len(weights)!=3: raise ValueError('Three priority weights are required.')
    wts=[max(0.,min(100.,float(w))) for w in weights]
    den=sum(wts)
    if den<.0001:raise ValueError('At least one priority weight must be greater than zero.')
    wts=[w/den for w in wts]
    top_n=max(1,min(10,int(top_n)))
    ranked=[]
    for t in evidence['tiles']:
        op,re,cl=_components(t,mission)
        if op == re == cl == 0.:continue
        score=100*(op*wts[0]+re*wts[1]+cl*wts[2])
        share=t['shares'][MISSIONS[mission]['eligible']]
        record={k:t[k] for k in ('id','row','col','bbox','center_px','pixel_count','shares','dominance','water_contact')}
        record.update(score=round(score,1),
          scores={'Opportunity':round(100*op,1),'Spatial relevance':round(100*re,1),'Evidence clarity':round(100*cl,1)},
          usable_share_pct=share,
          reasons=[f"{MISSIONS[mission]['eligible']}: {share:.1f}% of this image cell",
                   f"Water-edge proximity indicator: {100*t['water_contact']:.1f}% of cell pixels",
                   f"Evidence clarity indicator: {100*cl:.1f}/100 (proxy only)"],
          next_step=MISSIONS[mission]['action'])
        ranked.append(record)
    ranked.sort(key=lambda p:(-p['score'],-p['usable_share_pct'],p['id']))
    picked=ranked[:top_n]
    total=sum(t['pixel_count'] for t in picked)
    return {
        'mission':mission,'title':MISSIONS[mission]['title'],'goal':MISSIONS[mission]['goal'],
        'action':MISSIONS[mission]['action'],'eligible_class':MISSIONS[mission]['eligible'],
        'normalized_weights':[round(w*100,1) for w in wts], 'requested_count':top_n,
        'eligible_count':len(ranked),'selected_count':len(picked), 'ranked':ranked,
        'shortlist':picked,'screened_share_pct':round(100*total/(evidence['size'][0]*evidence['size'][1]),2),
        'unit':'working-image grid cells, not cadastral parcels',
        'method':'Weighted multi-criteria screening of 8×8 raster-grid cells using RGB class fractions, pixel-space distance transforms and clarity exclusions.',
        'warnings':['Candidate cells are not property parcels or verified development sites.',
            'Rankings are sensitive to provisional RGB classification, scene season, grid size and weights.',
            'Distance indicators are measured in image pixels, not meters.',
            'No roads, slope, zoning, ownership, DEM, flood depth or field validation are included.']}


def render_mission_overlay(rgb: np.ndarray, evidence:dict, ranked:list[dict], shortlist:list[dict], active_id: str|None = None) -> np.ndarray:
    canvas=rgb.copy()
    chosen={t['id']:i+1 for i,t in enumerate(shortlist)}
    for t in evidence['tiles']:
        x0,y0,x1,y1=t['bbox']
        selected=t['id'] in chosen
        rect_color=(31,222,189) if selected else (229,240,236)
        cv2.rectangle(canvas,(x0,y0),(x1-1,y1-1),rect_color,2 if selected else 1,cv2.LINE_AA)
        if selected:
            tint=canvas[y0:y1,x0:x1].copy()
            overlay=np.zeros_like(tint); overlay[:]=(14,115,100)
            canvas[y0:y1,x0:x1]=cv2.addWeighted(tint,0.72,overlay,0.28,0)
            cv2.rectangle(canvas,(x0+2,y0+2),(x0+30,y0+25),(8,48,44),-1)
            cv2.putText(canvas,str(chosen[t['id']]),(x0+9,y0+20),cv2.FONT_HERSHEY_SIMPLEX,.52,(240,255,255),2,cv2.LINE_AA)
        if active_id==t['id']:
            cv2.rectangle(canvas,(x0+1,y0+1),(x1-2,y1-2),(255,221,97),3,cv2.LINE_AA)
    return canvas


def csv_for_mission(plan:dict, metadata:dict) -> str:
    out=io.StringIO(newline='')
    writer=csv.writer(out)
    writer.writerow(['GeoSAT Vision / GeoAction • FIELD SCREENING ONLY'])
    writer.writerow(['Mission',plan['title']]);writer.writerow(['Image',metadata.get('filename','')])
    writer.writerow(['Method',plan['method']]);writer.writerow(['Status','UNVALIDATED; verify on the ground'])
    writer.writerow([])
    writer.writerow(['Rank','Image cell','Score / 100','Center X (px)','Center Y (px)','Pixels in cell','Eligible class','Eligible class (%)','Water-edge contact proxy (%)','Opportunity','Spatial relevance','Evidence clarity','Field verification task'])
    for i,t in enumerate(plan['shortlist'],1):
        writer.writerow([i,t['id'],t['score'],*t['center_px'],t['pixel_count'],plan['eligible_class'],t['usable_share_pct'],round(100*t['water_contact'],1),t['scores']['Opportunity'],t['scores']['Spatial relevance'],t['scores']['Evidence clarity'],t['next_step']])
    writer.writerow([]);writer.writerow(['WARNINGS'] )
    for v in plan['warnings']:writer.writerow([v])
    return '\ufeff'+out.getvalue()
