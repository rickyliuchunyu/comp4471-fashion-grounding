"""Frozen pattern-set ablation: same training-side panel chooses each model's threshold."""
import json,pickle,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
RUN=Path(__file__).resolve().parent
PREV=RUN.parent/'20261201-pattern-set-r01'
ROOT=Path('/root/autodl-tmp/fashion-grounding')
sys.path[:0]=[str(PREV),str(ROOT/'workspaces/grounding/src')]
from prepare import load,dump,digest,G
from baseline import FrozenBaseline
from model import PatternAdapter
from metrics import _prepare,_choose_threshold,evaluate_experiment
from s0_eval import summarize, ARCH
from depth_models import build_model
from wide_models import build_wide
from fashion_grounding.grounding.inputs import crop_regions
from fashion_grounding.grounding.binding import binding_geometry
from fashion_grounding.encoders.siglip import SiglipEncoder
torch.set_num_threads(2)
plan=load(PREV/'plan.json')
adapter=PatternAdapter.load(PREV/'adapter.npz')
with np.load(PREV/'text.npz') as z:texts=dict(zip(z['keys'],z['features']))
with np.load(PREV/'visual.npz') as z:visual=dict(zip(z['keys'],z['features']))
with np.load(PREV/'geometry.npz') as z:geom=dict(z)
base={}
variant=sys.argv[1] if len(sys.argv)>1 else 'narrow'
assert variant in ('narrow','wide')
seed=int(sys.argv[2]) if len(sys.argv)>2 else 42
assert seed in (42,43,44)
for depth in (1,3):
    wide=variant=='wide' and depth==3
    ck=(RUN/'wide-3' if wide else RUN/f'depth-{depth}')/f'seed-{seed}/selected.pt'
    c=torch.load(ck,map_location='cpu')
    m=build_wide(c['dimension']) if wide else build_model(depth,c['dimension']);m.load_state_dict(c['model']);m.eval()
    b=FrozenBaseline()
    assert np.array_equal(m.cue_map.detach().numpy(),b.ranker.attribute_map)
    b.ranker.model=m
    base[depth]=b
def update_record(rows, V, geometry, cats, confidence=None):
    T=np.stack([texts[q['query']] for q in rows])
    scores={depth:m.score(V,T,geometry,cats,confidence) for depth,m in base.items()}
    outputs=[]
    for j,(r,t) in enumerate(zip(rows,T)):
        new=dict(r)
        for depth,b in scores.items():
            new[f'd{depth}']=b[j].tolist()
            new[f'd{depth}a']=adapter.score(V,t,b[j]).tolist()
        outputs.append(new)
    return outputs
def pairs(records,key):
    suff='a' if key=='adapter' else ''
    return [dict(r,baseline=r[f'd1{suff}'],optimized=r[f'd3{suff}']) for r in records]
def get_gt(split):
    records=[]
    for p in plan['panels'][split]:
        cs=p['cs'];iid=p['im']['image_id']
        V=np.stack([visual[c['id']] for c in cs])
        rows=[dict(q,image_id=iid) for q in p['queries']]
        records.extend(update_record(rows,V,geom[str(iid)],[c['cat'] for c in cs]))
    return records
tune=get_gt('tune'); challenge=get_gt('challenge')
keys=('plain','adapter')
gt={k:evaluate_experiment(pairs(tune,k),pairs(challenge,k),bootstrap=2000,seed=42) for k in keys}
prior=load(PREV/'challenge-metrics.json')
for k,m in [('plain','baseline'),('adapter','optimized')]:
    if seed==42:assert gt[k]['overall']['baseline']['counts']==prior['overall'][m]['counts']
dump(RUN/f'pattern-{variant}-seed{seed}-depth-gt.json',gt)
for k,v in gt.items():print('GT',k,[v['overall'][m]['metrics']['micro_f1'] for m in ('baseline','optimized')],flush=True)
old=load(PREV/'s0-results.json')
with (ARCH/'fp_combo.pkl').open('rb') as f:data=pickle.load(f)
examples={e['query'].image_id:e for e in data['examples']}
pack=data['pack'];release=load(G/'configs/grounding_transformer_20261120.json')
encoder=None; grouped=defaultdict(list)
for r in old['rows']:grouped[r['image_id']].append(r)
records=[]
for iid,rows in grouped.items():
    if iid in examples:
        e=examples[iid]; V=e['visual']; g=e['geometry'];cs=e['candidates']
    else:
        if encoder is None:encoder=SiglipEncoder(release['snapshot'],release['revision'],'cpu',batch_size=8)
        im,cs=pack.load(iid)
        with im:
            crops=crop_regions(im,cs)
            V=encoder.encode_images(crops);g=binding_geometry(im,cs)
            for c in crops:c.close()
    assert [c.candidate_id for c in cs]==rows[0]['candidate_ids']
    producer=pack.rows[iid]['candidates']
    rec=update_record(rows,V,g,[c['category_id'] for c in producer],[c['score'] for c in producer])
    records.extend(rec)
s0={k:summarize(pairs(records,k),gt[k]['thresholds']) for k in keys}
for k,m in [('plain','baseline'),('adapter','optimized')]:
    if seed==42:assert s0[k]['baseline']['counts']==old['overall'][m]['counts']
dump(RUN/f'pattern-{variant}-seed{seed}-depth-s0.json',s0)
dump(RUN/f'pattern-{variant}-seed{seed}-depth-s0-predictions.json',records)
for k,v in s0.items():print('S0',k,[v[m]['metrics']['micro_f1'] for m in ('baseline','optimized')], v['paired_image_bootstrap']['micro_f1'], flush=True)
