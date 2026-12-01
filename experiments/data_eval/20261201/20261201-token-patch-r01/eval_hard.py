"""Evaluate forced choice on same-picture, same-category close-color pairs with opposite pattern."""
from pathlib import Path
import json,sys
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from local_api import LocalScorer,MODES
OUT=Path(__file__).resolve().parent; OLD=OUT.parent/'20261201-pattern-set-r01'
sys.path.insert(0,str(OLD))
from prepare import ROOT,POOL,G,load,dump,digest
sys.path.insert(0,str(G/'src'))
from baseline import FrozenBaseline,geometry_from_records
from model import PatternAdapter

def evaluate():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    plan=load(OUT/'hard-plan.json')
    visual={}
    for p in OUT.glob('v-*.npz'):
        if 'tmp' in p.name:continue
        with np.load(p) as f:visual.update(zip(f['keys'],f['pooled']))
    with np.load(OUT/'t-main.npz') as d: text=dict(zip(d['keys'],d['pooled']))
    orig=FrozenBaseline();old=PatternAdapter.load(OLD/'adapter.npz')
    data=[]
    for p in plan['panels']:
        info=p['im']; cs=p['cs']; ids=[f"gt:{c['id']}" for c in cs]
        v=np.stack([visual[k] for k in ids]);t=np.stack([text[q['query']] for q in p['queries']])
        with Image.open(POOL/info['file_name']) as im:
            geom=geometry_from_records(im.convert('RGB'),[dict(segmentation=c['seg'],category_id=c['cat'],candidate_id=k) for c,k in zip(cs,ids)])
        raw=orig.score(v,t,geom,[c['cat'] for c in cs])
        for q,b,tx in zip(p['queries'],raw,t):
            data.append(dict(**q,image_id=info['image_id'],keys=ids,base=b.tolist(),old=old.score(v,tx,b).tolist(),delta_e76=p['delta_e76']))
    outputs={}
    for seed in [42,43,44]:
        new=LocalScorer(OUT,seed)
        for rec in data:
            if 'scores' not in rec:rec['scores']={}
            rec['scores'][str(seed)]={k:new.scores(k,rec['keys'],rec['query'],rec['old']).tolist() for k in MODES}
        result={}
        for mode in ['base','old',*MODES]:
            grouped=defaultdict(list)
            for rec in data:
                scores=rec[mode] if mode in ('base','old') else rec['scores'][str(seed)][mode]
                grouped[rec['image_id'],rec['language']].append(int(np.argmax(scores))==rec['targets'][0])
            assert all(len(h)==2 for h in grouped.values())
            result[mode]=dict(strict=sum(sum(h) for h in grouped.values()),queries=len(data),both=sum(all(h) for h in grouped.values()),pairs=len(grouped))
        outputs[seed]=result
    dump(OUT/'hard-predictions.json',data);dump(OUT/'hard-results.json',outputs)
    print(json.dumps(outputs))
if __name__=='__main__':evaluate()

