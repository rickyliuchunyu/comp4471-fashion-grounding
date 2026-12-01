"""Compare pooled outputs against archived official features, plus shape/identity integrity."""
from pathlib import Path
import json
import numpy as np
OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'20261201-pattern-set-r01'
PILOT=Path('/root/autodl-tmp/fashion-grounding/runs/grounding/detail-feature-pilot-20261129-r01')
def read(p):return json.loads(Path(p).read_bytes())
def dictionary(path,field):
    with np.load(path,allow_pickle=False) as block:return dict(zip(block['keys'].tolist(),block[field]))
def delta(new,old):
    return float(np.max(np.abs(np.asarray(new).reshape(-1)-np.asarray(old).reshape(-1))))
expected={}
for name in ('features','sleeve-features'):
    with np.load(PILOT/(name+'.npz')) as block:
        for k,v in zip(block['keys'],block['features'][:,0]):
            if k.startswith('study:'):expected['gt:'+k.split(':',1)[1]]=v
for k,v in dictionary(OLD/'visual.npz','features').items():expected['gt:'+str(k)]=v
texts=dictionary(OLD/'text.npz','features')
for ns in ('fp','mhp'):
    path=OLD/'regression'/f'{ns}_combo'
    rows=read(path.with_suffix('.json'))['rows']
    with np.load(path.with_suffix('.npz')) as block:
        for i,row in enumerate(rows):
            for cid,val in zip(row['candidate_ids'],block['v'+str(row['image_id'])]):
                expected[ns+':'+cid]=val
            texts[row['query']]=block['t'+str(i)][0]
pooled={};checked={};mask_stats={}
for p in sorted(OUT.glob('v-*.npz')):
    with np.load(p) as z:
        keys=z['keys'];A=z['pooled'];W=z['coverage'];H=z['tokens'];U=z['all_tokens']
        assert len(set(keys))==len(keys) and set(keys).isdisjoint(pooled)
        assert H.shape==U.shape==(len(keys),16,768) and W.shape==(len(keys),16)
        assert np.isfinite(H).all() and np.isfinite(U).all() and np.all((W>=0)&(W<=1))
        assert np.all(W.sum(1)>0) and np.allclose(np.linalg.norm(A,axis=1),1,atol=3e-5)
        pooled.update(zip(keys,A))
        diffs=[delta(vec,expected[k]) for k,vec in zip(keys,A) if k in expected]
        checked[p.stem]={'count':len(keys),'n_pooled_checked':len(diffs),'max_abs_pooled_diff':max(diffs,default=None)}
        if diffs: assert max(diffs)<3e-5,(p,checked[p.stem])
        mask_stats[p.stem]={'mean_occupancy':float(W.mean()),'mean_cells_with_foreground':float((W>0).sum(1).mean())}
T=dictionary(OUT/'t-main.npz','pooled'); checked['text']={'total':len(T),'n':len(texts),'max_abs_pooled_diff':max(delta(T[k],v) for k,v in texts.items())}
assert checked['text']['max_abs_pooled_diff']<3e-5
hard=read(OUT/'hard-plan.json')['panels'];assert all('gt:'+str(c['id']) in pooled for p in hard for c in p['cs'])
extra=read(OUT/'sleeve/new-pairs.json')['pairs'];assert all('gt:'+str(c['id']) in pooled for p in extra for c in p['rows'])
(OUT/'token-verification.json').write_text(json.dumps({'checked':checked,'mask_stats':mask_stats},indent=2))
print(checked,flush=True)
