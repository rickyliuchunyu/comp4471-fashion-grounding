"""Fit three controlled token matchers, with identical mini-batches and initialization by seed."""
import hashlib,json,sys,time,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from local_api import FeatureBank, TokenHead, MODES
OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'20261201-pattern-set-r01'
sys.path.insert(0,str(OLD))
from prepare import load,dump,digest
from metrics import _choose_threshold,_prepare

def score_matrix(m,v,c,t,mask):
    with torch.inference_mode():
        return torch.cat([m(x,z,t,mask) for x,z in zip(v.split(64),c.split(64))]).numpy()
def fit_seed(seed,bank,plan):
    path=OUT/f'seed-{seed}'
    path.mkdir(exist_ok=True)
    if (path/'selection.json').exists():raise ValueError('seed already published')
    prompts=[p[0] for p in plan['train_prompts']]
    ys=np.array([c['y'] for c in plan['fit']]);labels=np.array(plan['labels'])
    ty=np.array([p[1] if p[1] is not None else -1 for p in plan['train_prompts']])
    groups=[np.flatnonzero(ys==k) for k in labels]
    fams=[np.flatnonzero(ty==k) for k in labels]
    neutral=np.flatnonzero(ty==-1)
    fit_keys=[f"gt:{c['id']}" for c in plan['fit']]
    train_t,train_mask=bank.text_batch(prompts)
    rng=np.random.default_rng(seed+1100)
    schedule=[]
    for step in range(160):
        vi=np.concatenate([rng.choice(g,12,replace=False) for g in groups])
        qi=np.concatenate([*[rng.choice(f,2,replace=False) for f in fams],rng.choice(neutral,2,replace=False)])
        schedule.append((vi,qi))
    order=hashlib.sha256(b''.join(v.astype('<i8').tobytes()+q.astype('<i8').tobytes() for v,q in schedule)).hexdigest()
    tune=load(OLD/'tune-predictions.json')
    tune_keys=sorted({f'gt:{k}' for r in tune for k in r['candidate_ids']})
    tune_text=sorted({r['query'] for r in tune})
    kt={c:i for i,c in enumerate(tune_keys)}; qt={q:i for i,q in enumerate(tune_text)}
    t,mask=bank.text_batch(tune_text)
    base_thr=float(load(OLD/'selection.json')['thresholds']['optimized'])
    result=dict(seed=seed,order_sha256=order,fit_queries=len(prompts),fit_instances=len(ys),fit_images=len(set(r['iid'] for r in plan['fit'])),old_threshold=base_thr,tune_images=len(set(r['image_id'] for r in tune)),tune_queries=len(tune),models={})
    for mode in MODES:
        torch.manual_seed(seed);model=TokenHead(mode)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
        v,c=bank.visual_batch(fit_keys,mode)
        history=[];start=time.monotonic()
        for n,(vi,qi) in enumerate(schedule,1):
            score=model(v[vi],c[vi],train_t[qi],train_mask[qi])
            gold=torch.from_numpy((ys[vi,None]==ty[None,qi]).astype(np.float32))
            active=torch.from_numpy(ty[qi]!=-1)
            pred=score[:,active];y=gold[:,active]
            loss=.5*(F.softplus(-pred)[y==1].mean()+F.softplus(pred)[y==0].mean())+.1*score[:,~active].square().mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            if n in (1,80,160):history.append([n,float(loss.detach())])
        model.eval();vp,cp=bank.visual_batch(tune_keys,mode)
        scores=score_matrix(model,vp,cp,t,mask)
        deltas=[scores[[kt[f'gt:{k}'] for k in r['candidate_ids']],qt[r['query']]] for r in tune]
        grid=[]
        for alpha in [0,.25,.5,1.,2.,4.,8.]:
            rec=[{**r,'optimized':(np.asarray(r['optimized'],dtype=np.float32)+alpha*d).tolist()} for r,d in zip(tune,deltas)]
            thr,f1=_choose_threshold(_prepare(rec),'optimized');grid.append(dict(scale=alpha,threshold=thr,micro_f1=f1))
        best=max(grid,key=lambda a:(a['micro_f1'],-a['scale']))
        torch.save(model.state_dict(),path/f'{mode}.pt')
        result['models'][mode]=dict(**best,grid=grid,checkpoint_sha256=digest(path/f'{mode}.pt'),updates=160,parameters=sum(p.numel() for p in model.parameters()),seconds=time.monotonic()-start,loss=history)
        print('selected',seed,mode,best,flush=True)
    dump(path/'selection.tmp',result);os.replace(path/'selection.tmp',path/'selection.json')
    if seed==42:
        dump(OUT/'local-selection.tmp',result);os.replace(OUT/'local-selection.tmp',OUT/'local-selection.json')
if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    fit_seed(int(sys.argv[1]),FeatureBank(OUT),load(OLD/'plan.json'))

