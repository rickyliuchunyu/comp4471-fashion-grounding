"""Model comparison, means across seeds; paired bootstrap draws whole images together."""
from collections import Counter
import numpy as np
from evaluate_panels import RUN,read,save,MODES

NAMES=('old',)+MODES

def suffix(s):return '' if s==42 else f'-seed{s}'

def candidate_stats(r,model,threshold,scope):
    scores=np.asarray(r['scores'][model])
    ix=np.flatnonzero(scores>=threshold)
    if scope=='gt':
        gold=set(r['targets']);chosen=set(ix)
    else:
        judged={int(k):v for k,v in r['judged'].items()}
        gold=set(r['gt_ids']);chosen={judged[i] for i in ix if i in judged}
    return (len(chosen&gold),len(chosen),len(gold),int(chosen==gold),1)

def evaluate(scope,group):
    stats=[];storage=[]
    for s in (42,43,44):
        source=read(RUN/f'choices-{scope}{suffix(s)}.json')
        thresh=read(RUN/f'eval-{scope}{suffix(s)}.json')['thresholds']
        if scope=='gt':
            present={}
            for x in source:
                if x['targets']:present.setdefault(x['image_id'],set()).add(x['y'])
        def included(r):
            if group=='overall':return True
            if group in ('en','zh'):return r['language']==group
            if group=='multiple_known_patterns':return (r['distinct'] if scope=='s0' else len(present.get(r['image_id'],set())))>1
            if group=='nonplain':return r['y']!=317
            if group=='multi':return len(r['gt_ids'] if scope=='s0' else r['targets'])>=2
            if group=='zero':return len(r['gt_ids'] if scope=='s0' else r['targets'])==0
            raise AssertionError(group)
        rows=[r for r in source if included(r)]
        iids=sorted({r['image_id'] for r in rows}); idx={k:i for i,k in enumerate(iids)}
        blocks=np.zeros((len(iids),len(NAMES),5),np.int64)
        for r in rows:
            for j,k in enumerate(NAMES):blocks[idx[r['image_id']],j]+=candidate_stats(r,k,thresh[k],scope)
        stats.append(blocks)
        storage.append([(r['image_id'],r['query'],r['candidate_ids']) for r in rows])
    assert storage[0]==storage[1]==storage[2]
    mat=np.stack(stats,axis=1)
    def rates(x):
        tp,pred,gold,exact,n=np.moveaxis(x,-1,0)
        sums=pred+gold
        return {'micro_f1':np.divide(2*tp,sums,out=np.full(sums.shape,np.nan),where=sums>0),'exact_set':exact/n}
    point=rates(mat.sum(axis=0))
    # Labels/thresholds define counts for all seeds. Resample images with same
    # multiplicities across seeds/methods, then mean the per-seed metrics.
    rng=np.random.default_rng(42);boot={k:[] for k in point}
    for _ in range(20):
        sel=rng.integers(0,len(iids),size=(100,len(iids)))
        count=mat[sel].sum(axis=1)
        for k,x in rates(count).items():
            boot[k].append(x.mean(axis=1))
    report={'images':len(iids),'queries':len(rows),'models':{},'local_deltas':{}}
    def val(v):return float(v) if np.isfinite(v) else None
    for j,m in enumerate(NAMES):
        report['models'][m]={k:{'seeds':[val(v) for v in x[:,j]],'mean':val(np.mean(x[:,j]))} for k,x in point.items()}
    for j,m in enumerate(NAMES[:-1]):
        rr={}
        for k,v in boot.items():
            distribution=np.vstack(v)
            d=distribution[:,-1]-distribution[:,j]
            clean=d[np.isfinite(d)]
            rr[k]={'mean_seed_delta':val(np.mean(point[k][:,-1]-point[k][:,j])),
                   'ci95':np.quantile(clean,[.025,.975]).tolist() if len(clean) else None,
                   'image_draws_defined':len(clean)}
        report['local_deltas'][m]=rr
    return report

def main():
    allsets={k:{g:evaluate(k,g) for g in ('overall','en','zh','multiple_known_patterns','nonplain','multi','zero')} for k in ('s0','gt')}
    singles={}
    for sub in ('fp','mhp'):
        acc={}
        for s in (42,43,44):
            res=read(RUN/f'eval-{sub}{suffix(s)}.json')['metrics']['overall']['counts']
            for m,d in res.items():
                tab=acc.setdefault(m,{'strict':[],'mask_success':[],'queries':d['queries']})
                for metric in ('strict','mask_success'):tab[metric].append(d[metric])
        singles[sub]=acc
    save(RUN/'evaluation-summary.json',{'seeds':[42,43,44],'unit':'image cluster, 2000 draws, fixed training seeds','sets':allsets,'single':singles})
    for scope,res in allsets.items():print(scope,{m:round(v['micro_f1']['mean'],5) for m,v in res['overall']['models'].items()},res['overall']['local_deltas'])
    print(singles)
if __name__=='__main__':main()
