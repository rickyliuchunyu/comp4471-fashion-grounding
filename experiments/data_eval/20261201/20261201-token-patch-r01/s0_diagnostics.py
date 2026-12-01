"""Post hoc threshold-free check on judged cases, separated from the frozen F1 endpoint."""
import numpy as np
from evaluate_panels import RUN,read,save
from aggregate_evaluation import suffix,candidate_stats,NAMES

def ap(scores,truth,n_gold):
    scores=np.array(scores);truth=np.array(truth)
    sort=np.argsort(-scores,kind='stable')
    order=scores[sort]; end=np.r_[np.flatnonzero(order[:-1]!=order[1:]),len(sort)-1]
    tp=np.cumsum(truth[sort])[end]
    return np.dot(np.diff(np.r_[0,tp]),tp/(end+1))/n_gold

def main():
    panels=[]; p={m:[] for m in NAMES}
    for seed in [42,43,44]:
        rows=read(RUN/f'choices-s0{suffix(seed)}.json')
        threshold=read(RUN/f'eval-s0{suffix(seed)}.json')['thresholds']
        ids=sorted({r['image_id'] for r in rows});idx={iid:i for i,iid in enumerate(ids)}
        counts=np.zeros((len(ids),len(NAMES),5),np.int64)
        for mi,m in enumerate(NAMES):
            scores=[];truth=[]; n_gold=0
            for r in rows:
                judged={int(k):g for k,g in r['judged'].items()};target=set(r['gt_ids'])
                for j,g in judged.items():scores.append(r['scores'][m][j]);truth.append(g in target)
                n_gold+=len(target)
                counts[idx[r['image_id']],mi]+=candidate_stats(r,m,threshold[m],'s0')
            assert n_gold==506 and len(truth)==1054 and sum(truth)==464
            p[m].append(ap(scores,truth,n_gold))
        panels.append(counts)
    mat=np.stack(panels,axis=1)
    total=mat.sum(0)
    f1=2*total[:,:,0]/(total[:,:,1]+total[:,:,2])
    prec=total[:,:,0]/total[:,:,1]
    rec=total[:,:,0]/total[:,:,2]
    rng=np.random.default_rng(42);arrays=[]
    for j in range(20):
        block=mat[rng.integers(0,len(ids),size=(100,len(ids)))].sum(1)
        arrays.append((2*block[:,:,:,0]/(block[:,:,:,1]+block[:,:,:,2])).mean(1))
    draws=np.vstack(arrays)
    ix={m:i for i,m in enumerate(NAMES)}
    stats={m:dict(f1=f1[:,j].tolist(),precision=prec[:,j].tolist(),recall=rec[:,j].tolist(),judged_match_average_precision=p[m]) for j,m in enumerate(NAMES)}
    comparisons={}
    for a,b in [('old','pooled'),('global','pooled'),('old','local')]:
        diff=draws[:,ix[b]]-draws[:,ix[a]]
        comparisons[f'{a}_to_{b}']={'mean_delta':(f1[:,ix[b]]-f1[:,ix[a]]).mean(),'paired_image_ci95':np.quantile(diff,[.025,.975]).tolist()}
    save(RUN/'s0-diagnostics.json',dict(scope='post-hoc ranked AP within the 1054 judged candidate-query pairs; denominator 506 including 42 uncovered targets; tied-score blocks; threshold-free diagnostic',scores=stats,paired_F1=comparisons))
    print(stats,comparisons)
if __name__=='__main__':main()
