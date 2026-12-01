import sys
from collections import Counter
from pathlib import Path
import numpy as np
from prepare import OUT,G,PILOT,load,dump,digest
sys.path.insert(0,str(G/'src'))
from model import PatternAdapter, fit
from baseline import FrozenBaseline
from metrics import evaluate_experiment, _choose_threshold, _prepare

def main():
    plan=load(OUT/'plan.json')
    assert digest(PILOT/'features.npz')==plan['inputs'][str(PILOT/'features.npz')]
    with np.load(PILOT/'features.npz') as z: old={k:v[0] for k,v in zip(z['keys'],z['features'])}
    with np.load(OUT/'visual.npz') as z: new=dict(zip(z['keys'],z['features']))
    with np.load(OUT/'text.npz') as z: texts=dict(zip(z['keys'],z['features']))
    with np.load(OUT/'geometry.npz') as z: geo=dict(z)
    rows=plan['fit']; words=plan['train_prompts']
    X=np.stack([old[f"study:{r['id']}"] if r['cached'] else new[r['id']] for r in rows])
    model,losses=fit(X,[r['y'] for r in rows],np.stack([texts[t] for t,_ in words]),[y if y is not None else -1 for _,y in words],plan['labels'])
    baseline=FrozenBaseline()
    def records(stage):
        result=[]
        for p in plan['panels'][stage]:
            iid=p['im']['image_id'];cs=p['cs'];qs=p['queries']
            V=np.stack([new[c['id']] for c in cs]);T=np.stack([texts[q['query']] for q in qs])
            base=baseline.score(V,T,geo[str(iid)],[c['cat'] for c in cs])
            for q,t,b in zip(qs,T,base):
                result.append(dict(**q,image_id=iid,candidate_ids=[c['id'] for c in cs],baseline=b.tolist(),residual=model.residual(V,t).tolist()))
        return result
    def set_scale(data,scale):
        for d in data:
            d['optimized']=(np.array(d['baseline'],np.float32)+scale*np.array(d['residual'],np.float32)).tolist()
    tune=records('tune'); grid=[]
    for scale in [0,.25,.5,1.,2.,4.,8.]:
        set_scale(tune,scale)
        threshold,f1=_choose_threshold(_prepare(tune),'optimized')
        grid.append(dict(scale=scale,threshold=threshold,micro_f1=f1))
    choice=max(grid,key=lambda d:(d['micro_f1'],-d['scale']))
    model.weights['scale']=np.array(choice['scale']);model.weights['threshold']=np.array(choice['threshold'])
    set_scale(tune,choice['scale'])
    base_thr,base_f1=_choose_threshold(_prepare(tune),'baseline')
    np.savez(OUT/'adapter.npz',**model.weights)
    sel=dict(plan_sha256=digest(OUT/'plan.json'),adapter_sha256=digest(OUT/'adapter.npz'),grid=grid,selected=choice,thresholds={'baseline':base_thr,'optimized':choice['threshold']},baseline_tune_f1=base_f1,training_minibatch_loss=losses,fit_rows=len(rows),class_counts=Counter(r['y'] for r in rows),training_prompts=len(words))
    dump(OUT/'selection.json',sel);print('frozen',sel,flush=True)
    challenge=records('challenge');set_scale(challenge,choice['scale'])
    reloaded=PatternAdapter.load(OUT/'adapter.npz')
    for d in challenge:
        a=reloaded.score(np.stack([new[i] for i in d['candidate_ids']]),texts[d['query']],d['baseline'])
        assert np.array_equal(a,np.asarray(d['optimized'],dtype=np.float32))
    dump(OUT/'tune-predictions.json',tune);dump(OUT/'challenge-predictions.json',challenge)
    report=evaluate_experiment(tune,challenge,bootstrap=3000,seed=42)
    assert report['thresholds']==sel['thresholds']
    dump(OUT/'challenge-metrics.json',report)
    print('challenge metrics',report['overall']['baseline']['metrics'],report['overall']['optimized']['metrics'],flush=True)
if __name__=='__main__':main()

