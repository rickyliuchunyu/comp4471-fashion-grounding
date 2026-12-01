import json
import numpy as np
from prepare import OUT,POOL,load,dump,digest
from metrics import evaluate_experiment
from collections import Counter

plan=load(OUT/'plan.json');images={r['image_id']:r for r in load(POOL/'image_manifest.json')['images']}
stages=dict(fit={r['iid'] for r in plan['fit']},**{k:{p['im']['image_id'] for p in v} for k,v in plan['panels'].items()})
for field in ('image_id','group_id','sha256'):
    sets={k:{images[i][field] for i in ids} for k,ids in stages.items()}
    assert not sets['fit']&sets['tune'] and not sets['fit']&sets['challenge'] and not sets['tune']&sets['challenge']
assert all(images[i]['split']=='train' for ids in stages.values() for i in ids)
with np.load(OUT/'visual.npz') as z: V=dict(zip(z['keys'],z['features']))
with np.load(OUT/'text.npz') as z: T=dict(zip(z['keys'],z['features']))
prod=load(OUT/'selection.json')
assert digest(OUT/'adapter.npz')==prod['adapter_sha256']
r=load(OUT/'challenge-metrics.json'); thresholds=r['thresholds']
def counts(records):
    b={}
    for d in records:
        gold=set(d['targets']); split=(d['y'], d['language'])
        row=b.setdefault(split,Counter());row['queries']+=1
        for m,t in thresholds.items():
            got=set(np.flatnonzero(np.asarray(d[m])>=t));row[m+'_exact']+=int(got==gold)
            row[m+'_tp']+=len(got&gold);row[m+'_pred']+=len(got)
        row['gold']+=len(gold)
    return b
def score_zero(rows):
    out=[]
    for rec in rows:
        zero=(np.stack([V[i] for i in rec['candidate_ids']])@T[rec['query']]).tolist()
        out.append(dict(rec,baseline=zero))
    return out
tune=load(OUT/'tune-predictions.json');test=load(OUT/'challenge-predictions.json')
control=evaluate_experiment(score_zero(tune),score_zero(test),bootstrap=3000,seed=42)
dump(OUT/'frozen-siglip-control.json',control)
tab=counts(test)
summary={'unique_images':{k:len(ids) for k,ids in stages.items()},'group_and_byte_overlap':0,'split':'source-train internal holdout','language':{k:{m:v[m]['metrics'] for m in thresholds} for k,v in r['by_language'].items()},'by_attribute_language':{f'{k[0]}/{k[1]}':v for k,v in tab.items()},'siglip_control_f1':control['overall']['baseline']['metrics']['micro_f1'],'siglip_control_top1':control['overall']['baseline']['metrics']['top1_single_accuracy'],'new_f1':r['overall']['optimized']['metrics']['micro_f1']}
dump(OUT/'audit.json',summary)
print('split',summary['unique_images'],'control',summary['siglip_control_f1'],summary['siglip_control_top1'])

