"""Resample dev image IDs, treating the three training seeds as fixed; strict accuracy."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
out=Path(__file__).resolve().parent
results={}
for ds in ['fp_combo','mhp_combo']:
    arch=json.loads((out.parent/'20261120-mhp-combo-crossed-r01'/ds/'predicted/final-evaluation.json').read_bytes())
    rows=arch['rows'];ch=json.loads((out/(ds+'-choices.json')).read_bytes());qs=ch['qids']; choices=ch['choices']
    assert qs==[r['query_id'] for r in rows]
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['image_id']].append(i)
    def rates(name,mode):
        per_seed=[]
        for seed in [42,43,44]:
            pred=choices[f'{name}/{seed}/{mode}']
            cr=[arch['association'][str(r['image_id'])].get(p)==r['target_instance_id'] for r,p in zip(rows,pred)]
            per_seed.append(cr)
        return np.mean(per_seed,axis=0)
    results[ds]={}
    for mode in ['raw','full']:
        for var in ['depth-3','wide-3']:
            diff=rates(var,mode)-rates('depth-1',mode)
            cnt=np.asarray([len(ix) for ix in groups.values()])
            delta=np.asarray([sum(diff[ix]) for ix in groups.values()])
            sample=np.random.default_rng(42).integers(0,len(cnt),size=(10000,len(cnt)))
            trials=delta[sample].sum(1)/cnt[sample].sum(1)
            results[ds][var+'/'+mode]=dict(delta_pp=100*float(diff.mean()),ci95_pp=(100*np.quantile(trials,[.025,.975])).tolist())
print(results)
(out/'paired_depth.json').write_text(json.dumps(results,indent=2)+'\n')
