"""Paired comparisons of frozen models. No tuning in this entry point."""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RUN=Path(__file__).resolve().parent
PRIOR=RUN.parent/'20261201-pattern-set-r01'
sys.path.append(str(PRIOR))
from metrics import _prepare, _summary
from s0_eval import summarize as s0_summary

MODES=('global','pooled','local')
FILES={'gt':'challenge-predictions.json','s0':'s0-results.json',
       'fp':'regression/fp_combo-adapter-evaluation.json',
       'mhp':'regression/mhp_combo-adapter-evaluation.json'}

def read(path):return json.loads(path.read_bytes())

def save(path,obj):
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def data(subset):
    s=read(PRIOR/FILES[subset])
    return s if subset=='gt' else s['rows']

def score_rows(subset, scorer, rows):
    key_prefix={'gt':'gt','s0':'fp','fp':'fp','mhp':'mhp'}[subset]
    for source in rows:
        row=dict(source)
        ids=row['candidate_ids']
        keys=[f'{key_prefix}:{i}' for i in ids]
        before=row['optimized'] if subset in ('s0','gt') else row['adapted_scores']
        raw=row['baseline'] if subset in ('s0','gt') else row['baseline_scores']
        for field in ['baseline','optimized','residual','baseline_scores','adapted_scores']:
            row.pop(field,None)
        scores={'old':before,'released':raw}
        for mode in MODES:
            values=np.asarray(scorer.scores(mode,keys,row['query'],np.array(before, dtype=np.float32)))
            assert values.shape==(len(ids),) and np.isfinite(values).all()
            scores[mode]=values.tolist()
        yield dict(**row,scores=scores)

def as_pair(rows,a,b):
    for row in rows:
        yield {k:v for k,v in row.items() if k!='scores'}|{'baseline':row['scores'][a],'optimized':row['scores'][b]}

def sets(subset, rows, th):
    groups={'overall':rows}
    groups.update({lang:[r for r in rows if r['language']==lang] for lang in ('zh','en')})
    groups.update({'other_than_plain_queries':[r for r in rows if r['y']!=317]})
    if subset=='s0':
        groups['multiple_known_patterns']=[r for r in rows if r['distinct']>1]
    else:
        present=defaultdict(set)
        for row in rows:
            if row['targets']:present[row['image_id']].add(row['y'])
        groups['multiple_known_patterns']=[r for r in rows if len(present[r['image_id']])>1]
    results={}
    for group,rr in groups.items():
        comparisons={}
        for a,b in [('old','local'),('global','local'),('pooled','local'),('old','global'),('old','pooled')]:
            thresholds={'baseline':th[a],'optimized':th[b]}
            paired=list(as_pair(rr,a,b))
            if subset=='gt':
                comp=_summary(_prepare(paired), thresholds,2000,42)
                comp['queries']=len(rr)
            else:
                comp=s0_summary(paired,thresholds)
                n_true_field='gt_ids'
                sel=defaultdict(int)
                for r in paired:
                    judged=set(map(int,r['judged']))
                    for m,t in thresholds.items():
                        chosen={i for i,s in enumerate(r[m]) if s>=t}
                        sel[m]+=len(chosen-judged)
                comp['selected_unjudged_occurrences']=dict(sel)
            comparisons[f'{a}_vs_{b}']=comp
        results[group]=comparisons
    if subset=='s0':
        old=read(PRIOR/'s0-results.json')['overall']['optimized']['counts']
    else:
        old=read(PRIOR/'challenge-metrics.json')['overall']['optimized']['counts']
    assert results['overall']['old_vs_local']['baseline']['counts']==old,subset
    return results

def single(rows):
    modes=('released','old')+MODES
    per_group={'overall':rows, **{l:[r for r in rows if r['language']==l] for l in ('zh','en')}}
    res={}
    for group, seq in per_group.items():
        counts=defaultdict(lambda:defaultdict(int))
        paired_img=defaultdict(lambda:np.zeros((len(modes),3),dtype=np.int64))
        for row in seq:
            first={m:int(np.argmax(row['scores'][m])) for m in modes}
            for mi,m in enumerate(modes):
                i=first[m];correct=bool(row['strict'][i]);good_mask=float(row['mask_iou'][i])>=.5
                counts[m]['strict']+=int(correct);counts[m]['mask_success']+=int(good_mask)
                counts[m]['queries']+=1
                counts[m]['choice_changed_from_old']+=int(i!=first['old'])
                counts[m]['fixed_from_old']+=int(correct and not row['strict'][first['old']])
                counts[m]['broken_from_old']+=int(not correct and row['strict'][first['old']])
                paired_img[row['image_id']][mi]+=[int(correct),int(good_mask),1]
        allcounts=np.stack(list(paired_img.values()))
        rng=np.random.default_rng(42);values=[]
        for _ in range(20):
            draws=rng.integers(0,len(allcounts),(100,len(allcounts)))
            sums=allcounts[draws].sum(axis=1)
            diff=(sums[:,:,0]-sums[:,1:2,0])/sums[:,:,2]
            values.append(diff)
        delta=np.concatenate(values)
        res[group]={'images':len(allcounts),'counts':dict(counts),
            'strict_delta_vs_old_ci95':{m:np.quantile(delta[:,j],[.025,.975]).tolist() for j,m in enumerate(modes)}}
    return res

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',action='store_true');p.add_argument('--subset',choices=FILES)
    p.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    opt=p.parse_args()
    freeze=RUN/'evaluation-inputs.json'
    if opt.freeze:
        manifests={k:{'path':str(PRIOR/f),'sha256':digest(PRIOR/f),'queries':len(data(k))} for k,f in FILES.items()}
        assert [manifests[k]['queries'] for k in FILES]==[774,500,642,16]
        save(freeze,{'input_files':manifests,'bootstrap_unit':'image_id','bootstrap_draws':2000,'seed':42,'primary_comparisons':['old_vs_local','global_vs_local','pooled_vs_local'],
                     'primary_score':'micro F1 on labelled S0 candidate-query associations, missing positive GTs included','scope':'development and training-source internal challenge; no human re-review'})
        return
    assert opt.subset is not None
    from local_api import LocalScorer
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    selection=RUN/f'seed-{opt.seed}/selection.json'
    suffix='' if opt.seed==42 else f'-seed{opt.seed}'
    frozen=read(freeze);params=read(selection)
    subset=opt.subset;src=PRIOR/FILES[subset];assert digest(src)==frozen['input_files'][subset]['sha256']
    th={m:params['models'][m]['threshold'] for m in MODES}
    th['old']=params['old_threshold']
    assert abs(th['old']-read(PRIOR/'selection.json')['thresholds']['optimized'])<1e-7
    scorer=LocalScorer(RUN,seed=opt.seed)
    rows=list(score_rows(subset,scorer,data(subset)))
    result=sets(subset, rows, th) if subset in ('gt','s0') else single(rows)
    if subset in ('fp','mhp'):
        old=read(src)['summary']
        assert result['overall']['counts']['old']['strict']==old['adapted_correct']
        assert result['overall']['counts']['released']['strict']==old['baseline_correct']
    output=RUN/f'eval-{subset}{suffix}.json'
    save(output,dict(seed=opt.seed,selection_sha256=digest(selection),thresholds=th,source_sha256=digest(src),metrics=result))
    save(RUN/f'choices-{subset}{suffix}.json',rows)
    if subset in ('s0','gt'):
        print(subset,{k:(round(v['baseline']['metrics']['micro_f1'],5),round(v['optimized']['metrics']['micro_f1'],5)) for k,v in result['overall'].items()})
    else: print(subset,{m:v['strict'] for m,v in result['overall']['counts'].items()})
if __name__=='__main__':main()
