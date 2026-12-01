"""Frozen Fashionpedia dev250 S0 diagnostic. Use --freeze before --score."""
import argparse
import json
import mmap
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from prepare import G, LABELS, OUT, ROOT, digest, key, load, prompt_bank

ARCH = ROOT / 'workspaces/data_eval/outputs/20261120-ranker-architecture-r01'
NATIVE = ROOT / 'runs/grounding/transformer-native-dev-20261120-r01'
DEV = ROOT / 'shared/processed/fp_dev250_v1'
PANEL = OUT / 's0-panel.json'
CONFIG = G / 'configs/grounding_transformer_dev_20261120.json'
ASSOCIATIONS = NATIVE / 'fp_combo/transformer-full/evaluation.json'


def write_new(path, obj):
    with path.open('x', encoding='utf8') as handle:
        json.dump(obj, handle, ensure_ascii=False, allow_nan=False)


def freeze():
    cfg = load(CONFIG)['datasets']['fp_combo']
    annotations = DEV / 'annotations_coco.json'
    assert digest(annotations) == cfg['sha256']['annotations']
    assert digest(Path(cfg['candidates'])) == cfg['sha256']['candidates']
    images = {i['image_id']: i for i in load(DEV / 'image_manifest.json')['images']}
    assert len(images) == 250 and all(i['split'] == 'dev' for i in images.values())
    selection = load(OUT / 'selection.json')
    assert digest(OUT / 'plan.json') == selection['plan_sha256']
    assert digest(OUT / 'adapter.npz') == selection['adapter_sha256']
    train_package = ROOT / 'shared/processed/fp_train_full_eligible_v1'
    train_images = {i['image_id']: i for i in load(train_package/'image_manifest.json')['images']}
    used = load(OUT/'plan.json')
    seen_images = [train_images[r['iid']] for r in used['fit']]
    seen_images += [p['im'] for parts in used['panels'].values() for p in parts]
    assert all({v[k] for v in images.values()}.isdisjoint(v[k] for v in seen_images)
               for k in ('group_id','sha256'))
    raw = ROOT/'runs/data_eval/20261112-grounded-queries/raw/instances_attributes_train2020.json'
    with raw.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        hit = re.search(rb'"attributes"\s*:\s*\[', mm)
        attrs, _ = json.JSONDecoder().raw_decode(mm[hit.end()-1:hit.end()+200000].decode())
    family = {a['id'] for a in attrs if a['supercategory'] in {'animal','textile pattern'}}
    labeled = defaultdict(dict)
    for a in load(annotations)['annotations']:
        if a['iscrowd'] or a['area'] < 3500 or min(a['bbox'][2:]) < 40:
            continue
        valid = family.intersection(a['attribute_ids'])
        if len(valid) == 1 and valid.issubset(LABELS):
            labeled[a['image_id']][a['id']] = valid.pop()
    challenge = prompt_bank()[2]
    panels = []
    for iid, targets in sorted(labeled.items()):
        if len(targets) < 2:
            continue
        present = sorted(set(targets.values()))
        absent = sorted(set(LABELS)-set(present), key=lambda y: key((iid,y)))[:1]
        qs = [dict(y=y, language=lang, query=q, gt_ids=sorted(k for k,v in targets.items() if v==y))
              for y in present + absent for lang, q in challenge[y].items()]
        panels.append(dict(image_id=iid, labeled=targets, distinct=len(present), queries=qs))
    files = [annotations, DEV/'image_manifest.json', Path(cfg['candidates']), ASSOCIATIONS,
             OUT/'adapter.npz', OUT/'selection.json', OUT/'text.npz', OUT/'plan.json', ARCH/'fp_combo.pkl']
    write_new(PANEL, dict(scope='official dev250, all images with at least two qualified singly pattern-labelled instances, query set restricted to supported patterns. Unjudged candidates enter both models but are omitted from threshold metrics. Uncovered positive GTs remain false negatives. Raw top1 also reported.',
                          thresholds=selection['thresholds'], hashes={str(p):digest(p) for p in files}, panels=panels))
    print('frozen',digest(PANEL),len(panels),sum(len(p['queries']) for p in panels),flush=True)


def summarize(rows, thresholds):
    from metrics import FIELDS, MODELS, _rates, _paired_bootstrap, _number
    images = {iid:i for i,iid in enumerate(sorted({r['image_id'] for r in rows}))}
    counts = np.zeros((len(images),2,len(FIELDS)), dtype=np.int64)
    total_gold = covered = panels = all_predictions = 0
    for row in rows:
        ids = row['candidate_ids']
        judged = {int(k): v for k,v in row['judged'].items()}
        gold = set(row['gt_ids'])
        covered += len(gold.intersection(judged.values()))
        total_gold += len(gold)
        panels += len(judged)
        all_predictions += len(ids)
        n = len(gold)
        for mi, model in enumerate(MODELS):
            scores = np.array(row[model])
            picked = {gt for i,gt in judged.items() if scores[i]>=thresholds[model]}
            equal = picked == gold
            top1 = n == 1 and len(ids)>0 and judged.get(int(np.argmax(scores))) in gold
            counts[images[row['image_id']],mi] += np.asarray([
                1,len(judged),n,len(picked),len(picked & gold), n==1,top1,equal,
                n==0,n==0 and equal,n==1 and equal,n>=2,n>=2 and equal],dtype=np.int64)
    totals = counts.sum(axis=0)
    rates = _rates(totals)
    out = {'images': len(images),'queries':len(rows),'gt_target_occurrences':total_gold,
           'covered_gt_target_occurrences':covered,
           'judged_candidate_occurrences':panels,'all_predicted_candidate_occurrences':all_predictions}
    for i, m in enumerate(MODELS):
        out[m] = {'counts':dict(zip(FIELDS,map(int,totals[i]))), 'metrics':{k:_number(v[i]) for k,v in rates.items()}}
    out['delta_optimized_minus_baseline'] = {k:_number(v[1]-v[0]) for k,v in rates.items()}
    out['paired_image_bootstrap'] = _paired_bootstrap(counts,2000,42)
    return out


def score():
    import torch
    from baseline import FrozenBaseline
    from model import PatternAdapter
    from fashion_grounding.grounding.inputs import crop_regions
    from fashion_grounding.grounding.binding import binding_geometry
    from fashion_grounding.encoders.siglip import SiglipEncoder
    torch.set_num_threads(2)
    frozen = load(PANEL)
    assert all(digest(Path(p)) == h for p,h in frozen['hashes'].items())
    cfg = load(CONFIG)['datasets']['fp_combo']
    with (ARCH/'fp_combo.pkl').open('rb') as f:
        data = pickle.load(f)
    assert data['hashes']['candidates'] == cfg['sha256']['candidates']
    pack = data['pack']
    examples = {e['query'].image_id:e for e in data['examples']}
    mapping = load(ASSOCIATIONS)['association']
    base = FrozenBaseline()
    upgraded = PatternAdapter.load(OUT/'adapter.npz')
    with np.load(OUT/'text.npz',allow_pickle=False) as z:
        texts = dict(zip(z['keys'], z['features']))
    release = load(G/'configs/grounding_transformer_20261120.json')
    encoder = None
    records = []
    new_images = []
    for panel in frozen['panels']:
        iid = panel['image_id']
        if iid in examples:
            example = examples[iid]
            vis, geo, cs = example['visual'], example['geometry'], example['candidates']
        else:
            new_images.append(iid)
            if encoder is None:
                encoder = SiglipEncoder(release['snapshot'],release['revision'],'cpu',batch_size=8)
                assert encoder.signature == base.signature
            image, cs = pack.load(iid)
            with image:
                crops = crop_regions(image, cs)
                try:
                    vis = encoder.encode_images(crops)
                    geo = binding_geometry(image,cs)
                finally:
                    for c in crops:
                        c.close()
        ids = [c.candidate_id for c in cs]
        assert ids == [c['candidate_id'] for c in pack.rows[iid]['candidates']]
        qs = panel['queries']
        tx = np.stack([texts[r['query']] for r in qs])
        source = pack.rows[iid]['candidates']
        original = base.score(vis,tx,geo,[c['category_id'] for c in source],[c['score'] for c in source])
        labeled = set(map(int,panel['labeled']))
        judged = {i:gt for i,cid in enumerate(ids) if (gt:=mapping[str(iid)].get(cid)) in labeled}
        assert len(judged) == len(set(judged.values()))
        for q,t,old in zip(qs,tx,original):
            new = upgraded.score(vis,t,old)
            assert new.shape == old.shape and np.isfinite(new).all()
            records.append(dict(image_id=iid, **q, candidate_ids=ids, judged=judged, distinct=panel['distinct'],
                                baseline=old.tolist(), optimized=new.tolist()))
    thresholds = frozen['thresholds']
    overall = summarize(records,thresholds)
    subgroups = {'different_patterns': [r for r in records if r['distinct']>1]}
    for lang in ('en','zh'):
        subgroups[lang] = [r for r in records if r['language']==lang]
    for y in LABELS:
        subgroups['label_'+str(y)] = [r for r in records if r['y']==y]
    result = dict(panel_sha256=digest(PANEL),thresholds=thresholds,overall=overall,
                  subgroups={k:summarize(v,thresholds) for k,v in subgroups.items() if v},
                  new_encoded_image_ids=new_images,rows=records)
    write_new(OUT/'s0-results.json',result)
    print(json.dumps({k: overall[k] for k in ['images','queries','gt_target_occurrences','covered_gt_target_occurrences',
                                            'baseline','optimized']},ensure_ascii=False),flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze',action='store_true')
    action.add_argument('--score',action='store_true')
    args = parser.parse_args()
    freeze() if args.freeze else score()

