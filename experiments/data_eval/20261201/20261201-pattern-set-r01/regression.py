"""Prepare frozen-S0 development replays and score a fixed PatternAdapter on CPU."""
import argparse
import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

BASE = Path('/root/autodl-tmp/fashion-grounding')
GROUND = BASE / 'workspaces/grounding'
ARCH = BASE / 'workspaces/data_eval/outputs/20261120-ranker-architecture-r01'
CROSS = BASE / 'workspaces/data_eval/outputs/20261120-mhp-combo-crossed-r01'
RUNS = BASE / 'runs/grounding'
NATIVE = RUNS / 'transformer-native-dev-20261120-r01'
REPLAY = RUNS / 'detail-feature-pilot-20261129-r01/mhp-pattern-replay'
SIGNATURE = ARCH / 'signature.json'


def load_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def development_config():
    return load_json(GROUND / 'configs/grounding_transformer_dev_20261120.json')['datasets']


def threshold_iou_by_target(pack, image_id, target_ids, annotations):
    from fashion_grounding.data.schema import decode_mask

    image, candidates = pack.load(image_id)
    width, height = image.size
    image.close()
    ids = [candidate.candidate_id for candidate in candidates]
    results = {}
    for target_id in target_ids:
        target = decode_mask(annotations[target_id]['segmentation'], height, width)
        results[target_id] = {}
        for candidate in candidates:
            inter = np.count_nonzero(candidate.mask & target)
            union = np.count_nonzero(candidate.mask | target)
            results[target_id][candidate.candidate_id] = inter / union if union else 0.
    return ids, results


def prepare(source, destination):
    import torch
    from fashion_grounding.grounding.predict import rank_scores
    from fashion_grounding.grounding.transformer import load_transformer
    from fashion_grounding.encoders.siglip import SiglipEncoder

    cfg = development_config()[source]
    for key in ('candidates', 'queries', 'annotations'):
        assert digest(Path(cfg[key])) == cfg['sha256'][key], key
    fp = source == 'fp_combo'
    data_path = ARCH / 'fp_combo.pkl' if fp else CROSS / 'mhp_combo.pkl'
    with data_path.open('rb') as handle:
        data = pickle.load(handle)
    assert data['hashes']['candidates'] == cfg['sha256']['candidates']
    assert data['hashes']['queries'] == cfg['sha256']['queries']
    pack = data['pack']
    examples = {e['query'].image_id: e for e in data['examples']}
    native_eval = load_json(NATIVE / source / 'transformer-full/evaluation.json')
    association = native_eval['association']
    annotations = {a['id']: a for a in load_json(Path(cfg['annotations']))['annotations']}
    signature = load_json(SIGNATURE)
    arrays, rows, by_image = {}, [], defaultdict(list)
    if fp:
        archive = RUNS / 'transformer-handoff-20261120-r01/fp_combo/predicted/final-scores.jsonl'
        scores = {r['query_id']: r for r in load_rows(archive)}
        previous = {r['query_id']: r for r in native_eval['rows']}
        for e, target in zip(data['examples'], data['raw']):
            q = e['query']
            old = previous[q.query_id]
            assert old['target_instance_id'] == target['target_instance_id']
            by_image[q.image_id].append((q.query_id, q.query, q.language, old['target_instance_id'],
                                         e['text'], scores[q.query_id], old, None))
    else:
        torch.set_num_threads(2)
        release = load_json(GROUND / 'configs/grounding_transformer_20261120.json')
        assert digest(SIGNATURE) == release['encoder']['sha256'] or (
            signature == load_json(Path(release['encoder']['path'])))
        encoder = SiglipEncoder(release['snapshot'], release['revision'], 'cpu', batch_size=8)
        assert encoder.signature == signature
        ranker, _ = load_transformer(release, signature, 'transformer-full', 42)
        historical = load_json(REPLAY / 'summary.json')
        assert digest(REPLAY / 'queries_draft.json') == historical['draft_sha256']
        historical = historical['records']['mhp_combo']['rows']
        drafts = load_json(REPLAY / 'queries_draft.json')
        unique = list(dict.fromkeys(q['query'] for q in drafts))
        texts = dict(zip(unique, encoder.encode_texts(unique)))
        for index, (q, history) in enumerate(zip(drafts, historical)):
            assert all(q[k] == history[k] for k in q)
            iid = q['image_id']
            e = examples[iid]
            text = texts[q['query']][None]
            candidates = [SimpleNamespace(candidate_id=c['candidate_id'], category_id=c['category_id'],
                                           score=c['score']) for c in pack.rows[iid]['candidates']]
            base = rank_scores(e['visual'], text, encoder.logit_scale, encoder.logit_bias)
            base = ranker.score(e['visual'], text, e['geometry'], base, candidates)
            archive_scores = {'scores': base, 'candidate_ids': [c.candidate_id for c in candidates]}
            old = {'selected_candidate_id': history['choices']['transformer'], 'correct': history['correct']['transformer']}
            detail = {'case': q['case'], 'draft_status': q['status'], 'nov29_fused_correct': history['correct']['fused']}
            by_image[iid].append((f'mhp-draft-{index+1:02}', q['query'], q['language'], q['target_id'],
                                  text, archive_scores, old, detail))
    for iid, group in by_image.items():
        e = examples[iid]
        ids, iou = threshold_iou_by_target(pack, iid, {q[3] for q in group}, annotations)
        assert ids == [c.candidate_id for c in e['candidates']]
        arrays[f'v{iid}'] = e['visual']
        mapping = association[str(iid)]
        for qid, query, lang, target, text, archive_scores, old, extra in group:
            assert ids == archive_scores['candidate_ids']
            score = np.asarray(archive_scores['scores'], dtype=np.float32)
            chosen = ids[int(np.argmax(score))]
            assert chosen == old['selected_candidate_id'] and (mapping.get(chosen) == target) == old['correct']
            if fp:
                assert abs(iou[target][chosen] - old['target_mask_iou']) < 1e-6
            seq = len(rows)
            arrays[f't{seq}'] = text
            arrays[f'b{seq}'] = score
            rows.append(dict(query_id=qid, query=query, language=lang, image_id=iid,
                             target_instance_id=target, candidate_ids=ids,
                             strict=[mapping.get(x) == target for x in ids],
                             mask_iou=[iou[target][x] for x in ids], **(extra or {})))
    assert len(rows) == (642 if fp else 16)
    np.savez_compressed(destination / f'{source}.npz', **arrays)
    (destination / f'{source}.json').write_text(json.dumps(
        {'hashes': cfg['sha256'], 'features_sha256': digest(data_path), 'encoder': digest(SIGNATURE),
         'notes': 'FP archive fixed baseline. MHP draft baseline recomputed with original CPU SigLIP text and verified choice by choice.',
         'rows': rows}, ensure_ascii=False))
    print('Prepared', source, len(rows), len(by_image), flush=True)


def evaluate(source, destination, adapter, model_path):
    import model
    assert Path(model.__file__).resolve().parent == model_path.parent.resolve()
    fixed = model.PatternAdapter.load(model_path)
    panel = destination / f'{source}.json'
    examples = load_json(panel)['rows']
    output = []
    with np.load(destination / f'{source}.npz', allow_pickle=False) as cache:
        for seq, row in enumerate(examples):
            visual, text, baseline = cache[f'v{row["image_id"]}'], cache[f't{seq}'], cache[f'b{seq}']
            scores = np.asarray(fixed.score(visual, text, baseline))
            assert scores.shape == baseline.shape and np.isfinite(scores).all()
            old, new = int(baseline.argmax()), int(scores.argmax())
            output.append(dict(**row, baseline_choice=row['candidate_ids'][old], adapted_choice=row['candidate_ids'][new],
                               baseline_correct=row['strict'][old], adapted_correct=row['strict'][new],
                               baseline_mask_success=row['mask_iou'][old] >= .5,
                               adapted_mask_success=row['mask_iou'][new] >= .5,
                               baseline_scores=baseline.tolist(), adapted_scores=scores.tolist()))
    fields = ['baseline_correct', 'adapted_correct', 'baseline_mask_success', 'adapted_mask_success']
    summary = {f: sum(row[f] for row in output) for f in fields}
    summary.update(queries=len(output), images=len({r['image_id'] for r in output}),
                   changed=sum(r['baseline_choice'] != r['adapted_choice'] for r in output),
                   fixed=sum(not r['baseline_correct'] and r['adapted_correct'] for r in output),
                   broken=sum(r['baseline_correct'] and not r['adapted_correct'] for r in output),
                   encoder_sha256=digest(SIGNATURE), model_sha256=digest(model_path), panel_sha256=digest(panel))
    assert summary['baseline_correct'] == (592 if source=='fp_combo' else 11)
    if source == 'fp_combo':
        assert summary['baseline_mask_success'] == 606
    else:
        summary['former_fused_probe_correct'] = sum(r['nov29_fused_correct'] for r in output)
        assert summary['former_fused_probe_correct'] == 13
    with (destination / f'{source}-{adapter}-evaluation.json').open('x') as handle:
        json.dump({'summary': summary, 'rows': output}, handle, ensure_ascii=False)
    print(source, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--source', choices=('fp_combo','mhp_combo'), required=True)
    parser.add_argument('--run', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--model-file', default='adapter.npz', help='Frozen adapter file in run directory')
    args = parser.parse_args()
    destination = args.run / 'regression'
    destination.mkdir(exist_ok=True)
    if args.prepare:
        prepare(args.source, destination)
    else:
        evaluate(args.source, destination, Path(args.model_file).stem, args.run / args.model_file)

