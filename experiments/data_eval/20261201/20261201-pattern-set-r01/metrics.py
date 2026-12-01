"""Compare two models on independently labelled instance panels from held-out images."""

import numbers

import numpy as np


MODELS = ("baseline", "optimized")
# Sufficient statistics additive at the image level, including bilingual repeats.
FIELDS = (
    "queries", "instances_evaluated", "target_instances", "predicted_instances",
    "true_positives", "single_queries", "top1_correct", "exact_queries",
    "empty_queries", "empty_exact", "single_exact", "multi_queries", "multi_exact",
)
COL = {field: i for i, field in enumerate(FIELDS)}


def _prepare(records):
    prepared = []
    for row in records:
        scores = {m: np.asarray(row[m], dtype=np.float64) for m in MODELS}
        size = scores["baseline"].size
        if any(x.shape != (size,) or not np.isfinite(x).all() for x in scores.values()):
            raise ValueError("Each model needs one finite score per candidate in manifest order.")
        ids = list(row["targets"])
        if (any(not isinstance(i, numbers.Integral) or isinstance(i, (bool, np.bool_))
                or not 0 <= i < size for i in ids) or len(set(ids)) != len(ids)):
            raise ValueError("Targets must be distinct, in-bounds, zero-based integer indices.")
        target = np.zeros(size, dtype=bool)
        target[ids] = True
        prepared.append((row["image_id"], row["language"], target, scores))
    if not prepared:
        raise ValueError("An empty tuning or evaluation panel gives no evidence.")
    return prepared


def _choose_threshold(rows, model):
    """Ties in score are indivisible. Prefer the strictest equally good threshold."""
    scores = np.concatenate([r[3][model] for r in rows])
    targets = np.concatenate([r[2] for r in rows])
    positives = int(targets.sum())
    if not positives or positives == targets.size:
        raise ValueError("Threshold fitting requires both matched and unmatched candidates.")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    # Test every possible nonempty prediction set in O(n log n).
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), scores.size - 1]
    tp = np.cumsum(targets[order], dtype=np.int64)[ends]
    f1 = (2.0 * tp) / (positives + ends + 1)
    best = int(np.argmax(f1))
    return float(sorted_scores[ends[best]]), float(f1[best])


def _row_counts(target, scores, threshold):
    predicted = scores >= threshold
    n_target = int(target.sum())
    empty, single, multi = n_target == 0, n_target == 1, n_target >= 2
    exact = bool(np.array_equal(target, predicted))
    top1 = single and bool(target[np.argmax(scores)])
    return np.array([
        1, target.size, n_target, predicted.sum(), (target & predicted).sum(),
        single, top1, exact, empty, empty and exact, single and exact, multi, multi and exact,
    ], dtype=np.int64)


def _ratio(numerator, denominator):
    # Support batched bootstrap draws, with undefined results represented by NaN.
    out = np.full(np.shape(numerator), np.nan, dtype=float)
    return np.divide(numerator, denominator, out=out, where=denominator != 0)


def _rates(totals):
    c = {field: totals[..., idx] for field, idx in COL.items()}
    tp, predicted, gold = c["true_positives"], c["predicted_instances"], c["target_instances"]
    return {
        "micro_precision": _ratio(tp, predicted),
        "micro_recall": _ratio(tp, gold),
        "micro_f1": _ratio(2 * tp, predicted + gold),
        "top1_single_accuracy": _ratio(c["top1_correct"], c["single_queries"]),
        "exact_set_accuracy": _ratio(c["exact_queries"], c["queries"]),
        "empty_exact_accuracy": _ratio(c["empty_exact"], c["empty_queries"]),
        "single_exact_accuracy": _ratio(c["single_exact"], c["single_queries"]),
        "multi_exact_accuracy": _ratio(c["multi_exact"], c["multi_queries"]),
        "empty_false_positive_rate": _ratio(c["empty_queries"] - c["empty_exact"], c["empty_queries"]),
    }


def _number(value):
    return float(value) if np.isfinite(value) else None


def _paired_bootstrap(image_counts, n_draws, seed):
    """Resample image blocks jointly for both models, keeping every query on a drawn image."""
    n_images = image_counts.shape[0]
    if n_draws == 0 or n_images < 2:
        return {}
    rng = np.random.default_rng(seed)
    chunks = {}
    block_size = max(1, min(128, 500_000 // n_images))
    for start in range(0, n_draws, block_size):
        n = min(block_size, n_draws - start)
        # Counts avoid materializing a [draw, image, model, stat] tensor.
        draws = rng.integers(n_images, size=(n, n_images))
        weights = np.zeros((n, n_images), dtype=np.int64)
        np.add.at(weights, (np.arange(n)[:, None], draws), 1)
        totals = (weights @ image_counts.reshape(n_images, -1)).reshape(n, 2, len(FIELDS))
        for k, v in _rates(totals).items():
            chunks.setdefault(k, []).append(v[:, 1] - v[:, 0])

    intervals = {}
    for k, parts in chunks.items():
        values = np.concatenate(parts)
        defined = values[np.isfinite(values)]
        intervals[k] = {
            "ci95": [float(x) for x in np.quantile(defined, [0.025, 0.975])] if defined.size else None,
            "defined_draws": int(defined.size),
        }
    return intervals


def _summary(rows, thresholds, bootstrap, seed):
    image_index = {key: i for i, key in enumerate(dict.fromkeys(r[0] for r in rows))}
    counts = np.zeros((len(image_index), 2, len(FIELDS)), dtype=np.int64)
    for image, _, target, scores in rows:
        for model_id, model in enumerate(MODELS):
            counts[image_index[image], model_id] += _row_counts(target, scores[model], thresholds[model])
    totals = counts.sum(axis=0)
    rates = _rates(totals)
    output = {"images": len(image_index), "queries": len(rows)}
    for i, model in enumerate(MODELS):
        output[model] = {
            "counts": {field: int(totals[i, j]) for j, field in enumerate(FIELDS)},
            "metrics": {k: _number(v[i]) for k, v in rates.items()},
        }
    output["delta_optimized_minus_baseline"] = {k: _number(v[1] - v[0]) for k, v in rates.items()}
    output["paired_image_bootstrap"] = _paired_bootstrap(counts, bootstrap, seed)
    return output


def evaluate_experiment(tune_records, eval_records, bootstrap=2000, seed=42):
    """Expect records with image_id, language, query, targets, baseline, optimized.

    Scores are ordered per candidate. Predictions use score >= cutoff. Both
    cutoffs are fitted independently on the pooled bilingual tuning panel and
    transferred unchanged to all evaluation reports. All reported rates and
    confidence bounds use the scale [0, 1], with signed differences in [-1, 1].
    """
    if not isinstance(bootstrap, numbers.Integral) or bootstrap < 0:
        raise ValueError("bootstrap must be a nonnegative integer.")
    tune, evaluation = _prepare(tune_records), _prepare(eval_records)
    tune_ids = {r[0] for r in tune}
    if tune_ids.intersection(r[0] for r in evaluation):
        raise ValueError("Tuning and evaluation share images.")
    fits = {m: _choose_threshold(tune, m) for m in MODELS}
    thresholds = {m: v[0] for m, v in fits.items()}
    by_language = {}
    for language in sorted({r[1] for r in evaluation}):
        rows = [r for r in evaluation if r[1] == language]
        by_language[language] = _summary(rows, thresholds, bootstrap, seed)
    return {
        "thresholds": thresholds,
        "threshold_selection": "Maximize pooled tuning micro-F1, stricter threshold on ties, inclusive >=.",
        "tuning_images": len(tune_ids),
        "tuning_queries": len(tune),
        "tuning_micro_f1": {m: v[1] for m, v in fits.items()},
        "bootstrap_draws": int(bootstrap),
        "bootstrap_seed": int(seed),
        "overall": _summary(evaluation, thresholds, bootstrap, seed),
        "by_language": by_language,
    }

