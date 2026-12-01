"""CPU replay of the released transformer-full scoring path on an ordered candidate set.

Run with PYTHONPATH set to the released grounding workspace's src directory.
Visual/text features must use the released SigLIP 2 signature and its normalization.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fashion_grounding.data.schema import decode_mask, mask_box, read_json
from fashion_grounding.grounding.binding import binding_geometry
from fashion_grounding.grounding.inputs import Candidate
from fashion_grounding.grounding.predict import rank_scores
from fashion_grounding.grounding.transformer import load_transformer


GROUNDING_WORKSPACE = Path("/root/autodl-tmp/fashion-grounding/workspaces/grounding")
DEFAULT_RELEASE = GROUNDING_WORKSPACE / "configs/grounding_transformer_20261120.json"


def candidates_from_records(image, records):
    """Build GT Candidates from converted COCO records; exact mask bounds match the GT pack."""
    candidates = []
    for row in records:
        if isinstance(row, Candidate):
            candidates.append(row)
            continue
        if "mask" in row:
            mask = np.asarray(row["mask"], dtype=bool)
        else:
            mask = decode_mask(row["segmentation"], image.height, image.width)
        if mask.shape != (image.height, image.width) or not mask.any():
            raise ValueError("Candidate mask must match the image and be nonempty")
        box = tuple(mask_box(mask))
        if "bbox_xyxy" in row and tuple(row["bbox_xyxy"]) != box:
            raise ValueError("Candidate box differs from mask bounds")
        candidate_id = row["candidate_id"] if "candidate_id" in row else row["id"]
        candidates.append(Candidate(str(candidate_id), int(row["category_id"]), row.get("score"),
                                    box, mask, row.get("decoder_query_id")))
    return candidates


def geometry_from_records(image, records):
    return binding_geometry(image, candidates_from_records(image, records))


class FrozenBaseline:
    def __init__(self, release_path=DEFAULT_RELEASE, signature=None, seed=42):
        release = read_json(Path(release_path))
        self.signature = read_json(Path(release["encoder"]["path"])) if signature is None else signature
        self.ranker, self.metadata = load_transformer(release, self.signature, "transformer-full", seed)

    def score_candidates(self, visual, text, geometry, candidates):
        """Return [queries, candidates] scores in caller order, using the release implementation."""
        visual = np.ascontiguousarray(visual, dtype=np.float32)
        text = np.ascontiguousarray(np.atleast_2d(text), dtype=np.float32)
        geometry = np.ascontiguousarray(geometry, dtype=np.float32)
        size = len(candidates)
        dimension = self.signature["dimension"]
        if visual.shape != (size, dimension) or geometry.shape != (size, 24):
            raise ValueError("Unexpected visual/geometry shape or candidate count")
        if text.ndim != 2 or text.shape[1] != dimension:
            raise ValueError("Unexpected text embedding shape")
        if not all(1 <= candidate.category_id <= 8 for candidate in candidates):
            raise ValueError("Expected project category IDs 1 through 8")
        scores = np.empty((len(text), size), dtype=np.float32)
        if not size:
            return scores
        for i in range(len(text)):
            query = text[i:i + 1]
            base = rank_scores(visual, query, self.signature["logit_scale"], self.signature["logit_bias"])
            scores[i] = self.ranker.score(visual, query, geometry, base, candidates)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite baseline scores")
        return scores

    def score(self, visual, text, geometry, category_ids, detector_scores=None):
        """Array-based equivalent for precomputed feature packs; GT may omit detector scores."""
        if detector_scores is None:
            detector_scores = [None] * len(category_ids)
        if len(detector_scores) != len(category_ids):
            raise ValueError("Detector scores and category IDs have different lengths")
        candidates = [SimpleNamespace(category_id=int(k), score=s)
                      for k, s in zip(category_ids, detector_scores)]
        return self.score_candidates(visual, text, geometry, candidates)

