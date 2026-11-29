"""Screen unused eligible images for a human review of same-category pattern contrasts."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from fashion_grounding.data.schema import decode_mask, read_json, require, safe_path, sha256, write_json
from scripts.prepare_detail_feature_study import PATTERNS, TYPE_NAMES, attribute


def select(package, excluded_manifests, plans, destination):
    manifest=package/"image_manifest.json"
    annotations=package/"annotations_coco.json"
    excluded=[]
    for path in excluded_manifests:
        excluded.extend(read_json(path)["images"])
    for path in plans:
        plan=read_json(path)
        excluded.extend(r["image"] for rows in plan["sets"].values() for r in rows)
        excluded.extend(r["image"] for group in plan["pairs"] for r in group)
    old_groups,old_hashes=({r[key] for r in excluded} for key in ("group_id","sha256"))
    images={r["image_id"]:r for r in read_json(manifest)["images"]
            if r["group_id"] not in old_groups and r["sha256"] not in old_hashes}
    records=defaultdict(list)
    for a in read_json(annotations)["annotations"]:
        label=attribute(a)
        if (label is not None and a["image_id"] in images and a["source_category_id"] in TYPE_NAMES
                and not a["iscrowd"] and a["area"]>=2000 and min(a["bbox"][2:])>=32):
            records[a["image_id"],a["source_category_id"]].append((label,a))
    output=[]
    for (image_id,cat),items in records.items():
        if len({label for label,a in items})<2:
            continue
        im=images[image_id]
        require(im["split"]=="train","review queue can use only eligible training images")
        path=safe_path(package,im["file_name"])
        require(sha256(path)==im["sha256"],"review image changed")
        with Image.open(path) as opened:
            pixels=np.asarray(opened.convert("RGB"))
        decoded=[]
        for label,a in items:
            mask=decode_mask(a["segmentation"],im["height"],im["width"])
            decoded.append((label,a,mask,np.median(pixels[mask],axis=0)))
        for (l,a,ma,ca),(r,b,mb,cb) in combinations(decoded,2):
            low,high=sorted([a["area"],b["area"]])
            if l==r or low*6<high or (ma&mb).sum()>.1*min(int(ma.sum()),int(mb.sum())):
                continue
            color_gap=float(np.linalg.norm((ca-cb)/255))
            en,zh=TYPE_NAMES[cat]
            def proposed(label,ann):
                attr_en,attr_zh=PATTERNS[label]
                return {"instance_id":ann["id"],"source_annotation_id":ann["source_annotation_id"],
                        "bbox_xywh":ann["bbox"],"attribute_id":label,"en":f"the {attr_en} {en}","zh":f"{attr_zh}的{zh}"}
            output.append({"image_id":image_id,"group_id":im["group_id"],"image_file":str(path),
                           "review_status":"needs_independent_review","color_gap":round(color_gap,4),
                           "targets":[proposed(l,a),proposed(r,b)]})
    output.sort(key=lambda obj:(obj["color_gap"],obj["image_id"]))
    shortlist=[]
    used=set()
    for obj in output:
        if obj["group_id"] not in used:
            shortlist.append(obj)
            used.add(obj["group_id"])
    write_json(destination,{"scope":"proposed query pairs from official attributes; no evaluation or human approval",
                            "source":str(package),"inputs":{str(manifest):sha256(manifest),str(annotations):sha256(annotations)},
                            "review_queue":shortlist})
    print({"candidate_pairs":len(output),"independent_review_images":len(shortlist),
           "median_rgb_gap_lt_0_20":sum(r["color_gap"]<.2 for r in shortlist)},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",type=Path,required=True)
    p.add_argument("--exclude-manifest",type=Path,action="append",required=True)
    p.add_argument("--exclude-plan",type=Path,action="append",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    select(a.package,a.exclude_manifest,a.exclude_plan,a.output)
