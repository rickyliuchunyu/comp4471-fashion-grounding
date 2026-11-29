"""Freeze Fashionpedia detail cohorts and encode aligned candidate views."""
import argparse
from collections import defaultdict
from hashlib import sha256 as hash_bytes
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from fashion_grounding.data.schema import decode_mask, mask_box, read_json, require, safe_path, sha256, write_json
from fashion_grounding.grounding.inputs import CandidatePack

PATTERNS = {
    317: ("plain", "纯色"),
    322: ("checkered", "格纹"),
    323: ("polka-dot", "波点"),
    325: ("floral", "花卉图案"),
    328: ("striped", "条纹"),
}

TYPE_NAMES = {
    0: ("shirt", "衬衫"),
    1: ("top", "上衣"),
    8: ("skirt", "半身裙"),
    10: ("dress", "连衣裙"),
}
VIEWS = ("full", "masked", "core")


def partition(group_id):
    bucket = int.from_bytes(hash_bytes(("detail-v1:" + group_id).encode()).digest()[:4], "big") % 100
    return "fit" if bucket < 60 else "tune" if bucket < 80 else "holdout"


def attribute(annotation):
    present = set(annotation["attribute_ids"]) & PATTERNS.keys()
    # Reject multiple official pattern labels, including labels outside this study.
    all_patterns = set(annotation["attribute_ids"]) & set(range(317, 333))
    return next(iter(present)) if len(present) == len(all_patterns) == 1 else None


def isolated(first, second):
    bx, by, bw, bh = first["bbox"]
    x, y, w, h = second["bbox"]
    intersection = max(0, min(bx+bw, x+w)-max(bx, x)) * max(0, min(by+bh, y+h)-max(by, y))
    small, large = sorted((first["area"], second["area"]))
    return small*4 >= large and intersection <= 0.2*min(bw*bh, w*h)


def plan(package, previously_seen, out):
    files = {name: package / name for name in ("image_manifest.json", "annotations_coco.json")}
    images = {r["image_id"]: r for r in read_json(files["image_manifest.json"])["images"]}
    seen = read_json(previously_seen)["images"]
    old_groups, old_hashes = ({r[key] for r in seen} for key in ("group_id", "sha256"))
    pools, by_image = defaultdict(list), defaultdict(list)
    for a in read_json(files["annotations_coco.json"])["annotations"]:
        label = attribute(a)
        category = a["source_category_id"]
        if label is None or category not in TYPE_NAMES or a["iscrowd"] or a["area"] < 3500 or min(a["bbox"][2:]) < 40:
            continue
        image = images[a["image_id"]]
        require(image["split"] == "train", "detail study requires the eligible training pool")
        row = {"id": a["id"], "label": label, "source_category": category, "image_id": a["image_id"],
               "bbox": a["bbox"], "area": a["area"], "segmentation": a["segmentation"],
               "image": image}
        by_image[(a["image_id"], category)].append(row)
    pairs = []
    reserved = set()
    for (image_id, category), instances in sorted(by_image.items()):
        image = images[image_id]
        if image["group_id"] in old_groups or image["sha256"] in old_hashes or image["group_id"] in reserved:
            continue
        options = [(a,b) for a,b in combinations(instances,2)
                   if a["label"] != b["label"] and min(a["area"],b["area"])>=5000 and isolated(a,b)]
        if options:
            pairs.append(options[0])
            reserved.add(image["group_id"])
    for instances in by_image.values():
        for row in instances:
            image = row["image"]
            if image["group_id"] in reserved:
                continue
            split = partition(image["group_id"])
            if split != "fit" and (image["group_id"] in old_groups or image["sha256"] in old_hashes):
                continue
            pools[split, row["source_category"], row["label"]].append(row)
    selected = defaultdict(list)
    counts = {}
    for split, limit in (("fit", 55), ("tune", 18), ("holdout", 18)):
        for category in TYPE_NAMES:
            options = [pools[split,category,label] for label in PATTERNS]
            unique = []
            for rows in options:
                by_group = {}
                for row in sorted(rows,key=lambda r:hash_bytes(str(r["id"]).encode()).digest()):
                    by_group.setdefault(row["image"]["group_id"],row)
                unique.append(list(by_group.values()))
            limit_here = min(limit, *(len(rows) for rows in unique))
            require(limit_here >= 5, f"small study class in {split}/{category}")
            for rows in unique:
                selected[split].extend(rows[:limit_here])
            counts[f"{split}/{category}/per_pattern"] = limit_here
    groups = {k:{r["image"]["group_id"] for r in v} for k,v in selected.items()}
    require(all(not (groups[a]&groups[b]) for a,b in combinations(groups,2)), "image groups overlap")
    require(not any(s & reserved for s in groups.values()), "paired diagnostic overlaps fit")
    record={"package":str(package),"inputs":{str(p):sha256(p) for p in files.values()},
            "previously_seen_sha256":sha256(previously_seen),"sets":selected,"pairs":pairs,"cell_counts":counts}
    write_json(out, record)
    print({**{k:len(v) for k,v in selected.items()},"strict_pairs":len(pairs),"cells":counts}, flush=True)


def candidate_views(image, mask, bbox):
    region = image.crop(tuple(bbox))
    x1,y1,x2,y2 = bbox
    inside = mask[y1:y2,x1:x2]
    masked = Image.composite(region, Image.new("RGB", region.size, (127,127,127)),
                             Image.fromarray(inside.astype(np.uint8)*255))
    height,width = inside.shape
    # Maximize visible mask fraction in a 60% crop. Ties prefer centered windows.
    w,h = max(1,round(width*.6)),max(1,round(height*.6))
    offsets = ((x,y) for x in sorted(set(np.linspace(0,width-w,5,dtype=int)))
               for y in sorted(set(np.linspace(0,height-h,5,dtype=int))))
    x,y = max(offsets,key=lambda xy:(int(inside[xy[1]:xy[1]+h,xy[0]:xy[0]+w].sum()),
                    -(2*xy[0]+w-width)**2-(2*xy[1]+h-height)**2))
    return region,masked,masked.crop((x,y,x+w,y+h))


def encode(plan_path, release_path, dev_path, out, device):
    from fashion_grounding.encoders.siglip import SiglipEncoder
    from scripts.fit_detail_feature_study import task_spec

    study = read_json(plan_path)
    labels,categories,term=task_spec(study.get("task","pattern"))
    for file, digest in study["inputs"].items():
        require(sha256(file) == digest, "study source changed: " + file)
    release = read_json(release_path)
    dev = read_json(dev_path)["datasets"]["fp_combo"]
    require(all(sha256(dev[key])==dev["sha256"][key] for key in ("candidates","queries")),
            "reviewed development inputs changed")
    model = SiglipEncoder(release["snapshot"],release["revision"],device,batch_size=24)
    reference = read_json(release["encoder"]["path"])
    require({k:v for k,v in model.signature.items() if k!="device"} ==
            {k:v for k,v in reference.items() if k!="device"}, "encoder signature differs")

    all_study = {r["id"]:r for rows in study["sets"].values() for r in rows}
    all_study.update({r["id"]:r for pair in study["pairs"] for r in pair})
    study_by_image = defaultdict(list)
    for row in all_study.values():
        study_by_image[row["image_id"]].append(row)
    batch, keys, blocks = [], [], []
    def flush():
        rows=model.encode_images(batch).reshape(-1,len(VIEWS),model.dimension)
        for im in batch:
            im.close()
        blocks.append(rows)
        batch.clear()
    def collect(key, image, mask, box):
        keys.append(key)
        batch.extend(candidate_views(image,mask,box))
        if len(batch)>=72:
            flush()
        if len(keys)%200==0:
            print("cached views for",len(keys),"candidates",flush=True)
    package = Path(study["package"])
    for image_rows in study_by_image.values():
        info=image_rows[0]["image"]
        path=safe_path(package,info["file_name"])
        require(sha256(path)==info["sha256"],"study image changed")
        with Image.open(path) as opened:
            image=opened.convert("RGB")
            for row in image_rows:
                mask=decode_mask(row["segmentation"],image.height,image.width)
                collect("study:"+str(row["id"]),image,mask,mask_box(mask))
            image.close()
    pack=CandidatePack(dev["candidates"])
    dev_ids=sorted({q["image_id"] for q in _jsonl(dev["queries"]) if term(q["query"]) is not None})
    for iid in dev_ids:
        image,candidates=pack.load(iid)
        with image:
            for candidate in candidates:
                collect("dev:"+candidate.candidate_id,image,candidate.mask,candidate.bbox_xyxy)
    if batch:
        flush()
    anchors = {}
    for category,(en,zh) in categories.items():
        for label,(en_attr,zh_attr) in labels.items():
            anchors[f"{category}/{label}/en"]=f"the {en_attr} {en}"
            anchors[f"{category}/{label}/zh"]=f"{zh_attr}的{zh}"
    text = model.encode_texts(list(anchors.values()))
    np.savez(out,keys=np.asarray(keys),features=np.concatenate(blocks),anchor_keys=np.asarray(list(anchors)),anchors=text)
    write_json(out.with_suffix(".json"),{"encoder":model.signature,"views":list(VIEWS),
               "candidates":len(keys),"plan_sha256":sha256(plan_path),"features_sha256":sha256(out),
               "dev_sha256":dev["sha256"],"anchor_queries":anchors})
    print("encoded",len(keys),"candidates",flush=True)


def _jsonl(path):
    import json
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest="command",required=True)
    p=commands.add_parser("plan")
    for arg in ("package","previously-seen","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    p=commands.add_parser("encode")
    for arg in ("plan","release","dev","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--device",default="cpu")
    args=cli.parse_args()
    if args.command=="plan":
        plan(args.package,args.previously_seen,args.output)
    else:
        encode(args.plan,args.release,args.dev,args.output,args.device)
