"""Build and evaluate a sleeve-length probe using unambiguous part-to-garment containment."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256 as hash_bytes
from itertools import combinations
from pathlib import Path
import re

import numpy as np

from fashion_grounding.data.schema import decode_mask, read_json, require, sha256, write_json
from scripts.prepare_detail_feature_study import isolated, partition

SLEEVES = {157: ("short-sleeved", "短袖"), 160: ("long-sleeved", "长袖")}
SLEEVE_LENGTHS = set(range(156,161))
CATEGORIES = (0,1)
TERMS = {157:r"短袖|\bshort[ -]sleeve(?:d|s)?\b",160:r"长袖|\blong[ -]sleeve(?:d|s)?\b"}


def sleeve_term(text):
    matches=[label for label, pattern in TERMS.items() if re.search(pattern,text,re.I)]
    return matches[0] if len(matches)==1 else None


def bbox_contains(parent, part):
    x,y,w,h=parent
    px,py,pw,ph=part
    overlap=max(0,min(x+w,px+pw)-max(x,px))*max(0,min(y+h,py+ph)-max(y,py))
    return overlap/max(pw*ph,1)


def align_image(image, parents, parts):
    size=image["height"],image["width"]
    masks={}
    labels=defaultdict(list)
    for part in parts:
        if part["area"]<180:
            continue
        found=set(part["attribute_ids"])&SLEEVE_LENGTHS
        if len(found)!=1:
            continue
        shortlisted=[p for p in parents if bbox_contains(p["bbox"],part["bbox"])>.15]
        if not shortlisted or not any(bbox_contains(p["bbox"],part["bbox"])>=.85 for p in shortlisted):
            continue
        sleeve=decode_mask(part["segmentation"],*size)
        n=int(sleeve.sum())
        if n<=0:
            continue
        m=[]
        for parent in shortlisted:
            key=parent["id"]
            if key not in masks:
                masks[key]=decode_mask(parent["segmentation"],*size)
            fraction=float(np.logical_and(sleeve,masks[key]).sum())/n
            m.append((fraction,key))
        m.sort(reverse=True)
        if m[0][0]>=.85 and (len(m)==1 or m[1][0]<=.20):
            labels[m[0][1]].append((next(iter(found)),part["id"],round(m[0][0],5)))
    accepted=[]
    for p in parents:
        support=labels[p["id"]]
        codes={e[0] for e in support}
        if len(codes)==1 and next(iter(codes)) in SLEEVES and p["source_category_id"] in CATEGORIES:
            accepted.append({"id":p["id"],"label":next(iter(codes)), "support":support,
                             "source_category":p["source_category_id"],"bbox":p["bbox"],"area":p["area"],
                             "segmentation":p["segmentation"],"image":image,"image_id":image["image_id"]})
    return accepted


def plan(raw, package, previous, output):
    image_path=package/"image_manifest.json"
    annotation_path=package/"annotations_coco.json"
    image_rows=read_json(image_path)["images"]
    images={r["image_id"]:r for r in image_rows}
    old=read_json(previous)["images"]
    seen_groups,seen_hashes=({r[key] for r in old} for key in ("group_id","sha256"))
    parent=defaultdict(list)
    for a in read_json(annotation_path)["annotations"]:
        if not a["iscrowd"]:
            parent[a["image_id"]].append(a)
    source_to_image={int(r["source_image_id"]):r["image_id"] for r in image_rows}
    part=defaultdict(list)
    archive=read_json(raw)
    require(any(c["id"]==31 and c["name"]=="sleeve" for c in archive["categories"]),"unexpected sleeve category")
    for a in archive["annotations"]:
        if a["category_id"]==31 and not a["iscrowd"] and a["image_id"] in source_to_image:
            part[source_to_image[a["image_id"]]].append(a)
    del archive
    quotas={"fit":70,"tune":22,"holdout":23}
    buckets=defaultdict(list)
    pairs=[]
    scanned=0
    for iid in sorted(part,key=lambda i:hash_bytes(("sleeve-v1:"+str(i)).encode()).digest())[:6500]:
        image=images[iid]
        require(image["split"]=="train","unsafe sleeve source split")
        fold=partition(image["group_id"])
        if fold!="fit" and (image["group_id"] in seen_groups or image["sha256"] in seen_hashes):
            continue
        garment=parent[iid]
        cats={p["source_category_id"] for p in garment if p["area"]>=3500 and min(p["bbox"][2:])>=40} & set(CATEGORIES)
        remaining={c for c in cats if any(len(buckets[fold,c,label])<quotas[fold] for label in SLEEVES)}
        if not remaining:
            continue
        rows=align_image(image,garment,part[iid])
        scanned+=1
        for row in rows:
            cell=(fold,row["source_category"],row["label"])
            if row["area"]>=3500 and min(row["bbox"][2:])>=40 and len(buckets[cell])<quotas[fold]:
                if all(row["image"]["group_id"]!=x["image"]["group_id"] for x in buckets[cell]):
                    buckets[cell].append(row)
        if fold=="holdout":
            options=[(a,b) for a,b in combinations(rows,2)
                     if a["label"]!=b["label"] and a["source_category"]==b["source_category"]
                     and min(a["area"],b["area"])>=5000 and isolated(a,b)]
            if options:
                pairs.append(options[0])
    selected=defaultdict(list)
    for fold in quotas:
        for cat in CATEGORIES:
            queues=[buckets[fold,cat,label] for label in SLEEVES]
            n=min(map(len,queues))
            require(n>=8,f"sleeve pilot too scarce in {fold}/{cat}: {n}")
            for rows in queues:
                selected[fold].extend(rows[:n])
    groups={k:{r["image"]["group_id"] for r in v} for k,v in selected.items()}
    require(all(not groups[a]&groups[b] for a,b in combinations(groups,2)),"sleeve groups overlap")
    fields={str(p):sha256(p) for p in (raw,image_path,annotation_path)}
    write_json(output,{"task":"sleeve","package":str(package),"inputs":fields,"previously_seen_sha256":sha256(previous),
                      "sets":selected,"pairs":pairs,"scanned_images":scanned,
                      "candidate_part_counts":{str(k):len(v) for k,v in buckets.items()}})
    print({"scanned_images":scanned,"counts":{k:len(v) for k,v in selected.items()},
           "strict_pairs":len(pairs),"matched_sleeves_per_instance":dict(Counter(
                  len(row["support"]) for rows in selected.values() for row in rows))},flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ("raw","package","previous","output"):
        cli.add_argument("--"+arg,type=Path,required=True)
    params=cli.parse_args()
    plan(params.raw,params.package,params.previous,params.output)
