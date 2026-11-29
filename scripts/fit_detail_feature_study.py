"""Train pattern probes, compare held-out inputs, and test a frozen reranking rule."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

from fashion_grounding.data.schema import read_json, require, sha256, write_json
from fashion_grounding.grounding.inputs import CandidatePack
from fashion_grounding.grounding.predict import stage_inputs
from scripts.evaluate_predictions import evaluate_files
from scripts.prepare_detail_feature_study import PATTERNS, TYPE_NAMES, VIEWS, _jsonl

PATTERN_TERMS = {
    317: r"纯色|素色|无图案|\b(?:plain|solid-colou?red)\b",
    322: r"格纹|格子|\b(?:checkered|checked|plaid)\b",
    323: r"波点|圆点图案|\bpolka[ -]dot(?:ted|s)?\b",
    325: r"花卉图案|碎花|花卉印花|\bfloral\b",
    328: r"条纹|横条|竖条|\b(?:striped|stripes)\b",
}


def detail_term(query):
    matches = [label for label,pattern in PATTERN_TERMS.items() if re.search(pattern,query,re.IGNORECASE)]
    return matches[0] if len(matches) == 1 else None


def task_spec(task):
    if task=="pattern":
        return PATTERNS, TYPE_NAMES, detail_term
    from scripts.prepare_sleeve_feature_study import CATEGORIES, SLEEVES, sleeve_term
    require(task=="sleeve", "unknown detail study")
    return SLEEVES, {k:TYPE_NAMES[k] for k in CATEGORIES}, sleeve_term


def features(views, mode):
    if mode=="fused":
        return views.reshape(len(views), -1)/np.sqrt(len(VIEWS))
    return views[:,VIEWS.index(mode)]


def design(views,mode,center):
    values=features(views,mode)
    return values-center


def fit_probe(x,y,x_tune,y_tune,class_count):
    center=x.mean(axis=0)
    z=x-center
    targets=np.eye(class_count)[y]
    intercept=targets.mean(axis=0)
    eigen, vectors=np.linalg.eigh(z@z.T)
    projected=vectors.T @ (targets-intercept)
    candidates=[]
    for ridge in (.01,.1,1.,10.):
        weight=z.T @ (vectors @ (projected/(eigen.clip(0)[:,None]+ridge)))
        predicted=(x_tune-center)@weight+intercept
        accuracy=float(np.mean(np.argmax(predicted,axis=1)==y_tune))
        candidates.append((accuracy,ridge,weight))
    accuracy,ridge,weight=max(candidates,key=lambda item:(item[0],item[1]))
    return {"center":center,"weight":weight,"intercept":intercept,"ridge":ridge,"tune_accuracy":accuracy}


def probe_scores(model,mode,views):
    return design(views,mode,model["center"])@model["weight"]+model["intercept"]


def make_pair_list(rows,labels,categories,limit=18):
    grouped={}
    for cat in categories:
        grouped[cat]={label:[r for r in rows if r["source_category"]==cat and r["label"]==label][:limit]
                      for label in labels}
    return [(left,right) for group in grouped.values() for a,b in combinations(labels,2)
            for left,right in zip(group[a],group[b])
            if left["image"]["group_id"] != right["image"]["group_id"]]


def pair_metrics(pairs, lookup, anchors, model, mode, blend, logit_scale, labels):
    label_indices={v:i for i,v in enumerate(labels)}
    totals=Counter()
    for pair in pairs:
        inputs=np.stack([lookup["study:"+str(row["id"])] for row in pair])
        residual=probe_scores(model,mode,inputs)
        category=pair[0]["source_category"]
        flags={"baseline":[],"augmented":[]}
        for lang in ("en","zh"):
            feedback={k:[] for k in flags}
            for index,row in enumerate(pair):
                label=row["label"]
                base=np.exp(logit_scale) * inputs[:,0] @ anchors[f"{category}/{label}/{lang}"]
                enhanced=base+blend*residual[:,label_indices[label]]
                for key,values in (("baseline",base),("augmented",enhanced)):
                    feedback[key].append(int(np.argmax(values))==index)
            for key,answers in feedback.items():
                totals[key+"_two_correct"]+=sum(answers)==2
                flags[key].extend(answers)
        for key,answers in flags.items():
            totals[key+"_four_correct"]+=sum(answers)==4
    return {"pairs":len(pairs),**dict(totals)}


def replay_dev(dev,baseline_dir,lookup,model,mode,blend,output,task,labels,term):
    pack=CandidatePack(dev["candidates"])
    archived_scores={r["query_id"]:r for r in _jsonl(baseline_dir/"final-scores.jsonl")}
    evaluated_queries=_jsonl(dev["queries"])
    archived={r["query_id"]:r for r in _jsonl(baseline_dir/"final-predictions.jsonl")}
    baseline=read_json(baseline_dir/"final-evaluation.json")
    require(all(baseline["provenance"][k+"_sha256"]==dev["sha256"][k]
                for k in ("queries","candidates","annotations")), "replay dataset changed")
    require(set(archived)==set(archived_scores)=={q["query_id"] for q in evaluated_queries}, "query denominator changed")
    output.mkdir()
    ref=stage_inputs(pack,output)
    rows=[]
    triggered=set()
    label_indices={v:i for i,v in enumerate(labels)}
    for q in evaluated_queries:
        qid=q["query_id"]
        old=archived[qid]
        record={**old,"candidate_manifest":ref,"method_id":f"transformer-{task}-pilot","run_id":output.parent.name}
        label=term(q["query"])
        if label is not None and old["selected_candidate"] is not None:
            item=archived_scores[qid]
            candidates=pack.rows[q["image_id"]]["candidates"]
            require(item["candidate_ids"]==[c["candidate_id"] for c in candidates], "candidate order changed")
            base=np.asarray(item["scores"])
            best_index=int(np.argmax(base))
            require(candidates[best_index]["candidate_id"]==old["selected_candidate"]["candidate_id"],
                    "archived ranker scores do not reproduce its choices")
            category=candidates[best_index]["category_id"]
            group=[i for i,c in enumerate(candidates) if c["category_id"]==category]
            if len(group)>1:
                triggered.add(qid)
                views=np.stack([lookup["dev:"+candidates[i]["candidate_id"]] for i in group])
                local=base[group]+blend*probe_scores(model,mode,views)[:,label_indices[label]]
                j=int(np.argmax(local))
                record["selected_candidate"]={"candidate_id":candidates[group[j]]["candidate_id"],
                                              "grounding_score":float(local[j])}
        rows.append(record)
    predictions=output/"predictions.jsonl"
    predictions.write_text("".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in rows),encoding="utf-8")
    result=evaluate_files(Path(dev["queries"]),predictions,Path(dev["candidates"]),Path(dev["annotations"]),
                          output/"evaluation.json")
    lookup_queries={q["query_id"]:q for q in evaluated_queries}
    filters={
        "all":lambda row:True,
        "detail_mentions":lambda row:term(lookup_queries[row["query_id"]]["query"]) is not None,
        "detail_mentions_with_same_class_gt":lambda row:(
            row["same_category_instance_count"]>1 and term(lookup_queries[row["query_id"]]["query"]) is not None),
        "gated_predicted_candidates":lambda row:row["query_id"] in triggered,
    }
    before={r["query_id"]:r for r in baseline["rows"]}
    results={}
    for key,accept in filters.items():
        panel=[r for r in result["rows"] if accept(r)]
        pairs=[(before[r["query_id"]],r) for r in panel]
        results[key]={"queries":len(panel),"images":len({r["image_id"] for r in panel}),
                      "before":sum(a["correct"] for a,b in pairs),"after":sum(b["correct"] for a,b in pairs),
                      "changed":sum(a["selected_candidate_id"]!=b["selected_candidate_id"] for a,b in pairs),
                      "improved":sum(not a["correct"] and b["correct"] for a,b in pairs),
                      "regressed":sum(a["correct"] and not b["correct"] for a,b in pairs)}
    return results


def run(plan_path, feature_path, dev_path, archive_path, output):
    study=read_json(plan_path)
    feature_meta=read_json(feature_path.with_suffix(".json"))
    require(sha256(plan_path)==feature_meta["plan_sha256"] and sha256(feature_path)==feature_meta["features_sha256"],
            "feature receipt differs")
    dev=read_json(dev_path)["datasets"]["fp_combo"]
    require(feature_meta["dev_sha256"]==dev["sha256"],"feature and development config differ")
    with np.load(feature_path,allow_pickle=False) as loaded:
        lookup=dict(zip(loaded["keys"],loaded["features"]))
        anchors=dict(zip(loaded["anchor_keys"],loaded["anchors"]))
    task=study.get("task","pattern")
    labels,categories,term=task_spec(task)
    logit_scale=feature_meta["encoder"]["logit_scale"]
    label_indices={v:i for i,v in enumerate(labels)}
    arrays={k:(np.stack([lookup["study:"+str(r["id"])] for r in rows]),
                np.array([label_indices[r["label"]] for r in rows])) for k,rows in study["sets"].items()}
    x,y=arrays["fit"]
    vt,yt=arrays["tune"]
    vh,yh=arrays["holdout"]
    modes=(*VIEWS,"fused")
    models={mode:fit_probe(features(x,mode),y,features(vt,mode),yt,len(labels)) for mode in modes}
    mode=max(modes,key=lambda k:models[k]["tune_accuracy"])
    model=models[mode]
    # Only training-pool tuning groups choose the residual scale.
    tune_pairs=make_pair_list(study["sets"]["tune"],labels,categories)
    tune_comparison={blend:pair_metrics(tune_pairs,lookup,anchors,model,mode,blend,logit_scale,labels) for blend in (0,4,8,16)}
    blend=max(tune_comparison,key=lambda k:(tune_comparison[k]["augmented_two_correct"],-k))

    output.mkdir()
    probe_file=output/"probes.npz"
    np.savez(probe_file,labels=list(labels),**{
        mode+"_"+k:v for mode,probe in models.items() for k,v in probe.items()})
    accuracies={}
    box_model=models["full"]
    box_blend=max((0,4,8,16),key=lambda k:(
        pair_metrics(tune_pairs,lookup,anchors,box_model,"full",k,logit_scale,labels)["augmented_two_correct"],-k))
    for token,model_i in models.items():
        pn=np.argmax(probe_scores(model_i,token,vh),axis=1)
        accuracies[token]={"selected_ridge":model_i["ridge"],"tune_accuracy":model_i["tune_accuracy"],
                           "holdout_correct":int((pn==yh).sum()),
                           "holdout_by_attribute":{str(label):[int((pn[yh==i]==i).sum()),int((yh==i).sum())]
                               for label,i in label_indices.items()}}

    report={"status":"completed","plan_sha256":sha256(plan_path),"features_sha256":sha256(feature_path),
        "probe_sha256":sha256(probe_file),"selected_mode":mode,"blend":blend,"counts":{k:len(v) for k,v in study["sets"].items()},
        "holdout_groups":len({r["image"]["group_id"] for r in study["sets"]["holdout"]}),
        "task":task,"probes":accuracies,"tune_pair_selection":tune_comparison,
        "cross_image_holdout_pair_diagnostic":pair_metrics(make_pair_list(study["sets"]["holdout"],labels,categories),lookup,anchors,model,mode,blend,logit_scale,labels),
        "box_probe_holdout_pair_diagnostic":pair_metrics(make_pair_list(study["sets"]["holdout"],labels,categories),
                        lookup,anchors,box_model,"full",box_blend,logit_scale,labels),
        "box_probe_same_image_diagnostic":pair_metrics(study["pairs"],lookup,anchors,box_model,"full",box_blend,logit_scale,labels),
        "box_probe_blend":box_blend,
        "same_image_holdout_pair_diagnostic":pair_metrics(study["pairs"],lookup,anchors,model,mode,blend,logit_scale,labels),
        "reviewed_dev":replay_dev(dev,archive_path,lookup,model,mode,blend,output/"fp_dev",task,labels,term)}
    write_json(output/"summary.json",report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("plan","features","dev","archive","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    run(args.plan,args.features,args.dev,args.archive,args.output)
