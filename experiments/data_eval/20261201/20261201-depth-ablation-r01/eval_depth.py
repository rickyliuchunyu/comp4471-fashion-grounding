"""Evaluate fixed capacity variants with verified, shared FP/MHP dev S0 inputs."""
from pathlib import Path
import json, pickle, sys
from collections import defaultdict
import numpy as np
import torch
OUT=Path(__file__).resolve().parent
ARCH=OUT.parent/'20261120-ranker-architecture-r01'
C=OUT.parent/'20261120-candidate-context-r01'
CROSSED=OUT.parent/'20261120-mhp-combo-crossed-r01'
sys.path[:0]=[str(ARCH/'source/src'),str(ARCH/'source'),str(C)]
from depth_models import build_model
from wide_models import build_wide
from calibration import terms
from rerank import calibrated_scores
from fashion_grounding.grounding import controlled as ct
from fashion_grounding.data.schema import decode_mask,sha256
from fashion_grounding.evaluation.matching import mask_iou
from scripts.run_mhp_binding_study import pair_metrics

def read(p):return json.loads(p.read_bytes())
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def evaluate(dataset):
    path=ARCH/'fp_combo.pkl' if dataset=='fp_combo' else CROSSED/'mhp_combo.pkl'
    with path.open('rb') as f:data=pickle.load(f)
    ann_path=Path(data['annotations_path']);anns={a['id']:a for a in read(ann_path)['annotations']}
    archived=read(CROSSED/dataset/'predicted/final-evaluation.json')
    assert archived['provenance']['annotations_sha256']==sha256(ann_path)
    for src in ('queries','candidates'):
        assert archived['provenance'][src+'_sha256']==data['hashes'][src]
    asso=archived['association']; images=defaultdict(set)
    for r in data['raw']:images[r['image_id']].add(r['target_instance_id'])
    ious={}
    for iid,gtids in images.items():
        im,cs=data['pack'].load(iid); width,height=im.size;im.close()
        for gid in gtids:
            mask=decode_mask(anns[gid]['segmentation'],height,width)
            ious[iid,gid]={c.candidate_id:float(mask_iou(c.mask,mask)) for c in cs}
    deploy=read(C/'deploy.json')
    assert sha256(deploy['category_map'])==deploy['category_hash'] and deploy['weights']==[5,0,10]
    category=np.load(deploy['category_map'])
    qids=[r['query_id'] for r in data['raw']]
    choices={};summary={}
    original=read(CROSSED/dataset/'choices.json')
    assert qids==original['query_ids']
    for name in ('depth-1','depth-3','wide-3'):
        for seed in (42,43,44):
            ckpt=OUT/name/f'seed-{seed}/selected.pt'
            st=torch.load(ckpt,map_location='cpu')
            model=build_wide(st['dimension']) if name=='wide-3' else build_model(int(name[-1]),st['dimension'])
            model.load_state_dict(st['model']);model.eval()
            logits=ct.predict_scores(model,data)
            comp=terms(data,model,category)
            for calibrated in (False,True):
                key=f'{name}/{seed}/'+('full' if calibrated else 'raw')
                ids=[];rows=[]
                for raw,e,s,c in zip(data['raw'],data['examples'],logits,comp):
                    iid=raw['image_id'];gid=raw['target_instance_id']
                    if s is not None and calibrated:s=calibrated_scores(s,c,deploy['weights']).astype(np.float32)
                    cid=None if s is None else e['candidates'][int(np.argmax(s))].candidate_id
                    ids.append(cid)
                    rows.append(dict(query_id=raw['query_id'],language=raw['language'],covered=gid in asso[str(iid)].values(),correct=asso[str(iid)].get(cid)==gid,success_at_0_5=ious[iid,gid].get(cid,0)>=.5))
                m=dict(strict=sum(r['correct'] for r in rows),mask_success=sum(r['success_at_0_5'] for r in rows),count=len(rows))
                if dataset=='mhp_combo':
                    pairs=pair_metrics(data,rows)
                    m.update(left=pairs['direction']['language_pair_correct'],color=pairs['color']['language_pair_correct'])
                if name=='depth-1' and (calibrated or seed==42):
                    ref=('final' if seed==42 else f'final-{seed}') if calibrated else 'AttributeTransformer'
                    assert ids==[t[0] for t in original['choices'][ref]],(dataset,key,'replay mismatch')
                choices[key]=ids
                summary[key]=m
                print(dataset,key,m,flush=True)
    save(OUT/(dataset+'-scores.json'),summary)
    save(OUT/(dataset+'-choices.json'),dict(qids=qids,choices=choices,feature_sha256=sha256(path),input_hashes=data['hashes']))
if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    for dataset in ('fp_combo','mhp_combo'):evaluate(dataset)
