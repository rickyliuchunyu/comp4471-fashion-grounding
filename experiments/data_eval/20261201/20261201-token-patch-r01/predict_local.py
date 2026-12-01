"""Produce independent original-size masks from a predicted candidate manifest and free text."""
import argparse,json,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from local_api import TokenHead
from online_features import encode_query,encode_regions

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'20261201-pattern-set-r01'
sys.path.insert(0,str(OLD))
from prepare import G,load,digest
sys.path.insert(0,str(G/'src'))
from baseline import FrozenBaseline
from model import PatternAdapter
from fashion_grounding.grounding.inputs import CandidatePack
from fashion_grounding.grounding.binding import binding_geometry
from fashion_grounding.encoders.siglip import SiglipEncoder

@torch.inference_mode()
def predict(args):
    pack=CandidatePack(args.candidates)
    if pack.package['candidate_source']!='predicted':
        raise ValueError('This entry expects predicted candidate masks.')
    if args.image_id not in pack.rows or pack.images[args.image_id]['split']=='test':
        raise ValueError('Supply a non-test image in this manifest.')
    status=pack.rows[args.image_id]['status']
    if status=='inference_error':
        raise RuntimeError('Upstream segmentation failed.')
    head_dir=OUT/f'seed-{args.seed}'
    settings=load(head_dir/'selection.json')['models'][args.mode]
    checkpoint=head_dir/f'{args.mode}.pt'
    if digest(checkpoint)!=settings['checkpoint_sha256']:raise RuntimeError('Changed checkpoint')
    scores=np.empty(0,dtype='float32')
    image,cs=pack.load(args.image_id)
    with image:
        if cs:
            release=load(G/'configs/grounding_transformer_20261120.json')
            encoder=SiglipEncoder(release['snapshot'],release['revision'],'cpu',batch_size=12)
            baseline=FrozenBaseline()
            assert encoder.signature==baseline.signature
            full,tokens,coverage=encode_regions(encoder,image,cs)
            text,words,word_mask=encode_query(encoder,args.query)
            raw=baseline.score_candidates(full,text,binding_geometry(image,cs),cs)[0]
            old=PatternAdapter.load(OLD/'adapter.npz').score(full,text,raw)
            head=TokenHead(args.mode).eval()
            head.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
            scores=old+settings['scale']*head(tokens,coverage,words,word_mask)[:,0].numpy()
            assert np.isfinite(scores).all()
    selected=np.flatnonzero(scores>=settings['threshold']).tolist()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage=Path(tmp)/'output';stage.mkdir()
        rows=[]
        for i in selected:
            name=f'mask-{i:03}.png'
            Image.fromarray(cs[i].mask.astype(np.uint8)*255).save(stage/name)
            rows.append(dict(candidate_id=cs[i].candidate_id,bbox_xyxy=list(cs[i].bbox_xyxy),score=float(scores[i]),mask=name))
        out=dict(image_id=args.image_id,query=args.query,mode=args.mode,seed=args.seed,threshold=settings['threshold'],scale=settings['scale'],checkpoint_sha256=settings['checkpoint_sha256'],candidate_manifest_sha256=pack.digest,candidate_status=status,candidate_ids=[c.candidate_id for c in cs],scores=scores.tolist(),selected=rows)
        (stage/'prediction.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
        if args.output.exists():raise FileExistsError(args.output)
        stage.rename(args.output)
    print('selected',len(rows),'of',len(cs),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates',type=Path,required=True)
    p.add_argument('--image-id',type=int,required=True)
    p.add_argument('--query',required=True)
    p.add_argument('--mode',choices=('local','pooled'),default='pooled')
    p.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not a.query.strip() or a.output.exists():p.error('Supply a non-empty query and a fresh output path.')
    torch.set_num_threads(6);torch.set_num_interop_threads(1)
    predict(a)
if __name__=='__main__':main()
