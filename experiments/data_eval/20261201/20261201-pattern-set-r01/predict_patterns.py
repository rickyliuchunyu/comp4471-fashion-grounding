"""Query an existing S0 predicted-candidate manifest. Writes selected original-size masks."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from prepare import OUT,G,load
sys.path.insert(0,str(G/'src'))
from baseline import FrozenBaseline
from model import PatternAdapter
from fashion_grounding.grounding.inputs import CandidatePack
from fashion_grounding.grounding.binding import binding_geometry
from fashion_grounding.encoders.siglip import SiglipEncoder

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates',type=Path,required=True)
    ap.add_argument('--image-id',type=int,required=True);ap.add_argument('--query',required=True)
    ap.add_argument('--mode',choices=['single','pattern-set'],required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if not a.query.strip() or a.output.exists():ap.error('Supply a nonempty query and a fresh output directory.')
    pack=CandidatePack(a.candidates)
    if pack.package['candidate_source']!='predicted' or pack.images[a.image_id]['split']=='test':
        ap.error('This development entry expects predicted candidates outside the test split.')
    status=pack.rows[a.image_id]['status']
    if status=='inference_error':raise RuntimeError('Upstream segmentation inference failed')
    im,cs=pack.load(a.image_id)
    selected=[];ids=[]
    with im:
        if cs:
            release=load(G/'configs/grounding_transformer_20261120.json')
            encoder=SiglipEncoder(release['snapshot'],release['revision'],'cpu',batch_size=12)
            baseline=FrozenBaseline()
            assert all(v==baseline.signature[k] for k,v in encoder.signature.items() if k!='device')
            crops=[im.crop(c.bbox_xyxy) for c in cs]
            V=encoder.encode_images(crops)
            for crop in crops:crop.close()
            T=encoder.encode_texts([a.query])
            scores=baseline.score_candidates(V,T,binding_geometry(im,cs),cs)[0]
            if a.mode=='single': ids=[int(np.argmax(scores))]
            else:
                adapter=PatternAdapter.load(OUT/'adapter.npz')
                scores=adapter.score(V,T,scores);ids=np.flatnonzero(scores>=float(adapter.weights['threshold'])).tolist()
        a.output.mkdir(parents=True,exist_ok=False)
        for i in ids:
            c=cs[i];name=f'mask-{i:03}.png'
            Image.fromarray(c.mask.astype('uint8')*255).save(a.output/name)
            selected.append({'candidate_id':c.candidate_id,'bbox_xyxy':list(c.bbox_xyxy),'score':float(scores[i]),'mask':name})
    report={'image_id':a.image_id,'query':a.query,'mode':a.mode,'candidate_status':status,'candidate_count':len(cs),'selected':selected}
    (a.output/'prediction.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()

