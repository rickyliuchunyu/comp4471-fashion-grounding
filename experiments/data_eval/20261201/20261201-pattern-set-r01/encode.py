import json, sys
import numpy as np
from PIL import Image
from prepare import OUT, G, POOL, digest, load
sys.path.insert(0,str(G/'src'))
from fashion_grounding.encoders.siglip import SiglipEncoder
from fashion_grounding.data.schema import decode_mask,mask_box
from fashion_grounding.grounding.binding import binding_geometry
from fashion_grounding.grounding.inputs import Candidate
import torch
torch.set_num_threads(7)
torch.set_num_interop_threads(1)
plan=load(OUT/'plan.json')
release=load(G/'configs/grounding_transformer_20261120.json')
enc=SiglipEncoder(release['snapshot'],release['revision'],'cpu',batch_size=12)
ref=load(release['encoder']['path']); assert all(v==ref[k] for k,v in enc.signature.items() if k!='device')
texts=sorted(set([x[0] for x in plan['train_prompts']]+[q['query'] for v in plan['panels'].values() for p in v for q in p['queries']]))
np.savez(OUT/'text.npz',keys=texts,features=enc.encode_texts(texts))
keys=[];features=[];batch=[];geometries={}; done=0
def flush():
    if batch:
        features.append(enc.encode_images(batch))
        for im in batch:im.close()
        batch.clear()
for p in plan['extra']+plan['panels']['tune']+plan['panels']['challenge']:
    info=p['im']; path=POOL/info['file_name']; assert digest(path)==info['sha256']
    with Image.open(path) as obj: im=obj.convert('RGB')
    cs=[]
    for c in p['cs']:
        mask=decode_mask(c['seg'],im.height,im.width);box=tuple(mask_box(mask))
        cand=Candidate(str(c['id']),c['cat'],None,box,mask,None);cs.append(cand)
        keys.append(c['id']);batch.append(im.crop(box))
        if len(batch)>=24:flush()
    if 'queries' in p:geometries[str(info['image_id'])]=binding_geometry(im,cs)
    im.close()
    done+=1
    if done%40==0:print('images',done,'crops',len(keys),flush=True)
flush();assert len(keys)==len(set(keys))
np.savez(OUT/'visual.npz',keys=keys,features=np.vstack(features))
np.savez(OUT/'geometry.npz',**geometries)
print('complete',len(keys),len(texts),len(geometries),flush=True)

