"""Frozen SigLIP2 spatial and lexical features. Writes atomic, resumable per-cohort caches."""
from pathlib import Path
import collections, json, sys, os, time, hashlib
import numpy as np
import torch
from PIL import Image
ROOT=Path('/root/autodl-tmp/fashion-grounding')
OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'20261201-pattern-set-r01'
PILOT=ROOT/'runs/grounding/detail-feature-pilot-20261129-r01'
G=ROOT/'workspaces/grounding'
sys.path.insert(0,str(G/'src'))
from fashion_grounding.data.schema import decode_mask,mask_box,sha256
from fashion_grounding.grounding.inputs import CandidatePack
from fashion_grounding.encoders.siglip import SiglipEncoder

def read(p):return json.loads(Path(p).read_bytes())
def save(p,**arr):
    tmp=p.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez(f,**arr)
    os.replace(tmp,p)

def main():
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    release=read(G/'configs/grounding_transformer_20261120.json')
    enc=SiglipEncoder(release['snapshot'],release['revision'],'cpu',batch_size=12)
    sig=read(release['encoder']['path'])
    assert enc.signature==sig
    plan=read(OLD/'plan.json'); old=read(PILOT/'plan.json'); sleeve=read(PILOT/'sleeve-plan.json')
    pool=Path(old['package'])
    assert Path(sleeve['package'])==pool
    hard=read(OUT/'hard-plan.json') if (OUT/'hard-plan.json').exists() else {'panels':[]}
    reg={s:read(OLD/f'regression/{s}_combo.json')['rows'] for s in ('fp','mhp')}
    strings={q for q,y in plan['train_prompts']}
    for v in [*plan['panels'].values(), hard['panels']]:
        for p in v:strings.update(q['query'] for q in p['queries'])
    for rows in reg.values():strings.update(r['query'] for r in rows)
    strings.update(['short sleeves','long sleeves','短袖','长袖','a garment with short sleeves','a garment with long sleeves','袖子短的衣服','袖子长的衣服'])
    keys=sorted(strings); tokens=[]; att=[]; valid=[]; pooled=[]
    path=OUT/'t-main.npz'
    if not path.exists():
        for start in range(0,len(keys),12):
            ss=keys[start:start+12]; inp=enc._text_inputs(ss).to('cpu')
            t=enc.model.text_model(**inp,return_dict=True)
            h=t.last_hidden_state.cpu().numpy()
            raw=enc.processor.tokenizer(ss,padding=False,truncation=False)['input_ids']
            full=np.zeros(h.shape[:2],bool); content=full.copy()
            special=set(enc.processor.tokenizer.all_special_ids)
            for i,seq in enumerate(raw):
                full[i,:len(seq)]=True
                content[i,:len(seq)]=[idx not in special for idx in seq]
            assert content.any(axis=1).all() and np.isfinite(h).all()
            if start==0:assert np.allclose(enc._normalized(t.pooler_output),enc.encode_texts(ss),atol=1e-6)
            tokens.append(h.astype('float16'));att.append(full);valid.append(content);pooled.append(enc._normalized(t.pooler_output))
        save(path,keys=keys,tokens=np.vstack(tokens),mask=np.vstack(valid),attention_mask=np.vstack(att),pooled=np.vstack(pooled))
    print('text ready',len(keys),flush=True)
    ref=read(G/'configs/grounding_transformer_dev_20261120.json')['datasets']
    seen=set()
    def as_panels(rows):
        groups=collections.defaultdict(list)
        for c in rows:groups[c['image_id']].append(c)
        return [dict(im=cs[0]['image'],cs=[dict(id=c['id'],seg=c['segmentation']) for c in cs]) for cs in groups.values()]
    fit_ids={r['id'] for r in plan['fit']}
    all_fit=[dict(im=p['im'],cs=[c for c in p['cs'] if c['id'] in fit_ids]) for p in plan['extra']]
    all_fit+=as_panels([c for c in old['sets']['fit'] if c['id'] in fit_ids])
    assert {c['id'] for p in all_fit for c in p['cs']}==fit_ids
    def raw_panels(panels):
        for p in panels:
            info=p['im']; cs=[c for c in p['cs'] if 'gt:'+str(c['id']) not in seen]
            if not cs:continue
            path=pool/info['file_name'];assert sha256(path)==info['sha256']
            with Image.open(path) as orig:image=orig.convert('RGB')
            for c in cs:
                mask=decode_mask(c['seg'],image.height,image.width);box=mask_box(mask)
                yield 'gt:'+str(c['id']),image.crop(box),mask[box[1]:box[3],box[0]:box[2]]
            image.close()
    def from_pack(ns):
        pack=CandidatePack(ref[ns+'_combo']['candidates'])
        needed={r['image_id'] for r in reg[ns]}
        if ns=='fp':needed.update(p['image_id'] for p in read(OLD/'s0-panel.json')['panels'])
        for iid in sorted(needed):
            image,cs=pack.load(iid)
            for c in cs:
                box=c.bbox_xyxy
                yield ns+':'+c.candidate_id,image.crop(box),c.mask[box[1]:box[3],box[0]:box[2]]
            image.close()
    sleeves=sum(sleeve['sets'].values(),[])
    stages=[('fit',raw_panels(all_fit)),('tune',raw_panels(plan['panels']['tune'])),('challenge',raw_panels(plan['panels']['challenge'])),('hard',raw_panels(hard['panels'])),('sleeve',raw_panels(as_panels(sleeves))),('mhp',from_pack('mhp')),('fp',from_pack('fp'))]
    new_sleeves=OUT/'sleeve'/'new-pairs.json'
    if new_sleeves.exists():
        extra_sleeves=[c for p in read(new_sleeves)['pairs'] for c in p['rows']]
        stages.append(('sleeve-extra',raw_panels(as_panels(extra_sleeves))))
    meta=OUT/'token-extraction.json'
    summary=read(meta)['summary'] if meta.exists() else {}
    for stage,records in stages:
        path=OUT/f'v-{stage}.npz'
        if path.exists():
            with np.load(path) as z:seen.update(z['keys'].tolist())
            continue
        keys=[];masked=[];allv=[];cov=[];pooled=[];ims=[];masks=[];start_time=time.time()
        def flush():
            if not ims:return
            inp=enc.processor.image_processor(images=ims,input_data_format='channels_last',return_tensors='pt')
            v=enc.model.vision_model(pixel_values=inp.pixel_values,return_dict=True)
            h=v.last_hidden_state.cpu().numpy()
            if not keys or len(keys)==len(ims):
                assert np.isfinite(h).all() and np.allclose(enc._normalized(v.pooler_output),enc.encode_images(ims),atol=1e-5)
            n,spatial,dim=h.shape;s=int(round(spatial**.5))
            assert s*s==spatial and dim==768 and inp.pixel_values.shape[-1]%s==0
            h=h.reshape(n,s,s,dim);weights=np.stack(masks)
            assert weights.shape[1:]==(s,s)
            feats=[];wfeats=[];cvs=[]
            for i in range(4):
                for j in range(4):
                    a,b,c,d=i*s//4,(i+1)*s//4,j*s//4,(j+1)*s//4
                    w=weights[:,a:b,c:d];part=h[:,a:b,c:d,:]
                    center=part.mean(axis=(1,2))
                    fg=(part*w[:,:,:,None]).sum(axis=(1,2))/np.maximum(w.sum(axis=(1,2))[:,None],1e-7)
                    wfeats.append(np.where(w.sum(axis=(1,2))[:,None]>0,fg,center));feats.append(center);cvs.append(w.mean(axis=(1,2)))
            masked.append(np.stack(wfeats,1).astype('float16'));allv.append(np.stack(feats,1).astype('float16'));cov.append(np.stack(cvs,1));pooled.append(enc._normalized(v.pooler_output))
            for im in ims:im.close()
            ims.clear();masks.clear()
        for k,im,mask in records:
            if k in seen:
                im.close();continue
            seen.add(k);keys.append(k);ims.append(im)
            binary=Image.fromarray(mask.astype('uint8')*255)
            # Official resize is a full 224x224 warp, patch size 16. Pixel-area mask occupancy.
            m=np.asarray(binary.resize((224,224),Image.Resampling.BOX),dtype='float32')/255.
            w=m.reshape(14,16,14,16).mean(axis=(1,3))
            if not w.any(): raise ValueError(f'empty resampled mask: {k}')
            masks.append(w)
            if len(ims)>=12:flush()
            if len(keys)%240==0:print(stage,len(keys),round(time.time()-start_time,1),flush=True)
        flush()
        if keys:save(path,keys=keys,tokens=np.vstack(masked),all_tokens=np.vstack(allv),coverage=np.vstack(cov),pooled=np.vstack(pooled))
        summary[stage]=[len(keys),time.time()-start_time]
        print('ready',stage,len(keys),'seconds',round(time.time()-start_time,1),flush=True)
    (OUT/'token-extraction.json').write_text(json.dumps(dict(signature=enc.signature,vision='pre-pooling final-layer 14x14 SigLIP2 contextualized spatial tokens grouped into non-overlapping 4x4 bins',text='final contextualized subword hidden states. mask excludes special tokens; attention_mask records actual token occupancy.',summary=summary,cache_hashes={p.name:sha256(p) for p in [OUT/'t-main.npz',*sorted(OUT.glob('v-*.npz'))]}),indent=2))
if __name__=='__main__':main()
