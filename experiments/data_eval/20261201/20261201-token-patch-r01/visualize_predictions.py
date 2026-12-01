"""Show actual S0 selections for a fixed selection rule, including unjudged hits."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageFont

from evaluate_panels import PRIOR,RUN,read,save
sys.path.append(str(PRIOR))
from prepare import ROOT,G
sys.path.insert(0,str(G/'src'))
from fashion_grounding.grounding.inputs import CandidatePack
from fashion_grounding.data.schema import decode_mask

def highlight(image, masks):
    arr=np.asarray(image).copy()
    for mask,color in masks:
        c=np.array(color); arr[mask]=(.72*arr[mask]+.28*c).astype('uint8')
        edge=Image.fromarray(mask.astype('uint8')*255)
        line=np.asarray(edge.filter(ImageFilter.MaxFilter(5)))!=np.asarray(edge.filter(ImageFilter.MinFilter(5)))
        arr[line]=c
    return Image.fromarray(arr)

def main():
    rows=read(RUN/'choices-s0.json')
    thresholds=read(RUN/'eval-s0.json')['thresholds']
    selected=[];used=set()
    for title,before,after in [('Gained an exact set',False,True),('Lost an exact set',True,False)]:
        options=[]
        for d in rows:
            if d['language']!='en' or not d['gt_ids'] or d['image_id'] in used:continue
            judged={int(i):v for i,v in d['judged'].items()}
            def exact(m):
                ids=np.flatnonzero(np.asarray(d['scores'][m])>=thresholds[m])
                return {judged[i] for i in ids if i in judged}==set(d['gt_ids'])
            if exact('old')!=before or exact('local')!=after:continue
            tie=hashlib.sha256(f"{d['image_id']}/{d['query']}".encode()).hexdigest()
            options.append((d['y']==317,d['distinct']<2,tie,d))
        if options:
            d=sorted(options,key=lambda t:t[:3])[0][-1]
            used.add(d['image_id']);selected.append((title,d))
    if not selected:
        print('No eligible gain/loss example for this display protocol');return
    cfg=read(G/'configs/grounding_transformer_dev_20261120.json')['datasets']['fp_combo']
    pack=CandidatePack(cfg['candidates'])
    gt={a['id']:a for a in read(Path(cfg['annotations']))['annotations']}
    title_font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
    small_font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    canvas=Image.new('RGB',(1344,117+len(selected)*310),'white'); dr=ImageDraw.Draw(canvas)
    dr.text((12,8),'Fashionpedia development images | Predictions on frozen S0 masks',font=title_font,fill='#142b3a')
    dr.text((12,43),'Green: correct target. Red: judged non-target. Amber: selected candidate without a judgeable pattern label.',font=small_font,fill='#142b3a')
    cols=('Image','Official annotated targets','Previous pattern adapter','Mask-patch / word adapter')
    for j,name in enumerate(cols):dr.text((14+334*j,78),name,font=small_font,fill='#142b3a')
    for k,(title,d) in enumerate(selected):
        iid=d['image_id'];im,cs=pack.load(iid); assert [c.candidate_id for c in cs]==d['candidate_ids']
        judged={int(i):v for i,v in d['judged'].items()}; targets=set(d['gt_ids'])
        green=(18,204,134); red=(242,65,73); amber=(241,168,30)
        masks=[(decode_mask(gt[g]['segmentation'],im.height,im.width),green) for g in sorted(targets)]
        cells=[im,highlight(im,masks)]
        for m in ('old','local'):
            chosen=np.flatnonzero(np.asarray(d['scores'][m])>=thresholds[m])
            masks=[(cs[i].mask,amber if i not in judged else green if judged[i] in targets else red) for i in chosen]
            cells.append(highlight(im,masks))
        top=110+310*k
        dr.text((14,top),f"{title} on judged instances | {d['query']} | image {iid}",font=small_font,fill='#142b3a')
        for j,tile in enumerate(cells):
            v=tile.copy();v.thumbnail((320,262));canvas.paste(v,(14+334*j+(320-v.width)//2,top+30))
        im.close()
    canvas.save(RUN/'s0-changed-examples.jpg',quality=94)
    save(RUN/'s0-changed-examples.json',dict(rule='English positive prompts only. One labelled-set improvement and one regression, if available. Prefer non-plain, mixed-pattern image, then stable SHA order. Render every selected mask; unknown hits shown in amber.',records=[dict(title=t,image_id=r['image_id'],query=r['query']) for t,r in selected]))
if __name__=='__main__':main()
