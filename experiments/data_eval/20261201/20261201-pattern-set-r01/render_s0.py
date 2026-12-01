"""Real predicted-mask examples; color every returned candidate including unlabelled ones."""
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from prepare import OUT,G,load
sys.path.insert(0,str(G/'src'))
from fashion_grounding.grounding.inputs import CandidatePack
r=load(OUT/'s0-results.json');cfg=load(G/'configs/grounding_transformer_dev_20261120.json')['datasets']['fp_combo']
pack=CandidatePack(cfg['candidates']); thresholds=r['thresholds']
# Successful cases from the measured comparison. Same image/query/thresholds in both columns.
choices=[(1000015744,328,'Striped garments'),(1000017420,325,'Floral garments')]
canvas=Image.new('RGB',(1158,660),'#fafafa'); draw=ImageDraw.Draw(canvas)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
draw.text((14,8),'Fashionpedia dev  |  Actual S0 masks returned for a Chinese query',font=font,fill='#172937')
for i,st in enumerate(['Input photograph','Frozen ranker + threshold','Trained adapter + threshold']):
    draw.text((15+380*i,44),st,font=small,fill='#172937')
for k,(iid,y,caption) in enumerate(choices):
    d=next(d for d in r['rows'] if d['image_id']==iid and d['y']==y and d['language']=='zh')
    im,cs=pack.load(iid);top=87+k*283
    for j,m in enumerate(['input','baseline','optimized']):
        arr=np.asarray(im).copy()
        if j:
            selected=np.flatnonzero(np.asarray(d[m])>=thresholds[m])
            for count,idx in enumerate(selected):
                mask=cs[idx].mask
                color=np.array([(24,210,139),(245,150,44),(113,146,255),(217,73,177),(62,193,230)][count%5])
                arr[mask]=(.6*arr[mask]+.4*color).astype('uint8')
                mm=Image.fromarray(mask.astype('uint8')*255)
                edge=np.asarray(mm.filter(ImageFilter.MaxFilter(5)))!=np.asarray(mm.filter(ImageFilter.MinFilter(5)))
                arr[edge]=color
        tile=Image.fromarray(arr);tile.thumbnail((367,239));left=13+j*380
        canvas.paste(tile,(left+(367-tile.width)//2,top))
        label=caption+' | '+str(iid) if not j else str(len(selected))+' selected'
        draw.text((left+8,top+244),label,font=small,fill='#172937')
    im.close()
canvas.save(OUT/'s0-prediction-examples.jpg',quality=93)

