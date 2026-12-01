from PIL import Image,ImageDraw,ImageFont
from prepare import OUT,POOL,load,G,WORDS,digest
import sys, numpy as np
sys.path.insert(0,str(G/'src'))
from fashion_grounding.data.schema import decode_mask, mask_box
plan=load(OUT/'plan.json'); rows=load(OUT/'challenge-predictions.json'); t=load(OUT/'selection.json')['thresholds']
panels={p['im']['image_id']:p for p in plan['panels']['challenge']}
def ids(row,k): return set(np.flatnonzero(np.asarray(row[k])>=t[k]).tolist())
def order(row):return (row['y']==317, row['image_id'])
def improved(d):
    g=set(d['targets']); b=ids(d,'baseline'); n=ids(d,'optimized')
    return g==n and b!=g
eng=[d for d in rows if d['language']=='en' and d['targets']]
improved_rows=sorted([d for d in eng if improved(d)],key=order)
multi=next(d for d in improved_rows if len(d['targets'])>=2 and len({panels[d['image_id']]['cs'][i]['cat'] for i in d['targets']})>1)
one=next(d for d in improved_rows if len(d['targets'])==1 and d['image_id']!=multi['image_id'] and d['y']!=multi['y'])
fail=next(d for d in sorted(eng,key=order) if ids(d,'optimized')!=set(d['targets']) and ids(d,'baseline')==set(d['targets']) and d['image_id'] not in {multi['image_id'],one['image_id']})
cases=[multi,one,fail]
w=1400;cell=455;h=1170
out=Image.new('RGB',(w,h),'#f3f5f7');draw=ImageDraw.Draw(out)
fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
try: header=ImageFont.truetype(fontpath,28); title=ImageFont.truetype(fontpath,20); small=ImageFont.truetype(fontpath,17)
except OSError: header=title=small=ImageFont.load_default()
draw.text((18,12),'Pattern retrieval on real Fashionpedia images',fill='#15273a',font=header)
draw.text((18,48),'Official instance masks. Only candidates with a known pattern are evaluated. Each selected mask is colored.',fill='#304354',font=small)
for j,txt in enumerate(['Frozen Transformer','Trained adapter','Official targets']):
    draw.text((20+j*cell,79),txt,font=title,fill='#15273a')
palette=np.array([(29,203,153),(235,143,49),(128,121,255),(231,83,129),(77,172,235),(239,198,75),(181,128,77),(90,162,112),(165,99,195)])
for k,d in enumerate(cases):
    p=panels[d['image_id']];y=118+k*342
    kind=['Improved cross-category set','Improved single target','Regression'][k]
    draw.text((17,y),f"{kind}   |   {d['query']}   |   image {d['image_id']}",font=title,fill='#15273a')
    with Image.open(POOL/p['im']['file_name']) as img: im=img.convert('RGB')
    for j,sel in enumerate([ids(d,'baseline'),ids(d,'optimized'),set(d['targets'])]):
        arr=np.asarray(im).copy()
        for i in sorted(sel):
            mask=decode_mask(p['cs'][i]['seg'],im.height,im.width); arr[mask]=(.57*arr[mask]+.43*palette[i]).astype('uint8')
            from PIL import ImageFilter
            m=Image.fromarray(mask.astype('uint8')*255)
            edge=np.asarray(m.filter(ImageFilter.MaxFilter(7)))!=np.asarray(m.filter(ImageFilter.MinFilter(7)))
            arr[edge]=palette[i]
        tile=Image.fromarray(arr);tile.thumbnail((cell-14,262))
        left=18+j*cell;out.paste(tile,(left+(cell-14-tile.width)//2,y+32))
        draw.text((left+12,y+297),'Selected mask IDs: '+(', '.join(str(d['candidate_ids'][i]) for i in sorted(sel)) or 'none'),font=small,fill='#27394a')
out.save(OUT/'pattern-validation.jpg',quality=93)
from prepare import dump
dump(OUT/'visual-cases.json',cases)
print([(d['image_id'],d['query'],d['targets']) for d in cases])

