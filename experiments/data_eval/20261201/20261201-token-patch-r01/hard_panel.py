"""Freeze a same-image, same-category, close-color different-pattern diagnostic without model scores."""
from pathlib import Path
from collections import defaultdict,Counter
from itertools import combinations
import json,sys,mmap,re
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'20261201-pattern-set-r01'
sys.path.insert(0,str(OLD))
from prepare import ROOT,POOL,PILOT,G,load,dump,digest,key,LABELS,prompt_bank
sys.path.insert(0,str(G/'src'))
from fashion_grounding.data.schema import decode_mask

def lab(rgb):
    # IEC sRGB to CIE Lab, D65 reference.
    x=rgb.astype(np.float64)/255
    x=np.where(x>.04045,((x+.055)/1.055)**2.4,x/12.92)
    xyz=x@np.array([[.4124564,.2126729,.0193339],[.3575761,.7151522,.1191920],[.1804375,.0721750,.9503041]])
    t=xyz/np.array([.95047,1.,1.08883]);a=np.where(t>(6/29)**3,np.cbrt(t),t/(3*(6/29)**2)+4/29)
    return np.array([116*a[1]-16,500*(a[0]-a[1]),200*(a[1]-a[2])])
def main():
    baseplan=load(OLD/'plan.json')
    imgs={i['image_id']:i for i in load(POOL/'image_manifest.json')['images']}
    block=set();sha=set()
    def exclude(im):block.add(im['group_id']);sha.add(im['sha256'])
    for r in baseplan['fit']:exclude(imgs[r['iid']])
    for p in sum(baseplan['panels'].values(),[]):exclude(p['im'])
    for directory in ('fp_mhp2_binding_train_v2','fp_language_dev250_reviewed_v1'):
        for im in load(ROOT/'shared/processed'/directory/'image_manifest.json')['images']:exclude(im)
    for name in ('plan.json','sleeve-plan.json'):
        pl=load(PILOT/name)
        for section in list(pl['sets'].values())+pl['pairs']:
            for r in section:exclude(r['image'])
    with (ROOT/'runs/data_eval/20261112-grounded-queries/raw/instances_attributes_train2020.json').open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        p=re.search(rb'"attributes"\s*:\s*\[',m);attrs,_=json.JSONDecoder().raw_decode(m[p.end()-1:p.end()+200000].decode())
    family={a['id'] for a in attrs if a['supercategory'] in {'animal','textile pattern'}}
    groups=defaultdict(list)
    for r in load(POOL/'annotations_coco.json')['annotations']:
        im=imgs[r['image_id']]; pats=family.intersection(r['attribute_ids'])
        if im['split']!='train' or im['group_id'] in block or im['sha256'] in sha or len(pats)!=1 or not pats<=set(LABELS):continue
        if r['iscrowd'] or r['area']<3500 or min(r['bbox'][2:])<40:continue
        groups[r['image_id'],r['category_id']].append((r,pats.pop()))
    bank=prompt_bank()[2];panels=[];scanned=0
    for (iid,cat),items in sorted(groups.items(),key=lambda x:key(x[0])):
        if len(set(y for _,y in items))<2:continue
        im=imgs[iid]
        if im['group_id'] in block or im['sha256'] in sha:continue
        path=POOL/im['file_name'];assert digest(path)==im['sha256']
        with Image.open(path) as pic:x=np.asarray(pic.convert('RGB'))
        ms=[decode_mask(r['segmentation'],*x.shape[:2]) for r,_ in items]
        colors=[lab(np.median(x[m],axis=0)) for m in ms]
        scanned+=1
        for i,j in combinations(range(len(items)),2):
            a,ya=items[i];b,yb=items[j]
            dist=float(np.linalg.norm(colors[i]-colors[j]))
            if ya==yb or dist>20 or max(a['area'],b['area'])>4*min(a['area'],b['area']):continue
            if np.count_nonzero(ms[i]&ms[j])>.1*min(ms[i].sum(),ms[j].sum()):continue
            pairs=[items[h] for h in sorted([i,j],key=lambda k:items[k][0]['id'])]
            cs=[dict(id=r['id'],y=y,cat=cat,src=r['source_category_id'],seg=r['segmentation']) for r,y in pairs]
            queries=[dict(y=c['y'],query=q,language=lang,targets=[k]) for k,c in enumerate(cs) for lang,q in bank[c['y']].items()]
            panels.append(dict(im=im,cs=cs,queries=queries,delta_e76=dist));exclude(im);break
        if len(panels)==80:break
    assert not (OUT/'hard-plan.json').exists()
    dump(OUT/'hard-plan.json',dict(source_plan_sha256=digest(OLD/'plan.json'),scope='fresh source-train groups; two annotated same-project-category instances only',selection={'delta_e76_max':20,'max_intersection_over_smaller':.10,'max_area_ratio':4,'min_area':3500,'min_short_side':40,'max_groups':80},panels=panels))
    print('panels',len(panels),'examined',scanned,'attr counts',Counter(c['y'] for p in panels for c in p['cs']))
if __name__=='__main__':main()

