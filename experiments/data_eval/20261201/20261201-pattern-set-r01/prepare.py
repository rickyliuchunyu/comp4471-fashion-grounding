import json, hashlib, random
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations

ROOT=Path('/root/autodl-tmp/fashion-grounding')
OUT=Path(__file__).resolve().parent
POOL=ROOT/'shared/processed/fp_train_full_eligible_v1'
PILOT=ROOT/'runs/grounding/detail-feature-pilot-20261129-r01'
G=ROOT/'workspaces/grounding'
LABELS=[317,322,323,325,328,333]
# Training language describes annotation classes. At inference only numerical embeddings enter the model.
WORDS={317:('plain','纯色','solid-colored','素色'),322:('checkered','格纹','checked','格子'),
       323:('polka-dot','波点','dotted','圆点'),325:('floral','花卉图案','flower-patterned','花朵图案'),
       328:('striped','条纹','striped','条纹'),333:('leopard-print','豹纹','leopard-spotted','豹纹')}
def load(p): return json.loads(Path(p).read_bytes())
def dump(p,d): Path(p).write_text(json.dumps(d,ensure_ascii=False),encoding='utf8')
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def key(x): return hashlib.sha256(('wkq-pattern-set-v1/'+str(x)).encode()).hexdigest()
def prompt_bank():
    train=[]; tune={}; challenge={}
    for y,(en,zh,alt,altzh) in WORDS.items():
        for phrase in [en,zh,f'{en} clothing',f'有{zh}外观的衣物',f'a garment that is {en}',f'{zh}的服装',f'the {en} skirt',f'{zh}的上衣',f'the {en} garment',f'{zh}的裙子']:
            train.append([phrase,y])
        tune[y]={'en':f'find the {en} items','zh':f'请找到{zh}的服饰'}
        challenge[y]={'en':('show all items in a single solid color' if y==317 else f'show everything with a {alt} appearance'),
                       'zh':('哪些衣物是单一素色的？' if y==317 else f'哪些衣物带有{altzh}？')}
    for t in ['the black trousers','黑色的长裤','the jacket on the left','右边的鞋','the top','上衣','the red bag','红色的包','the skirt on the right','左边的裙子','the blue coat','蓝色的外套','clothing','衣服','the black jacket','黑色夹克','the dress','连衣裙']:
        train.append([t,None])
    assert not {t for t,_ in train} & {t for bank in [tune,challenge] for v in bank.values() for t in v.values()}
    return train,tune,challenge
def run():
    prior=load(PILOT/'plan.json')
    for k,p in prior['inputs'].items():assert digest(k)==p
    seen_g=set();seen_h=set()
    def block(im):seen_g.add(im['group_id']);seen_h.add(im['sha256'])
    for dirname in ['fp_mhp2_binding_train_v2','fp_language_dev250_reviewed_v1']:
        for im in load(ROOT/'shared/processed'/dirname/'image_manifest.json')['images']:block(im)
    for plan in [prior,load(PILOT/'sleeve-plan.json')]:
        for rows in [*plan['sets'].values(),*plan['pairs']]:
            for row in rows:block(row['image'])
    images={x['image_id']:x for x in load(POOL/'image_manifest.json')['images']}
    anns=load(POOL/'annotations_coco.json')['annotations']
    by_id={a['id']:a for a in anns}
    # Official pattern ontology: derive family membership incl fine animal labels, not a numeric range.
    raw=ROOT/'runs/data_eval/20261112-grounded-queries/raw/instances_attributes_train2020.json'
    import mmap,re
    with raw.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
        h=re.search(rb'"attributes"\s*:\s*\[',mm)
        attributes,_=json.JSONDecoder().raw_decode(mm[h.end()-1:h.end()+200000].decode())
    family={a['id'] for a in attributes if a['supercategory'] in {'animal','textile pattern'}}
    def label(a):
        vals=set(a['attribute_ids'])&family
        if len(vals)==1 and vals<=set(LABELS):return next(iter(vals))
    rows=defaultdict(list); train=[]; used=set()
    def compact(a,y):return dict(id=a['id'],y=y,cat=a['category_id'],src=a['source_category_id'],seg=a['segmentation'])
    for a in anns:
        if a.get('iscrowd') or a['area']<3500 or min(a['bbox'][2:])<40:continue
        y=label(a)
        if y is not None:rows[a['image_id']].append(compact(a,y))
    for row in prior['sets']['fit']:
        if label(by_id[row['id']])==row['label']:
            train.append({'id':row['id'],'y':row['label'],'cached':True,'iid':row['image_id']})
            used.add(images[row['image_id']]['group_id'])
    eligible={}
    for iid,cs in rows.items():
        im=images[iid]
        if im['split']=='train' and im['group_id'] not in seen_g|used and im['sha256'] not in seen_h:
            eligible[iid]=sorted(cs,key=lambda c:c['id'])
    # Reserve evaluation image groups before sampling new fitting cases.
    partitions={};taken_g=set();taken_h=set()
    for stage,quota in [('tune',5),('challenge',10)]:
        selected=[]
        for kind in ['multi_mixed','multi','different']:
            for y in [333,323,325,322,328,317]:
                ids=[]
                for iid,cs in eligible.items():
                    im=images[iid]; labels=[c['y'] for c in cs]; n=labels.count(y)
                    if not 2<=len(cs)<=9 or (kind=='multi_mixed' and not 2<=n<len(cs)) or (kind=='multi' and n<2) or (kind=='different' and not(n==1 and len(set(labels))>1)):continue
                    if (int(key(im['group_id'])[:8],16)%3==0)!=(stage=='tune'):continue
                    if im['group_id'] in taken_g or im['sha256'] in taken_h:continue
                    ids.append(iid)
                accepted=0
                for iid in sorted(ids,key=key):
                    im=images[iid]
                    if im['group_id'] in taken_g or im['sha256'] in taken_h:continue
                    selected.append({'im':im,'cs':eligible[iid],'stratum':[kind,y]})
                    taken_g.add(im['group_id']);taken_h.add(im['sha256']);accepted+=1
                    if accepted==quota:break
        partitions[stage]=selected
    # Supplement the shared cached fit sample with actual new training images incl rare leopard.
    extra=[]; staged=set()
    for y in LABELS:
        cap=120 if y==333 else 20
        ids=[i for i,cs in eligible.items() if any(c['y']==y for c in cs)]
        for iid in sorted(ids,key=lambda i:key((y,i))):
            im=images[iid]
            if im['group_id'] in taken_g|staged or im['sha256'] in taken_h:continue
            c=next(c for c in eligible[iid] if c['y']==y)
            extra.append({'im':im,'cs':[c]});staged.add(im['group_id']);taken_h.add(im['sha256'])
            train.append({'id':c['id'],'y':y,'iid':iid,'cached':False});cap-=1
            if cap==0:break
    tr,tu,te=prompt_bank()
    for stage,bank in [('tune',tu),('challenge',te)]:
        for p in partitions[stage]:
            present={c['y'] for c in p['cs']}; absent=sorted(set(LABELS)-present,key=lambda y:key((p['im']['image_id'],y)))
            p['queries']=[{'query':q,'language':lang,'y':y,'targets':[i for i,c in enumerate(p['cs']) if c['y']==y]} for y in sorted(present)+absent[:1] for lang,q in bank[y].items()]
    checksum={str(p):digest(p) for p in (POOL/'image_manifest.json',POOL/'annotations_coco.json',PILOT/'features.npz',PILOT/'plan.json',raw)}
    dump(OUT/'plan.json',dict(inputs=checksum,fit=train,extra=extra,panels=partitions,train_prompts=tr,labels=LABELS,seed=42))
    print('frozen plan',digest(OUT/'plan.json'),Counter(v['y'] for v in train),{k:(len(v),sum(len(p['cs']) for p in v),sum(len(p['queries']) for p in v)) for k,v in partitions.items()},flush=True)
if __name__=='__main__':run()

