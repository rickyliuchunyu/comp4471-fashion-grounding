from pathlib import Path
from collections import defaultdict
import hashlib,itertools,json,sys
import numpy as np
from PIL import Image
R=Path(__file__).resolve().parent
B=Path('/root/autodl-tmp/fashion-grounding')
G=B/'workspaces/grounding'
sys.path[:0]=[str(G),str(G/'src')]
from scripts.prepare_sleeve_feature_study import align_image
from fashion_grounding.data.schema import safe_path,decode_mask
def load(p):return json.loads(p.read_bytes())
P=B/'runs/grounding/detail-feature-pilot-20261129-r01'
sleeve=load(P/'sleeve-plan.json')
pool=Path(sleeve['package'])
images={x['image_id']:x for x in load(pool/'image_manifest.json')['images']}
blocked=set();blocked_sha=set()
def add(x):blocked.add(x['group_id']);blocked_sha.add(x['sha256'])
for p in [sleeve,load(P/'plan.json')]:
 for rows in [*p['sets'].values(),*p['pairs']]:
  for v in rows:add(v['image'])
for im in load(B/'shared/processed/fp_mhp2_binding_train_v2/image_manifest.json')['images']:add(im)
old=load(R.parent.parent/'20261201-pattern-set-r01/plan.json')
for r in old['fit']:add(images[r['iid']])
for panels in old['panels'].values():
 for p in panels:add(p['im'])
raw=next(Path(k) for k in sleeve['inputs'] if 'instances_attributes' in k)
parts=defaultdict(list)
src={int(x['source_image_id']):i for i,x in images.items() if x['split']=='train' and x['group_id'] not in blocked and x['sha256'] not in blocked_sha}
data=load(raw)
for a in data['annotations']:
 if a['image_id'] in src and not a['iscrowd'] and a['category_id']==31 and set(a['attribute_ids'])&{157,160}:
  parts[src[a['image_id']]].append(a)
del data
eligible={i for i,items in parts.items() if {157,160}<={k for a in items for k in a['attribute_ids']}}
parents=defaultdict(list)
for a in load(pool/'annotations_coco.json')['annotations']:
 if a['image_id'] in eligible and not a['iscrowd']:parents[a['image_id']].append(a)
pairs=[]
for i in sorted(eligible):
 group=parents[i]
 if sum(a['source_category_id'] in (0,1) and a['area']>=3500 for a in group)<2:continue
 image=images[i]
 items=[a for a in align_image(image,group,parts[i]) if a['area']>=3500 and min(a['bbox'][2:])>=40]
 options=[(a,b) for a,b in itertools.combinations(items,2) if a['label']!=b['label']]
 if not options:continue
 rgb=np.asarray(Image.open(safe_path(pool,image['file_name'])).convert('RGB'))
 best=None
 for a,b in options:
  masks=[decode_mask(q['segmentation'],image['height'],image['width']).astype(bool) for q in (a,b)]
  if np.count_nonzero(masks[0]&masks[1])>.2*min(m.sum() for m in masks):continue
  med=np.stack([np.median(rgb[m],0) for m in masks])
  distance=float(np.linalg.norm(med[0]-med[1])/np.sqrt(3))
  rank=(a['source_category']!=b['source_category'],round(distance,4))
  if best is None or rank<best[0]:best=rank,{'image_id':i,'median_rgb_rms':distance,'same_source':not rank[0],'rows':[a,b]}
 if best:pairs.append(best[1])
pairs.sort(key=lambda p:(not p['same_source'],p['median_rgb_rms'],p['image_id']))
keep=[];groups=set();sha=set()
for p in pairs:
 im=p['rows'][0]['image']
 if im['group_id'] not in groups and im['sha256'] not in sha:
  keep.append(p);groups.add(im['group_id']);sha.add(im['sha256'])
 if len(keep)==24:break
out={'scope':'train pool additional isolated groups; one pair of two known-length project tops per image; sorted same source category first, then smallest distance between RGB mask medians; weak labels; no model output used.', 'eligible_with_both_part_lengths':len(eligible),'qualifying_images':len(pairs),'pairs':keep}
(R/'new-pairs.json').write_text(json.dumps(out,ensure_ascii=False))
print('eligible',len(eligible),'qualified',len(pairs),'kept',len(keep),'same source',sum(p['same_source'] for p in keep),'median distances',[round(p['median_rgb_rms'],1) for p in keep])
