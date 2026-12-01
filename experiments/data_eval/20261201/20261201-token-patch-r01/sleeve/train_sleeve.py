from pathlib import Path
import hashlib,json,sys
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent; EXP=HERE.parent; ROOT=Path('/root/autodl-tmp/fashion-grounding')
sys.path.insert(0,str(EXP))
from local_api import TokenHead
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
def load(p):return json.loads(p.read_bytes())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def native_t(x):return torch.from_numpy(np.asarray(x,dtype=np.float32))

planfile=ROOT/'runs/grounding/detail-feature-pilot-20261129-r01/sleeve-plan.json'
plan=load(planfile); extra=load(HERE/'new-pairs.json')
train_text=['short sleeves','long sleeves','短袖','长袖']
val_text=['a garment with short sleeves','a garment with long sleeves','袖子短的衣服','袖子长的衣服']
modes={'native_global':'global','uniform':'global','mask_mean':'pooled','local':'local'}
seeds=[42,43,44]; steps=120; grid=[30,60,90,120]
def records():
 rows={s:[(r['id'],r['label'],r['image_id'],r['image']['group_id'],r['image']['sha256']) for r in v] for s,v in plan['sets'].items()}
 rows['extra']=[(r['id'],r['label'],r['image_id'],r['image']['group_id'],r['image']['sha256']) for p in extra['pairs'] for r in p['rows']]
 sets=list(rows)
 for i,s in enumerate(sets):
  for j in range(i):
   for g in [0,2,3,4]:
    assert {r[g] for r in rows[s]}.isdisjoint(r[g] for r in rows[sets[j]])
 return rows
def read_bank(rows):
 needed={f'gt:{r[0]}' for rs in rows.values() for r in rs}
 vis={};tx={}
 for p in sorted(EXP.glob('v-*.npz')):
  if '.tmp' in p.name:continue
  with np.load(p,allow_pickle=False) as z:
   keys=z['keys'].astype(str);selection=np.flatnonzero(np.isin(keys,list(needed)))
   if not len(selection):continue
   arrays=[z[k][selection] for k in ['pooled','all_tokens','tokens','coverage']]
   for j,idx in enumerate(selection):vis[keys[idx]]=[a[j] for a in arrays]
 assert set(vis)==needed,f'missing {len(needed-set(vis))} sleeve embeddings'
 with np.load(EXP/'t-main.npz',allow_pickle=False) as z:
  ix={k:i for i,k in enumerate(z['keys'].astype(str))}
  phrases=train_text+val_text
  keep=[ix[k] for k in phrases]
  pooled,seq,mask=[z[k][keep] for k in ('pooled','tokens','mask')]
  end=np.flatnonzero(mask.any(0))[-1]+1
  for j,p in enumerate(phrases):tx[p]=(pooled[j],seq[j,:end],mask[j,:end])
 return vis,tx
def summarize(logits,lab):
 # n x 4 = n x 2 languages x 2 length alternatives.
 vals=logits.reshape(-1,2,2)
 guesses=vals.argmax(-1); ok=guesses==lab[:,None]
 english=ok[:,0];chinese=ok[:,1]
 return dict(n=len(lab),en=int(english.sum()),zh=int(chinese.sum()),both=int((english&chinese).sum()),
             average_correct=float(ok.float().mean()),ce=float(F.cross_entropy(vals.reshape(-1,2),lab.repeat_interleave(2))))
def setup(mode,rows,vis,tx):
 batches={}
 for f,rs in rows.items():
  values=[vis[f'gt:{r[0]}'] for r in rs]
  if mode=='native_global':
   v=native_t(np.stack([a[0] for a in values])[:,None]);area=torch.ones((len(rs),1))
  else:
   v=native_t(np.stack([a[1 if mode=='uniform' else 2] for a in values]));area=native_t(np.stack([a[3] for a in values]))
  qs=train_text if f=='fit' else val_text
  if mode=='native_global':
   t=native_t(np.stack([tx[q][0] for q in qs])[:,None]);mask=torch.ones((4,1),dtype=torch.bool)
  else:
   t=native_t(np.stack([tx[q][1] for q in qs]));mask=torch.from_numpy(np.stack([tx[q][2] for q in qs]).astype(bool))
  batches[f]=(v,area,t,mask,torch.tensor([int(r[1]==160) for r in rs],dtype=torch.long))
 return batches
def predict(model,b):return model(*b[:4])
def train(mode,seed,batches):
 torch.manual_seed(seed); m=TokenHead(modes[mode]);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
 v,area,t,mask,y=batches['fit']
 ids=[np.flatnonzero(y.numpy()==c) for c in [0,1]]
 gen=np.random.default_rng(seed+217)
 history=[];best=None;dest=HERE/f'{mode}-{seed}.pt'
 for step in range(1,steps+1):
  idx=np.concatenate([gen.choice(ix,20,replace=False) for ix in ids]); gen.shuffle(idx)
  logits=m(v[idx],area[idx],t,mask)
  # Balanced binary membership for each image/phrase. Never use GT at inference.
  gold=(torch.arange(4)%2==y[idx,None]).float()
  loss=F.binary_cross_entropy_with_logits(logits,gold)
  opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if step in grid:
   m.eval()
   with torch.no_grad(): stats=summarize(predict(m,batches['tune']),batches['tune'][-1])
   score=(stats['en']+stats['zh'],-stats['ce'],-step)
   history.append(dict(step=step,**stats))
   if best is None or score>best:
    best=score; chosen=step;torch.save(m.state_dict(),dest)
   m.train()
 m.load_state_dict(torch.load(dest,map_location='cpu',weights_only=True));m.eval()
 return m,dict(chosen=chosen,history=history,weight_sha256=sha(dest))
def infer_pair(scores,targets):
 a=scores.reshape(-1,2,2,2)
 # each image provides two garment instances, each queried per language/length
 tx=targets.reshape(-1,2)
 index=torch.stack([(tx==k).long().argmax(1) for k in [0,1]],1)
 success=a.argmax(1)==index[:,None,:]
 return {'image_count':len(a),'single':int(success.sum()),'both_lengths_same_language':int(success.all(-1).sum()),'four_all':int(success.all(-1).all(-1).sum()),'row_choices':a.argmax(1).tolist()}
def main():
 rows=records()
 vis,tx=read_bank(rows)
 metrics={};pred={};chosen={}
 for mode in modes:
  batches=setup(mode,rows,vis,tx)
  for seed in seeds:
   model,sel=train(mode,seed,batches);key=f'{mode}/{seed}'
   chosen[key]=sel; metrics[key]={}
   with torch.inference_mode():
    for stage in ['holdout','extra']:
     score=predict(model,batches[stage]);y=batches[stage][-1]
     metrics[key][stage]=summarize(score,y)
     pred[f'{key}/{stage}']=score.numpy()
     if stage=='extra':metrics[key]['pair']=infer_pair(score,y)
   print(key,chosen[key]['chosen'],metrics[key]['holdout'],metrics[key]['pair']['single'],metrics[key]['pair']['both_lengths_same_language'],flush=True)
 dump(HERE/'selection.json',chosen)
 callbacks=dict(plan_sha256=sha(planfile),pair_sha256=sha(HERE/'new-pairs.json'),train=rows['fit'],tune=rows['tune'],holdout=rows['holdout'],extra=rows['extra'],train_text=train_text,evaluation_text=val_text,parameters=sum(p.numel() for p in model.parameters()),updates=steps,seeds=seeds,metrics=metrics)
 dump(HERE/'scores.json',callbacks);np.savez_compressed(HERE/'predictions.npz',**pred)
if __name__=='__main__':main()
