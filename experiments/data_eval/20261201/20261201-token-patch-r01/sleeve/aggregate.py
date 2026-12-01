from train_sleeve import *
from statistics import mean
def geometry_control(rows,vis):
 def data(split):
  X=np.stack([vis[f'gt:{r[0]}'][3].flatten() for r in rows[split]])
  return np.c_[X,np.ones(len(X))],np.array([r[1]==160 for r in rows[split]])
 x,y=data('fit')
 vals=[]
 for alpha in (.1,1.,10.,100.):
  w=np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@(y*2.-1))
  v,lab=data('tune');vals.append((int(((v@w>0)==lab).sum()),alpha,w))
 _,chosen,w=max(vals,key=lambda a:(a[0],a[1]))
 out={'ridge':chosen}
 for split in ('holdout','extra'):
  x,y=data(split);s=x@w;out[split]={'correct':int(((s>0)==y).sum()),'n':len(y)}
  if split=='extra':
   pair=s.reshape(-1,2).argmax(1)==y.reshape(-1,2).argmax(1);out['pair']={'correct':int(pair.sum()),'n':len(pair)}
 return out
def ci(v):
 arr=np.array(v,dtype=float)
 # rows heldout images, columns scores: fixed seed average before paired image resampling.
 rng=np.random.default_rng(42)
 draws=arr[rng.integers(len(v),size=(5000,len(v)))].mean(1)
 return [round(float(np.quantile(draws,q)),4) for q in (.025,.975)]
d=load(HERE/'scores.json');rows=records();vis,tx=read_bank(rows)
gt=torch.tensor([int(r[1]==160) for r in rows['holdout']])
gid=[r[3] for r in rows['holdout']];groups={g:[j for j,s in enumerate(gid) if s==g] for g in set(gid)}
ex=torch.tensor([int(r[1]==160) for r in rows['extra']])
sumry={'geometry_only':geometry_control(rows,vis),'combined':{},'paired':{}}
corrects={};extras={}; predictions=np.load(HERE/'predictions.npz')
for mode in modes:
 hold=[];pairoks=[];all4=[];single=[]
 for seed in seeds:
  p=predictions[f'{mode}/{seed}/holdout'].reshape(-1,2,2)
  correct=(p.argmax(2)==gt.numpy()[:,None]);hold.append(correct.mean(1))
  e=predictions[f'{mode}/{seed}/extra'].reshape(-1,2,2,2)
  gold=ex.reshape(-1,2)
  true=np.stack([(gold.numpy()==i).argmax(1) for i in (0,1)],1)
  mask=e.argmax(1)==true[:,None,:]
  pairoks.append(mask.all(-1).mean(-1));all4.append(mask.all(-1).all(-1).sum().item());single.append(mask.sum().item())
 corrects[mode]=np.mean(hold,axis=0);extras[mode]=np.mean(pairoks,axis=0)
 sumry['combined'][mode]=dict(holdout_class_accuracy=float(corrects[mode].mean()),extra_pairs_both=float(extras[mode].mean()),single_of_40=single,four_all_of_10=all4,near_rgb_two_pairs_both=float(extras[mode][:2].mean()))
for base in ['native_global','mask_mean']:
 diffs=corrects['local']-corrects[base]
 selected=[np.mean(diffs[groups[g]]) for g in sorted(groups)]
 sumry['paired'][base]=dict(class_delta=float(diffs.mean()),class_ci95=ci(selected),pair_delta=float(np.mean(extras['local']-extras[base])),pair_ci95=ci(extras['local']-extras[base]))
dump(HERE/'summary.json',sumry);print(json.dumps(sumry,indent=2))
