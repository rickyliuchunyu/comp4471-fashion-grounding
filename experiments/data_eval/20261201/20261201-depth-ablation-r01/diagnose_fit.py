import json
import torch
from train_depth import ex,STABLE,out,build_model
from wide_models import build_wide
torch.set_num_threads(2);torch.set_num_interop_threads(1)
data=ex.dataset('train')
ids={r['query_id'] for r in map(json.loads,(ex.SPLIT/'queries_fit.jsonl').read_text().splitlines())}
data=ex.extract(data,ids)
samples=ex.ct.supervised_samples(data)
eligible=[i for i,s in enumerate(samples) if len(s['visual'])>=2]
batches=[ex.ct.make_batch(samples,eligible[i:i+48]) for i in range(0,len(eligible),48)]
outcome={}
with torch.inference_mode():
 for name in ('depth-1','depth-3','wide-3'):
  row={}
  for seed in (42,43,44):
   ck=torch.load(out/name/f'seed-{seed}/selected.pt',map_location='cpu')
   model=build_wide(ck['dimension']) if name=='wide-3' else build_model(int(name[-1]),ck['dimension'])
   model.load_state_dict(ck['model']);model.eval()
   total_loss=0.;correct=0
   for b in batches:
    scores=ex.ct.training_scores(model,b);y=b[4]
    total_loss+=float(torch.nn.functional.cross_entropy(scores,y,reduction='sum'))
    correct+=int((scores.argmax(1)==y).sum())
   row[seed]=dict(queries=len(eligible),strict=correct,mean_CE=total_loss/len(eligible))
  outcome[name]=row
ex.write(out/'fit-diagnostic.json',outcome);print(outcome)
