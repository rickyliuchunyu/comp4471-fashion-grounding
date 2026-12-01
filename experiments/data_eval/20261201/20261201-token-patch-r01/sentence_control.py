"""Parameter-matched shared-region control. Collapse words before computing spatial attention."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch
from torch.nn import functional as F
import train_local as trainer
from local_api import TokenHead,FeatureBank
from prepare import load,dump,digest
OUT=Path(__file__).resolve().parent; OLD=trainer.OLD
class SentenceHead(TokenHead):
    def __init__(self,mode='sentence'):
        super().__init__('local')
    def forward(self,visual,coverage,text,mask):
        v=F.normalize(self.image(F.normalize(visual.float(),dim=-1)*768**.5),dim=-1)
        t=F.normalize(self.text(F.normalize(text.float(),dim=-1)*768**.5),dim=-1)
        gates=self.word_gate(t).squeeze(-1).masked_fill(~mask,-1e4).softmax(-1)
        sentence=(t*gates[:,:,None]).sum(1)
        d=torch.einsum('npd,qd->nqp',v,sentence)
        weights=torch.where(coverage.sum(-1,keepdim=True)>0,coverage,torch.ones_like(coverage))
        weights=weights/weights.sum(-1,keepdim=True)
        priors=weights.clamp_min(1e-12).log().masked_fill(weights==0,-1e4)
        attn=(d*12+priors[:,None,:]).softmax(-1)
        return 12*(attn*d).sum(-1)+self.bias
def train(seed):
    trainer.OUT=OUT/'sentence-control';trainer.OUT.mkdir(exist_ok=True)
    trainer.MODES=('sentence',);trainer.TokenHead=SentenceHead
    trainer.fit_seed(seed,FeatureBank(OUT),load(OLD/'plan.json'))
def summaries(seed):
    from s0_eval import summarize
    from metrics import _prepare,_summary
    spec=load(OUT/'sentence-control'/f'seed-{seed}'/'selection.json')['models']['sentence']
    model=SentenceHead();model.load_state_dict(torch.load(OUT/'sentence-control'/f'seed-{seed}'/'sentence.pt',map_location='cpu',weights_only=True));model.eval()
    bank=FeatureBank(OUT)
    comparisons={}
    thresholds={'baseline':load(OLD/'selection.json')['thresholds']['optimized'],'optimized':spec['threshold']}
    for kind,source in [('gt',load(OLD/'challenge-predictions.json')),('s0',load(OLD/'s0-results.json')['rows'])]:
        prefix='gt:' if kind=='gt' else 'fp:'
        unique=sorted({prefix+str(k) for r in source for k in r['candidate_ids']})
        prompts=sorted({r['query'] for r in source});look={k:i for i,k in enumerate(unique)};ts={q:i for i,q in enumerate(prompts)}
        v,c=bank.visual_batch(unique,'local');t,mask=bank.text_batch(prompts)
        delta=trainer.score_matrix(model,v,c,t,mask)
        records=[]
        for r in source:
            idx=[look[prefix+str(k)] for k in r['candidate_ids']]
            new=np.asarray(r['optimized'],dtype=np.float32)+spec['scale']*delta[idx,ts[r['query']]]
            records.append({**r,'baseline':r['optimized'],'optimized':new.tolist()})
        comparisons[kind]=summarize(records,thresholds) if kind=='s0' else _summary(_prepare(records),thresholds,1000,42)
    dump(OUT/'sentence-control'/f'seed-{seed}'/'comparison.json',comparisons)
if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    seed=int(sys.argv[2]);train(seed) if sys.argv[1]=='train' else summaries(seed)

