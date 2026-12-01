"""Candidate-level word/patch matcher. It does not read the query's annotation or category."""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES=('global','pooled','local')
class TokenHead(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in MODES:raise ValueError(mode)
        self.mode=mode
        self.image=nn.Linear(768,64)
        self.text=nn.Linear(768,64)
        self.word_gate=nn.Linear(64,1)
        nn.init.zeros_(self.word_gate.weight);nn.init.zeros_(self.word_gate.bias)
        self.bias=nn.Parameter(torch.zeros(()))

    def forward(self,visual,coverage,text,mask):
        # Positive or negative labels only enter the fitting loss, never the attention weights.
        v=F.normalize(self.image(F.normalize(visual.float(),dim=-1)*768**.5),dim=-1)
        t=F.normalize(self.text(F.normalize(text.float(),dim=-1)*768**.5),dim=-1)
        gates=self.word_gate(t).squeeze(-1).masked_fill(~mask,-1e4).softmax(-1)
        if self.mode=='global':
            weights=torch.ones_like(coverage)
        else:
            weights=torch.where(coverage.sum(-1,keepdim=True)>0,coverage,torch.ones_like(coverage))
        weights=weights/weights.sum(-1,keepdim=True)
        if self.mode=='local':
            dots=torch.einsum('npd,qtd->nqtp',v,t)
            prior=weights.clamp_min(1e-12).log().masked_fill(weights==0,-1e4)
            attention=(dots*12+prior[:,None,None,:]).softmax(-1)
            matched=(attention*dots).sum(-1)
        else:
            # Same projections, number of parameters and text routing. No word-specific patch selection.
            pooled=(v*weights[:,:,None]).sum(1)
            matched=torch.einsum('nd,qtd->nqt',pooled,t)
        return 12*(matched*gates[None,:,:]).sum(-1)+self.bias

class FeatureBank:
    def __init__(self,path):
        self.path=Path(path);self.visual={};self.texts={};self.loaded=set()
        self.refresh()
    def refresh(self):
        for p in sorted(self.path.glob('v-*.npz')):
            if p in self.loaded or p.name.endswith('.tmp.npz'):continue
            with np.load(p,allow_pickle=False) as z:
                keys=z['keys'].astype(str).tolist(); a,b,c=(z[n] for n in ('all_tokens','tokens','coverage'))
                assert a.shape==b.shape==(len(keys),16,768) and c.shape==(len(keys),16)
                for i,k in enumerate(keys):
                    if k in self.visual:continue
                    self.visual[k]=(a[i],b[i],c[i])
            self.loaded.add(p)
        for p in sorted(self.path.glob('t-*.npz')):
            if p in self.loaded or p.name.endswith('.tmp.npz'):continue
            with np.load(p,allow_pickle=False) as z:
                keys=z['keys'].astype(str).tolist();h=z['tokens'];m=z['mask'].astype(bool)
                for i,k in enumerate(keys):self.texts[k]=(h[i],m[i])
            self.loaded.add(p)
    def visual_batch(self,keys,mode):
        if any(k not in self.visual for k in keys):self.refresh()
        rows=[self.visual[k] for k in keys]
        col=0 if mode=='global' else 1
        return torch.from_numpy(np.stack([r[col] for r in rows])),torch.from_numpy(np.stack([r[2] for r in rows])).float()
    def text_batch(self,queries):
        if any(q not in self.texts for q in queries):self.refresh()
        rows=[self.texts[q] for q in queries]
        m=np.stack([r[1] for r in rows])
        assert m.any(1).all()
        end=np.nonzero(m)[1].max()+1
        return torch.from_numpy(np.stack([r[0][:end] for r in rows])),torch.from_numpy(m[:,:end].copy())
class LocalScorer:
    def __init__(self,run_dir,seed=42):
        self.run=Path(run_dir)
        self.spec=json.loads((self.run/f'seed-{seed}'/'selection.json').read_bytes())
        self.bank=FeatureBank(self.run)
        self.models={}
        for mode in MODES:
            m=TokenHead(mode)
            m.load_state_dict(torch.load(self.run/f'seed-{seed}'/f'{mode}.pt',map_location='cpu',weights_only=True))
            self.models[mode]=m.eval()
    @torch.inference_mode()
    def scores(self,mode,keys,query,old_optimized):
        old=np.asarray(old_optimized,dtype=np.float32)
        if not keys:return old.copy()
        v,c=self.bank.visual_batch(keys,mode);t,mask=self.bank.text_batch([query])
        delta=self.models[mode](v,c,t,mask).numpy()[:,0]
        return old+float(self.spec['models'][mode]['scale'])*delta

