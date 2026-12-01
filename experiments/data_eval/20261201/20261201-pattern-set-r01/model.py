"""Text-conditioned matching residual on frozen SigLIP 2 full-crop vectors."""
import numpy as np

class PatternAdapter:
    def __init__(self, weights):
        self.weights=weights

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as f:
            return cls({k:f[k].copy() for k in f})

    def residual(self, visual, text):
        w=self.weights
        X=np.asarray(visual,dtype=np.float32)
        T=np.asarray(text,dtype=np.float32).reshape(1,-1)
        if X.ndim!=2 or T.shape!=(1,len(w['center'])) or X.shape[1]!=T.shape[1]:
            raise ValueError('incompatible candidate or text dimensions')
        intent=np.clip(T @ w['language'],0,1)
        evidence=(X-w['center']) @ w['vision']+w['bias']
        return (evidence @ intent.T).reshape(-1)

    def score(self, visual, text, baseline):
        raw=np.asarray(baseline,dtype=np.float32).reshape(-1)
        res=self.residual(visual,text)
        if raw.shape!=res.shape: raise ValueError('candidate order/length mismatch')
        return raw+float(self.weights['scale'])*res

    def select(self, visual, text, baseline):
        scores=self.score(visual,text,baseline)
        return np.flatnonzero(scores>=float(self.weights['threshold']))

def fit(visual, labels, text, text_labels, classes):
    # Attribute IDs supervise both modalities during training only.
    rng=np.random.default_rng(42)
    text=np.asarray(text,dtype=np.float64)
    classes=np.asarray(classes)
    language_targets=np.asarray(text_labels)[:,None]==classes
    language=(text.T@np.linalg.solve(text@text.T+.025*np.eye(len(text)),language_targets)).astype(np.float32)
    active=language_targets.any(axis=1)
    intents=np.clip(text[active]@language,0,1).astype(np.float32)
    truth=language_targets[active].astype(np.float32)
    X=np.asarray(visual,dtype=np.float32)
    ys=np.asarray(labels)
    center=X.mean(axis=0)
    X=X-center
    positives=ys[:,None]==classes
    # Balance the six fitting classes, then balance positive and negative candidate-query pairs.
    groups=[np.flatnonzero(ys==c) for c in classes]
    assert all(len(g)>0 for g in groups)
    reg=.08
    W=np.linalg.solve(X.T@X+reg*np.eye(X.shape[1]),X.T@(2*positives.astype(np.float32)-1)).astype(np.float32)
    bias=np.full(len(classes),-.5,dtype=np.float32)
    m=np.zeros((X.shape[1]+1,len(classes)),np.float32);v=np.zeros_like(m);losses=[]
    for step in range(1,161):
        idx=np.concatenate([rng.choice(g,size=16,replace=True) for g in groups])
        feat=X[idx]
        scores=(feat@W+bias)@intents.T
        targets=positives[idx].astype(np.float32)@truth.T
        weight=np.where(targets>0,.5/targets.sum(),.5/(targets.size-targets.sum())).astype(np.float32)
        loss=(weight*(np.logaddexp(0,scores)-targets*scores)).sum()
        error=((1/(1+np.exp(-np.clip(scores,-40,40)))-targets)*weight)@intents
        grad=np.vstack((feat.T@error+.00015*W,error.sum(axis=0)))
        m=.9*m+.1*grad; v=.999*v+.001*grad*grad
        update=.03*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        W-=update[:-1];bias-=update[-1]
        if step in [1,40,80,120,160]: losses.append([step,float(loss)])
    return PatternAdapter(dict(center=center,vision=W,bias=bias,language=language,scale=np.array(1.),threshold=np.array(0.))),losses

