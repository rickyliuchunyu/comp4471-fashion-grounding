"""Fixed-width depth ablation for the archived ranker; checkpoint key layout is local."""
import sys
from pathlib import Path
import torch
from torch import nn

OUT=Path(__file__).resolve().parent
ARCH=OUT.parent/'20261120-ranker-architecture-r01'
STABLE=OUT.parent/'20261120-ranker-stability-r01'
for directory in (ARCH,STABLE):
    if str(directory) not in sys.path:
        sys.path.insert(0,str(directory))
from models import AttributeTransformer

class EncoderStack(nn.Module):
    def __init__(self, first, depth):
        super().__init__()
        self.layers=nn.ModuleList([first]+[
            nn.TransformerEncoderLayer(64,4,dim_feedforward=128,dropout=0.1,
                activation='gelu',batch_first=True,norm_first=True)
            for _ in range(depth-1)])

    def forward(self, tokens, src_key_padding_mask):
        for layer in self.layers:
            tokens=layer(tokens,src_key_padding_mask=src_key_padding_mask)
        return tokens

def build_model(depth,dimension):
    if depth not in (1,3):raise ValueError('Expected depth 1 or 3')
    model=AttributeTransformer(dimension)
    if depth>1:model.encoder=EncoderStack(model.encoder,depth)
    return model
