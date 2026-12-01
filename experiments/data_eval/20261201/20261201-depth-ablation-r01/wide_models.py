import torch
from torch import nn
from depth_models import AttributeTransformer

class WideStack(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(width,8,dim_feedforward=2*width,
            dropout=.1,activation='gelu',batch_first=True,norm_first=True) for _ in range(3)])
    def forward(self,tokens,src_key_padding_mask):
        for layer in self.layers:tokens=layer(tokens,src_key_padding_mask=src_key_padding_mask)
        return tokens

def build_wide(dimension):
    model=AttributeTransformer(dimension)
    width=128
    model.query_projection=nn.Linear(dimension,width)
    model.region_projection=nn.Linear(dimension+24,width)
    model.encoder=WideStack(width)
    model.readout=nn.Linear(width,1)
    nn.init.zeros_(model.readout.weight);nn.init.zeros_(model.readout.bias)
    model.query_norm=nn.LayerNorm(width);model.region_norm=nn.LayerNorm(width)
    model.modulation=nn.Linear(width,width)
    return model
