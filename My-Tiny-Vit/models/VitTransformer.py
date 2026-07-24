import torch
import torch.nn as nn

from models.patch_embed import Patchembedding
from models.block import TransformerBlock

class VitTransformer(nn.Module):
    def __init__(self,
                 img_size=32,
                 patch_size=4,
                 in_chans=3,
                 embed_dim=128,
                 depth=6,
                 num_heads=4,
                 drop_path=0.0,
                 num_classes=10
                 ):
        super().__init__()
        self.patch_embed=Patchembedding(img_size,patch_size,in_chans,embed_dim)
        num_patches = (
            img_size // patch_size
        ) ** 2

        self.cls_token=nn.Parameter(torch.zeros(1,1,embed_dim))
        self.pos_embed=nn.Parameter(torch.zeros(1,num_patches+1,embed_dim))
        self.blocks=nn.ModuleList([
            TransformerBlock(embed_dim,num_heads,drop_path) for _ in range(depth)
        ])
        self.norm=nn.LayerNorm(embed_dim)
        self.head=nn.Linear(embed_dim,num_classes)
    def forward(self,x):
        
        x=self.patch_embed(x)
        cls_tokens=self.cls_token.expand(x.shape[0],-1,-1)
        x=torch.cat((cls_tokens,x),dim=1)
        x=x+self.pos_embed
        for block in self.blocks:
            x=block(x)
        x=self.norm(x)
        cls_token_final=x[:,0]
        x=self.head(cls_token_final)
        return x