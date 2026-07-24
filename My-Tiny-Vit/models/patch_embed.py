import torch
import torch.nn as nn
class Patchembedding(nn.Module):
    def __init__(self,image_size=32,patch_size=4,in_channels=3,embed_dim=128):
        super().__init__()
        self.proj = nn.Conv2d(in_channels,embed_dim,kernel_size=patch_size,stride=patch_size)

    def  forward(self,x):
        x=self.proj(x)
        x=x.flatten(2).transpose(1,2)
        return x
