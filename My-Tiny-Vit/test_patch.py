import torch
from models.patch_embed import Patchembedding

model = Patchembedding()
x=torch.randn(2, 3, 32, 32)  # Example input tensor with batch size 1, 3 channels, and 32x32 image size
y=model(x)
print(x.shape)
print(y.shape)  # Output shape after patch embedding