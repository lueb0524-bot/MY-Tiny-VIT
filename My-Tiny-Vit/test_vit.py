import torch

from models.VitTransformer import VitTransformer


model=VitTransformer()


x=torch.randn(
    2,
    3,
    32,
    32
)


y=model(x)


print(y.shape)