import torch

from models.Block import TransformerBlock


block = TransformerBlock(
    embed_dim=128,
    num_heads=4
)


# 模拟Patch Embedding输出
x = torch.randn(
    2,
    64,
    128
)


y = block(x)


print("输入:", x.shape)
print("输出:", y.shape)