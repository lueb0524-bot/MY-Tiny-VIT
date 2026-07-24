import torch
import torch.nn as nn
from models.attention import MultipleAttention
from models.mlp import Mlp
from models.drop_path import DropPath
from models.layerscale import LayerScale

class TransformerBlock(nn.Module):
    def __init__(self,
                 embed_dim=128,
                 num_heads=4,
                 drop_path=0.0
                 ):
        super().__init__()
        self.ls1=LayerScale(embed_dim)
        self.norm1=nn.LayerNorm(embed_dim)#标准化数据
        self.attn=MultipleAttention(embed_dim,num_heads)
        self.drop_path1=DropPath(drop_path)#随机丢弃一个路径，增强鲁棒性
        self.ls2=LayerScale(embed_dim) #同上面
        self.norm2=nn.LayerNorm(embed_dim)
        self.mlp=Mlp(embed_dim)#创建一个Mlp层
        self.drop_path2=DropPath(drop_path)
    def forward(self,x):
        x=x+self.drop_path1(self.ls1(self.attn(self.norm1(x)))) #先标准化在丢入attn稳定模型
        x=x+self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x
# LayerScale:
# 给Attention输出增加一个可学习缩放参数 gamma
# 防止深层Transformer中残差分支更新幅度过大
# 提高深层网络训练稳定性
# 对每个token的embedding维度进行归一化

# 输入:
# x [B,N,C]
# 对最后一个维度C进行Norm
# 保证训练稳定
# Multi-head Self Attention
# 输入:
# x [B,N,C]
#
# 通过Linear生成Q,K,V
# 计算token之间的相关性
# 输出保持[B,N,C]

# Stochastic Depth（随机深度）
# 训练时随机关闭残差分支
# 防止深层Transformer过拟合

# Feed Forward Network
# 对每个token独立进行特征变换
# 通常:
# C -> 4C -> C
#
# Attention负责token之间的信息交流
# MLP负责token内部特征增强

# Pre-Norm Transformer结构:
# 1. LayerNorm
# 2. Attention提取token关系
# 3. LayerScale缩放残差分支
# 4. DropPath随机深度
# 5. 与原输入进行残差连接