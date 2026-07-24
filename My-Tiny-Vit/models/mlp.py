import torch
import torch.nn as nn
class Mlp(nn.Module):
    def __init__(
            self,
            embed_dim=128,
            ration=4.0
        ):
        super().__init__()
         # 第一层Linear:
        #
        # 将embedding维度扩大
        #
        # 输入:
        # [B,N,C]
        #
        # 输出:
        # [B,N,C*ration]
        #
        # 例如:
        # C=128
        # ration=4
        #
        # 128 -> 512
        #
        # 扩大特征空间，提高模型表达能力
        self.fc1=nn.Linear(embed_dim,int(embed_dim*ration));

         # GELU激活函数
        #
        # 引入非线性能力
        #
        # 如果没有激活函数:
        # Linear + Linear
        # 仍然等价于一个Linear
        #
        # GELU让网络能够学习复杂特征关系
        self.act=nn.GELU();

        # 第二层Linear:
        #
        # 将扩大后的特征压缩回原embedding维度
        #
        # 输入:
        # [B,N,C*ration]
        #
        # 输出:
        # [B,N,C]
        #
        # 保持Transformer Block输入输出维度一致
        self.fc2=nn.Linear(int(embed_dim*ration),embed_dim);

    def forward(self,x):
        x=self.fc1(x)
        x=self.act(x)
        x=self.fc2(x)
        return x
