import torch
import torch.nn as nn

class MultipleAttention(nn.Module):
    def __init__(self,embed_dim=128,num_heads=4):
        super().__init__()
         # Transformer embedding维度
        # 例如:
        # x shape = [B,N,C]
        # C = embed_dim
        self.embed_dim=embed_dim

         # 多头数量
        # 将一个大的attention拆分成多个head
        # 每个head学习不同的特征关系
        self.num_heads=num_heads

        # 每个head的特征维度
        # 要求:
        # embed_dim必须可以被num_heads整除
        #
        # 例如:
        # embed_dim=128
        # num_heads=4
        # head_dim=32
        self.head_dim=embed_dim//num_heads

         # 使用一个Linear同时生成Q,K,V
        #
        # 输入:
        # x:[B,N,C]
        #
        # 输出:
        # qkv:[B,N,3C]
        #
        # 其中:
        # 前C维 -> Query
        # 中间C维 -> Key
        # 后C维 -> Value
        self.qkv=nn.Linear(embed_dim,embed_dim*3)

         # Attention计算完成后进行特征融合
        #
        # 多个head concat以后:
        # [B,N,C]
        #
        # 再通过Linear映射
        self.proj=nn.Linear(embed_dim,embed_dim)

    def forward(self,x):
        B,N,C=x.shape
        qkv=self.qkv(x)

         # 将Q,K,V拆开
        #
        # q,k,v:
        # [B,N,C]
        #
        # dim=-1表示沿embedding维度切分
        q,k,v=qkv.chunk(3,dim=-1)

         # 将embedding维度拆成多个head
        #
        # 原:
        # [B,N,C]
        #
        # 变:
        # [B,N,num_heads,head_dim]
        #
        # 例如:
        # [16,196,768]
        #
        # ->
        # [16,196,12,64]
        q=q.reshape(B,N,self.num_heads,self.head_dim)
        q=q.transpose(1,2)
        k = k.reshape(B,N,self.num_heads,self.head_dim)
        k = k.transpose(1,2)
        v = v.reshape(B,N,self.num_heads,self.head_dim)
        v = v.transpose(1,2)

        # Attention核心公式:
        #
        # Attention(Q,K,V)
        #
        # = softmax(QK^T / sqrt(d))V
        #
        # q:
        # [B,H,N,D]
        #
        # k.transpose:
        # [B,H,D,N]
        #
        # 得到:
        # attention map
        #
        # [B,H,N,N]
        #
        # 表示每个token之间的相关性
        attn=q @ k.transpose(-2,-1)*self.head_dim**-0.5

        # 将相关性转换成概率分布
        #
        # 每一行表示:
        # 一个token关注其他token的权重
        attn=attn.softmax(dim=-1)

        
        out=(attn @ v).transpose(1,2).reshape(B,N,C)
        # 输出投影
        #
        # 融合不同head的信息
        out=self.proj(out)

        return out


    