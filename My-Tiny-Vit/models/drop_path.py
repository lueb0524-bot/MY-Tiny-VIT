import torch
import torch.nn as nn
class DropPath(nn.Module):
    def __init__(self,drop_path=0.0):
        super().__init__()
        self.drop_path=drop_path
    def forward(self,x):
        if self.drop_path==0.0 or not self.training:
            return x
        keep_prob=1-self.drop_path
        shape=(x.shape[0],1,1) #只需要1，1就行因为舍去的是个样本
        random_tensor=keep_prob+torch.rand(shape,dtype=x.dtype,device=x.device) #这里生成一个随机数，范围在0到1之间
        random_tensor.floor_() #向下取整数
        output=x.div(keep_prob)*random_tensor
        return output