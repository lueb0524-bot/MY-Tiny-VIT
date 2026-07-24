import torch

from dataset import train_loader
from models.VitTransformer import VitTransformer


# 创建模型
model = VitTransformer()


# 获取一批数据
images, labels = next(iter(train_loader))


print("输入图片:")
print(images.shape)


# 前向传播
output = model(images)


print("输出:")
print(output.shape)