import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform=transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])
train_dataset=datasets.CIFAR10(
    root="./data",
    train=True,
    download=False,
    transform=transform
)
train_loader=DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True#打乱输入
)
test_dataset=datasets.CIFAR10(
    root="./data",
    train=False,
    download=False,
    transform=transform
)
test_loader=DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False#不打乱输入
)