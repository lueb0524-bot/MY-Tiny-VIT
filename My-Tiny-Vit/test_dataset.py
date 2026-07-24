from dataset import train_loader,test_loader


images,labels = next(iter(train_loader))

print("训练:")
print(images.shape)
print(labels.shape)


images,labels = next(iter(test_loader))

print("测试:")
print(images.shape)
print(labels.shape)