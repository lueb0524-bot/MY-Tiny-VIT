import torch
import torch.nn as nn
from dataset import train_loader
from models.VitTransformer import VitTransformer

device = "mps" if torch.backends.mps.is_available() else "cpu"

model=VitTransformer()
model=model.to(device)
criterion=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=3e-4, weight_decay=0.05)
epochs=10
for epoch in range(epochs):
    model.train()
    total_loss=0.0
    for images,labels in train_loader:
        images=images.to(device)
        labels=labels.to(device)
        optimizer.zero_grad()
        outputs=model(images)
        loss=criterion(outputs,labels)
        loss.backward()
        optimizer.step()
        total_loss+=loss.item()
    print(
        f"Epoch {epoch+1}, Loss:{total_loss/len(train_loader)}"
    )
torch.save(
    model.state_dict(),
    "vit_cifar10.pth"
)