import torch
import torch.nn as nn
from dataset import test_loader
from models.VitTransformer import VitTransformer

device = "mps" if torch.backends.mps.is_available() else "cpu"

model=VitTransformer()
model=model.to(device)
criterion=nn.CrossEntropyLoss()
state_dict = torch.load(
    "vit_cifar10.pth",
    map_location="cpu"
)
model.load_state_dict(state_dict)
total_loss=0.0
correct=0
total=0
model.eval()
with torch.no_grad():
    for images,labels in test_loader:
        images=images.to(device)
        labels=labels.to(device)
        outputs=model(images)
        loss=criterion(outputs,labels)
        total_loss+=loss.item()
        predicted=torch.argmax(outputs,dim=1)
        total+=labels.size(0)
        correct+=(predicted==labels).sum().item()
average_loss = total_loss / len(test_loader)
accuracy = 100.0 * correct / total


print(f"Test Loss: {average_loss:.4f}")
print(f"Test Accuracy: {accuracy:.2f}%")
print(f"Correct: {correct}/{total}")