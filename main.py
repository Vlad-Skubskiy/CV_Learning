import torch.nn as nn
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Flatten(),   
            nn.Linear(1568, 10)
        )


    def forward(self, x: torch.tensor):
        x = self.features(x)
        return x
    
model = SimpleCNN()

train_data = datasets.MNIST(root="data", train=True, download=True, transform=transforms.ToTensor())
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
images, labels = next(iter(train_loader))

for epoch in range(10):
    total_loss = 0
    for images, labels in train_loader:
        y = model.forward(images)
        loss = loss_fn(y, labels)
        model.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"epoch {epoch}: loss = {total_loss / len(train_loader):.4f}")

import numpy as np
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transforms.ToTensor())
test_loader = DataLoader(test_data, batch_size=254, shuffle=False)

def evaluate(model, test_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for image, label in test_loader:
            logits = model.forward(image)
            pred_class = logits.argmax(dim=1)
            correct += (pred_class == label).sum().item()
            total += label.size(0)
        return correct / total

print(evaluate(model, test_loader))