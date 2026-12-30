import torch.nn as nn
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

train_data = datasets.MNIST(root="data", train=True, download=True, transform=transforms.ToTensor())
train_data.shape
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)