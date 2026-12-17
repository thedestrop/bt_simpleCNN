"""Shared SimpleCNN definition used by training, the Flask app and the XAI module."""
import torch
import torch.nn as nn
from torchvision import transforms

IMG_SIZE = 150
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

# Preprocessing identical to train_model.py / app.py (no normalisation).
TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])


class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 18 * 18, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def display_name(cls):
    return "No Tumor" if cls == "notumor" else cls.capitalize() + " Tumor"


def load_model(path="brain_tumor_model.pth", num_classes=4, device="cpu"):
    model = SimpleCNN(num_classes)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()
