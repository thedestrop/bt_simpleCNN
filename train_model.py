import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from model_def import SimpleCNN

# Define paths and parameters
DATASET_PATH = 'brain-tumor-mri-dataset'
MODEL_PATH = 'brain_tumor_model.pth'
IMG_SIZE = 150
BATCH_SIZE = 32
EPOCHS = 16
SEED = 42  # fixed seed so the 80/20 split and the run are reproducible

torch.manual_seed(SEED)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Data preparation
data_transforms = {
    'training': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ]),
    'validation': transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ]),
}

print("Loading dataset...")
# Create a full dataset and split it
full_dataset = datasets.ImageFolder(DATASET_PATH, transform=data_transforms['training'])
class_names = full_dataset.classes

# Save class indices
class_indices = {class_name: i for i, class_name in enumerate(class_names)}
with open('class_indices.json', 'w') as f:
    json.dump(class_indices, f)

# Split into 80% train and 20% val
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(
    full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(SEED))

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = SimpleCNN(num_classes=len(class_names)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train the model
best_val_acc = 0.0
history = []  # per-epoch loss/accuracy, saved to training_history.json

print("Starting training...")
for epoch in range(EPOCHS):
    print(f'Epoch {epoch}/{EPOCHS - 1}')
    print('-' * 10)

    # Each epoch has a training and validation phase
    for phase in ['train', 'val']:
        if phase == 'train':
            model.train()
            dataloader = train_loader
        else:
            model.eval()
            dataloader = val_loader

        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with torch.set_grad_enabled(phase == 'train'):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                if phase == 'train':
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(dataloader.dataset)
        epoch_acc = running_corrects.double() / len(dataloader.dataset)

        print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
        history.append({'epoch': epoch, 'phase': phase, 'loss': epoch_loss, 'acc': float(epoch_acc)})

        # deep copy the model
        if phase == 'val' and epoch_acc > best_val_acc:
            best_val_acc = epoch_acc
            torch.save(model.state_dict(), MODEL_PATH)
            
            # Save accuracy
            with open('accuracy.txt', 'w') as f:
                f.write(f"{best_val_acc * 100:.2f}%")
            print(f"New best accuracy ({best_val_acc * 100:.2f}%) saved to accuracy.txt")

with open('training_history.json', 'w') as f:
    json.dump(history, f, indent=1)

print("Training finished. Best model saved to", MODEL_PATH)
