import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import kagglehub
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models

from sklearn.metrics import classification_report, confusion_matrix

class CatsDogsDataset(Dataset):
    def __init__(self, csv_file, root_dir, x_col, y_col, transform=None):
        self.dataframe = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.x_col = x_col
        self.y_col = y_col

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_name = os.path.join(self.root_dir, self.dataframe.loc[idx, self.x_col])
        image = Image.open(img_name).convert('RGB')
        
        label = int(self.dataframe.loc[idx, self.y_col])
        label = torch.tensor(label, dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, label

def create_data_loaders(base_path, train_csv, val_csv, x_col, y_col, img_size, batch_size):
    
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])

    train_transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomRotation(40),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        normalize
    ])

    val_transform = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        normalize
    ])

    train_dataset = CatsDogsDataset(
        csv_file=train_csv, root_dir=base_path, 
        x_col=x_col, y_col=y_col, transform=train_transform
    )
    val_dataset = CatsDogsDataset(
        csv_file=val_csv, root_dir=base_path, 
        x_col=x_col, y_col=y_col, transform=val_transform
    )
    
    print(f"Found {len(train_dataset)} training images.")
    print(f"Found {len(val_dataset)} validation images.")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )

    return train_loader, val_loader

def build_mobilenet_model():
    """Builds a new model using the MobileNetV2 base."""
    
    
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    
    for param in model.parameters():
        param.requires_grad = False
        
    num_ftrs = model.classifier[1].in_features
    
   
    model.classifier[1] = nn.Linear(num_ftrs, 1)
    
    return model

def train_model(model, criterion, optimizer, train_loader, val_loader, device, epochs):
    
    history = {'loss': [], 'val_loss': [], 'acc': [], 'val_acc': []}
    
    for epoch in range(epochs):
        print(f'Epoch {epoch+1}/{epochs}')
        print('-' * 10)
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
                loader = train_loader
            else:
                model.eval()
                loader = val_loader

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in loader:
                inputs = inputs.to(device)
                labels = labels.to(device).unsqueeze(1)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    preds = (torch.sigmoid(outputs) > 0.5).float()

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(loader.dataset)
            epoch_acc = running_corrects.double() / len(loader.dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            if phase == 'train':
                history['loss'].append(epoch_loss)
                history['acc'].append(epoch_acc.item())
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())
                
    return model, history

def evaluate_model(model, loader, device, class_names=['cat', 'dog']):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())

    all_labels = np.array(all_labels).astype(int)
    all_preds = np.array(all_preds).astype(int)

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    print("\nConfusion Matrix:")
    
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.show()

def plot_history(history):
    acc = history['acc']
    val_acc = history['val_acc']
    loss = history['loss']
    val_loss = history['val_loss']
    
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.show()

if __name__ == "__main__":
    
    print("Downloading Kaggle dataset: marquis03/cats-and-dogs")
    dataset_root = kagglehub.dataset_download("marquis03/cats-and-dogs")
    print(f"Dataset downloaded to: {dataset_root}")

    DATASET_BASE_PATH = dataset_root
    TRAIN_CSV_PATH = os.path.join(DATASET_BASE_PATH, 'train.csv')
    VAL_CSV_PATH = os.path.join(DATASET_BASE_PATH, 'val.csv')

    X_COL = 'image:FILE'
    Y_COL = 'category'

    IMAGE_SIZE = 224 # MobileNetV2 default
    BATCH_SIZE = 32
    EPOCHS = 15
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_loader, val_loader = create_data_loaders(
        DATASET_BASE_PATH, TRAIN_CSV_PATH, VAL_CSV_PATH, 
        X_COL, Y_COL, IMAGE_SIZE, BATCH_SIZE
    )
    
    classifier = build_mobilenet_model().to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    
    optimizer = optim.Adam(classifier.classifier[1].parameters(), lr=0.0001)
    
    print("\n--- Starting Training ---")
    classifier, history = train_model(
        classifier, criterion, optimizer, train_loader, val_loader, device, epochs=EPOCHS
    )
    
    print("\n--- Saving Model ---")
    torch.save(classifier.state_dict(), 'cat_dog_mobilenet_pytorch.pth')
    
    plot_history(history)
    evaluate_model(classifier, val_loader, device)