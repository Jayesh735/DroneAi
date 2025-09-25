# src/train.py

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

from utils import resize_image, normalize_image, convert_bgr_to_rgb, ensure_dir
from utils import load_images_from_folder
from video_loader import VideoDataset

# =========================
# Image Dataset
# =========================
class DroneImageDataset(Dataset):
    def __init__(self, data_dir="data/raw", transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.images, _ = load_images_from_folder(data_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        # Resize & preprocess
        image = resize_image(image, 256, 256)
        image = convert_bgr_to_rgb(image)
        image = normalize_image(image)
        if self.transform:
            image = self.transform(image)
        return torch.tensor(image, dtype=torch.float).permute(2,0,1), torch.tensor(0, dtype=torch.long)


# =========================
# Simple CNN Model
# =========================
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Linear(32*64*64, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# =========================
# Training Loop
# =========================
def train_model(dataset_type="images", data_path="data/raw"):
    """
    dataset_type: "images" or "video"
    data_path: folder for images or path to video file
    """
    transform = transforms.Compose([])

    # Select dataset
    if dataset_type == "images":
        dataset = DroneImageDataset(data_dir=data_path, transform=transform)
    elif dataset_type == "video":
        dataset = VideoDataset(video_path=data_path, transform=transform)
    else:
        raise ValueError("dataset_type must be 'images' or 'video'")

    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    # Model setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    epochs = 5
    for epoch in range(epochs):
        running_loss = 0.0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(dataloader):.4f}")

    # Save model
    ensure_dir("outputs")
    torch.save(model.state_dict(), "outputs/drone_model.pth")
    print("Training complete and model saved!")


# =========================
# Run
# =========================
if __name__ == "__main__":
    # Example usage
    # train_model(dataset_type="images", data_path="data/raw")
    # or for video:
    # train_model(dataset_type="video", data_path="data/raw/test_video.mp4")

    # Default: train on images folder
    train_model(dataset_type="images", data_path="data/raw")
