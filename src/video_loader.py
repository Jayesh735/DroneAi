# src/video_loader.py

import cv2
import torch
from utils import resize_image, normalize_image, convert_bgr_to_rgb

class VideoDataset(torch.utils.data.Dataset):
    """
    Loads frames from a video file and converts them to tensors
    """
    def __init__(self, video_path, transform=None):
        self.video_path = video_path
        self.transform = transform
        self.frames = self._load_frames()

    def _load_frames(self):
        frames = []
        cap = cv2.VideoCapture(self.video_path)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        frame = self.frames[idx]
        # Resize and preprocess
        frame = resize_image(frame, 256, 256)
        frame = convert_bgr_to_rgb(frame)
        frame = normalize_image(frame)
        if self.transform:
            frame = self.transform(frame)
        # Convert to tensor and reorder channels
        tensor_frame = torch.tensor(frame, dtype=torch.float).permute(2,0,1)
        label = 0  # Placeholder for classification/annotation
        return tensor_frame, label

# =========================
# Test video loader
# =========================
if __name__ == "__main__":
    video_path = "data/raw/test_video.mp4"  # Replace with your video
    dataset = VideoDataset(video_path)
    print(f"Loaded {len(dataset)} frames from video.")

    # Example: Access first frame
    frame, label = dataset[0]
    print(f"Frame shape: {frame.shape}, Label: {label}")
