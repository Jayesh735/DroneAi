# src/utils.py

import cv2
import os
import matplotlib.pyplot as plt
import numpy as np

# =========================
# Image & Video Utilities
# =========================
def load_images_from_folder(folder_path, extensions=(".png", ".jpg", ".jpeg")):
    """Load all images from a folder"""
    images = []
    filenames = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(extensions):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path)
            if img is not None:
                images.append(img)
                filenames.append(filename)
    return images, filenames

def read_video_frames(video_path):
    """Read frames from a video file"""
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames

def save_image(image, path):
    """Save an image to disk"""
    cv2.imwrite(path, image)

def resize_image(image, width, height):
    """Resize image to specified width and height"""
    return cv2.resize(image, (width, height))

# =========================
# Visualization
# =========================
def show_image(image, title="Image"):
    """Display an image using matplotlib"""
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()

def plot_images_grid(images, titles=None, rows=1, cols=1):
    """Plot multiple images in a grid"""
    plt.figure(figsize=(cols*3, rows*3))
    for i in range(len(images)):
        plt.subplot(rows, cols, i+1)
        plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
        if titles:
            plt.title(titles[i])
        plt.axis('off')
    plt.show()

# =========================
# Misc Utilities
# =========================
def ensure_dir(directory):
    """Create directory if it doesn't exist"""
    if not os.path.exists(directory):
        os.makedirs(directory)

def normalize_image(image):
    """Normalize image to 0-1 range"""
    return image / 255.0

def convert_bgr_to_rgb(image):
    """Convert OpenCV BGR image to RGB"""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
