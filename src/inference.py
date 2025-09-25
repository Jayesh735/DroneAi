# src/inference.py

import cv2
import torch
import torch.nn as nn
from utils import resize_image, normalize_image, convert_bgr_to_rgb
from train import SimpleCNN

# =========================
# Load model
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleCNN(num_classes=2).to(device)
model.load_state_dict(torch.load("outputs/drone_model.pth", map_location=device))
model.eval()  # Set to evaluation mode

# =========================
# Prediction function
# =========================
def predict_frame(frame):
    img = resize_image(frame, 256, 256)
    img = convert_bgr_to_rgb(img)
    img = normalize_image(img)
    tensor_img = torch.tensor(img, dtype=torch.float).permute(2,0,1).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor_img)
        _, predicted = torch.max(output, 1)
    return predicted.item()

# =========================
# Real-time video inference
# =========================
def run_inference(video_source=0):
    """
    video_source: 0 for webcam, or path to video file
    """
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print("Error: Cannot open video source.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pred = predict_frame(frame)
        label_text = f"Prediction: {pred}"

        # Display prediction on frame
        cv2.putText(frame, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
        cv2.imshow("Drone AI Inference", frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# =========================
# Run
# =========================
if __name__ == "__main__":
    # Webcam
    run_inference(video_source=0)
    # Or test on a video file
    # run_inference(video_source="data/raw/test_video.mp4")
