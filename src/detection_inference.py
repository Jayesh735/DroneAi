# src/detection_inference.py

import cv2
from ultralytics import YOLO

# Load pre-trained YOLOv8 model (you can later train custom drone dataset)
model = YOLO("yolov8n.pt")  # nano version, lightweight and CPU-friendly

# Class labels for COCO (YOLO default)
COCO_CLASSES = model.names

def run_video_inference(video_source=0):
    """
    video_source: 0 for webcam or path to video file
    """
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print("Error: Cannot open video source.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection
        results = model(frame)[0]  # first frame's results

        # Draw boxes and labels
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = f"{COCO_CLASSES[cls]} {conf:.2f}"
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0,255,0), 2)

        cv2.imshow("Drone Threat Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# =========================
# Run
# =========================
if __name__ == "__main__":
    # Webcam
    run_video_inference(video_source=0)
    # Or video file
    # run_video_inference(video_source="data/raw/test_video.mp4")
