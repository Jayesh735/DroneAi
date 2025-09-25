# src/drone_pipeline.py

import cv2
from ultralytics import YOLO
import random
import os
import csv

# =========================
# Setup
# =========================
model = YOLO("yolov8n.pt")
COCO_CLASSES = model.names
THREAT_CLASSES = ["person", "car", "truck", "bus", "drone"]

COLORS = {}

def get_color(obj_id):
    if obj_id not in COLORS:
        COLORS[obj_id] = tuple([random.randint(0, 255) for _ in range(3)])
    return COLORS[obj_id]

# =========================
# Utility
# =========================
def alert_threat(detected_class, conf, obj_id):
    print(f"ALERT: {detected_class} (ID:{obj_id}) detected with confidence {conf:.2f}")

# =========================
# Pipeline with Video Saving and Enhanced CSV Logging
# =========================
def run_drone_pipeline(video_source=0, save_output=True, save_csv=True):
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print("Error: Cannot open video source.")
        return

    # Output directories
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "processed_output.mp4")
    csv_file = os.path.join(output_dir, "detection_log.csv")

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

    if save_csv:
        csv_f = open(csv_file, mode="w", newline="")
        csv_writer = csv.writer(csv_f)
        csv_writer.writerow([
            "frame_number", "object_id", "class", "confidence",
            "x1","y1","x2","y2",
            "bbox_width","bbox_height","bbox_area",
            "center_x","center_y",
            "velocity_x","velocity_y","speed"
        ])

    frame_number = 0
    previous_centers = {}  # store last center per object_id

    results = model.track(
        source=video_source,
        tracker="bytetrack.yaml",
        show=False,
        stream=True,
        conf=0.25
    )

    for result in results:
        frame_number += 1
        frame = result.orig_img.copy()

        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                obj_id = int(box.id[0]) if box.id is not None else -1
                label = COCO_CLASSES[cls]

                # Compute derived features
                bbox_width = x2 - x1
                bbox_height = y2 - y1
                bbox_area = bbox_width * bbox_height
                center_x = (x1 + x2)/2
                center_y = (y1 + y2)/2

                # Velocity
                if obj_id in previous_centers:
                    velocity_x = center_x - previous_centers[obj_id][0]
                    velocity_y = center_y - previous_centers[obj_id][1]
                else:
                    velocity_x = 0
                    velocity_y = 0
                speed = (velocity_x**2 + velocity_y**2)**0.5
                previous_centers[obj_id] = (center_x, center_y)

                # Alert
                if label in THREAT_CLASSES:
                    alert_threat(label, conf, obj_id)

                # Draw bounding box and label
                color = get_color(obj_id)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                display_text = f"{label} {conf:.2f} ID:{obj_id}"
                cv2.putText(frame, display_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Log to CSV
                if save_csv:
                    csv_writer.writerow([
                        frame_number, obj_id, label, conf,
                        x1, y1, x2, y2,
                        bbox_width, bbox_height, bbox_area,
                        center_x, center_y,
                        velocity_x, velocity_y, speed
                    ])

        if save_output:
            out.write(frame)

        cv2.imshow("Drone Threat Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if save_output:
        out.release()
    if save_csv:
        csv_f.close()
    cv2.destroyAllWindows()
    print(f"Processed video saved to {output_file}")
    print(f"Detection log saved to {csv_file}")

# =========================
# Run
# =========================
if __name__ == "__main__":
    run_drone_pipeline(video_source=0)  # Change 0 to video path if needed
