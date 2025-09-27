

import cv2
import time
import os
from ultralytics import YOLO
import numpy as np 
import math


CONFIDENCE_THRESHOLD = 0.5


FORBIDDEN_ZONE = None 

def initialize_zone(frame_width, frame_height):
    """Initializes the forbidden zone based on frame dimensions."""

    start_x = frame_width // 2
    start_y = frame_height // 2
    end_x = frame_width - 50
    end_y = frame_height - 50
    
    zone = np.array([
        [start_x, start_y],
        [end_x, start_y],
        [end_x, end_y],
        [start_x, end_y]
    ], np.int32)
    return zone

def run_video_inference(video_source):
    global FORBIDDEN_ZONE 
    
    print("Loading YOLOv8n model...")
    model = YOLO('yolov8n.pt')
    print("Model loaded!")


    class_names = model.names

    try:
        cap = cv2.VideoCapture(int(video_source))
    except ValueError:
        cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source '{video_source}'.")
        return
        

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FORBIDDEN_ZONE = initialize_zone(frame_width, frame_height)

    window_name = "Drone Threat Detection (YOLOv8)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    prev_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Draw the forbidden zone on the frame for visualization
        cv2.polylines(frame, [FORBIDDEN_ZONE], isClosed=True, color=(255, 255, 0), thickness=2) 

        current_time = time.time()
        fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        prev_time = current_time

        results = model(frame, stream=True, verbose=False)

        for r in results:
            boxes = r.boxes
            for box in boxes:
                # First, check the confidence score
                if box.conf[0] < CONFIDENCE_THRESHOLD:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_index = int(box.cls[0])
                
                # CHECK THE CONTEXT (IS IT IN THE ZONE?)
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                is_in_zone = cv2.pointPolygonTest(FORBIDDEN_ZONE, (center_x, center_y), False) >= 0

                class_name = class_names[cls_index]
                conf_percent = math.ceil(box.conf[0] * 100)
                label = f'{class_name}: {conf_percent}%'
                
                if is_in_zone:
                    # Draw a RED box and label for objects in the zone
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)
                else:
                    # Draw a GREEN box for objects outside the zone
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(frame, f"FPS: {int(fps)}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n--- Analysis Complete ---")


if __name__ == "__main__":
    run_video_inference(video_source=0)