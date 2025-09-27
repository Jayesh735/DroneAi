# src/weapon_detection_inference.py

import cv2
import time
import math
from ultralytics import YOLO
from evidence_manager import log_event

# --- Configuration ---
CONFIDENCE_THRESHOLD = 0.5
EVIDENCE_COOLDOWN_SECONDS = 10 # --- NEW: Cooldown period in seconds ---

def run_weapon_inference(video_source):
    # --- 1. Load your custom YOLOv8 model ---
    print("Loading custom weapon detection model (best1.pt)...")
    model = YOLO('best1.pt')
    print("Model loaded!")
    class_names = model.names

    # --- 2. Open video source ---
    try:
        cap = cv2.VideoCapture(int(video_source))
    except ValueError:
        cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source '{video_source}'.")
        return

    window_name = "Weapon Threat Detection (YOLOv8 Custom)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    prev_time = 0
    last_event_time = 0 # --- NEW: Variable to track the last event time ---

    # --- 3. Main processing loop ---
    while True:
        ret, frame = cap.read()
        if not ret: break

        current_time = time.time()
        fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        prev_time = current_time
        
        results = model(frame, stream=True, verbose=False)

        for r in results:
            boxes = r.boxes
            for box in boxes:
                confidence = box.conf[0]
                if confidence < CONFIDENCE_THRESHOLD:
                    continue
                
                # --- MODIFIED: Cooldown Check ---
                # Only log an event if the cooldown period has passed
                if (current_time - last_event_time) > EVIDENCE_COOLDOWN_SECONDS:
                    print(f"Cooldown ended. Checking for new events...")
                    
                    # 1. Prepare the details for the evidence packet
                    cls_index = int(box.cls[0])
                    class_name = class_names.get(cls_index, "WEAPON")
                    conf_percent = math.ceil(confidence * 100)
                    
                    event_details = {
                        "model": "best1.pt",
                        "class": class_name,
                        "confidence": f"{conf_percent}%"
                    }

                    # 2. Call the Evidence Manager
                    log_event(frame, "WeaponDetected", event_details)
                    
                    # 3. Reset the timer
                    last_event_time = current_time
                # --- END MODIFICATION ---

                # Drawing on the frame still happens on every detection
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = f'**{class_name.upper()}**: {conf_percent}%'
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.putText(frame, f"FPS: {int(fps)}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow(window_name, frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_weapon_inference(video_source="data/raw/test_video5.mp4")