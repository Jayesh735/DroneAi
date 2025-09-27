# main_inference.py

import cv2
import time
import os
import csv
from collections import Counter
from datetime import datetime
from ultralytics import YOLO

from src.utils import initialize_zone
from src.processors import process_weapons, process_humans, process_zone_breaches
from src.drawing import draw_annotations
from src.threat_level import calculate_threat_level

# --- NEW: Configuration for Multiple Weapon Models ---
# Make sure these .pt files are in your main DroneAi directory
MODELS_TO_LOAD = {
    "knife": ('knife_detector_v1.pt', (255, 100, 0)),  # Orange for Knives
    "pistol": ('pistol_detector_v1.pt', (0, 100, 255)), # Blue for Pistols
    "rifle": ('rifle_detector_v1.pt', (0, 0, 255))      # Red for Rifles
}

# (The generate_summary_report function remains the same as before)
def generate_summary_report(log, video_path):
    # ... (no changes to this function)
    if not log:
        print("No data logged; skipping report generation.")
        return
    report_path = video_path
    if isinstance(video_path, int):
        report_path = f"Webcam Session ({datetime.now().strftime('%Y-%m-%d %H-%M')})"
    total_frames = len(log)
    counts = Counter(log)
    levels = ["NO THREAT", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
    summary = {level: f"{(counts.get(level, 0) / total_frames) * 100:.2f}" for level in levels}
    highest_level_index = 0
    for i, level in enumerate(levels):
        if counts.get(level, 0) > 0:
            highest_level_index = i
    summary['highest_threat_level'] = levels[highest_level_index]
    report_data = {
        'video_source': report_path, 'total_frames_analyzed': total_frames,
        'no_threat_percent': summary['NO THREAT'], 'low_threat_percent': summary['LOW'],
        'medium_threat_percent': summary['MEDIUM'], 'high_threat_percent': summary['HIGH'],
        'critical_threat_percent': summary['CRITICAL'], 'highest_threat_level': summary['highest_threat_level'],
        'analysis_timestamp': datetime.now().isoformat()
    }
    csv_file = 'analysis_summary.csv'
    file_exists = os.path.isfile(csv_file)
    with open(csv_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=report_data.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(report_data)
    print(f"Analysis summary for '{report_path}' has been saved to '{csv_file}'")


def main():
    # --- 1. Load All Models ---
    print("Loading AI models...")
    
    # --- MODIFIED: Load multiple weapon models ---
    weapon_models = {}
    for weapon_type, (model_file, color) in MODELS_TO_LOAD.items():
        if os.path.exists(model_file):
            weapon_models[weapon_type] = (YOLO(model_file), color)
            print(f"✅ Loaded '{weapon_type}' model from {model_file}")
        else:
            print(f"⚠️ Warning: Model file not found at '{model_file}'. Skipping.")
    if not weapon_models:
        print("❌ Error: No weapon models were loaded. Check file paths in main_inference.py")
        # We can continue without weapon detection or exit. Let's continue for now.
    
    pose_model = YOLO('yolov8n-pose.pt')
    object_model = YOLO('yolov8n.pt')
    print("Models loaded successfully!")

    # --- 2. Initialize Video Capture ---
    video_source = 0#"data/raw/test_video4.mp4" 
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error: Cannot open video source '{video_source}'.")
        return

    # --- 3. Initialize System State ---
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    forbidden_zone = initialize_zone(frame_width, frame_height)
    
    window_name = "Integrated Drone AI Surveillance | Press 'q' to quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    prev_time = 0
    frame_count = 0
    last_emotions = {}
    threat_level_log = []

    # --- 4. Main Processing Loop ---
    while True:
        ret, frame = cap.read()
        if not ret: 
            print("End of video stream.")
            break
        
        frame_count += 1
        current_time = time.time()
        fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        prev_time = current_time

        # --- 5. Run Inference & Calculate Threat ---
        # --- MODIFIED: Pass the dictionary of weapon models ---
        weapon_detections = process_weapons(frame, weapon_models)
        
        human_detections, last_emotions = process_humans(frame, pose_model, frame_count, last_emotions)
        zone_detections = process_zone_breaches(frame, object_model, forbidden_zone)
        threat_info = calculate_threat_level(weapon_detections, human_detections, zone_detections)
        
        threat_level_log.append(threat_info[0])
        
        annotated_frame = draw_annotations(frame, weapon_detections, human_detections, 
                                           zone_detections, forbidden_zone, fps, threat_info)
        
        cv2.imshow(window_name, annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): 
            print("Termination signal received.")
            break

    # --- 9. Cleanup & Report Generation ---
    cap.release()
    cv2.destroyAllWindows()
    print("Video analysis complete.")
    generate_summary_report(threat_level_log, video_source)

if __name__ == "__main__":
    main()