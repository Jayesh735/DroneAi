# src/detector.py

import cv2
import time
import torch
from ultralytics import YOLO

from src.utils import initialize_zone
from src.processors import process_weapons, process_humans, process_zone_breaches
from src.drawing import draw_annotations
from src.threat_level import calculate_threat_level

class ThreatDetector:
    def __init__(self, resize_width=640, resize_height=480):
        # --- 1. System Configuration ---
        self.RESIZE_WIDTH = resize_width
        self.RESIZE_HEIGHT = resize_height
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Initializing Detector on device: {device}")

        # --- 2. Load All Models ---
        self.weapon_model = YOLO('best1.pt').to(device)
        self.pose_model = YOLO('yolov8n-pose.pt').to(device)
        self.object_model = YOLO('yolov8n.pt').to(device)
        
        # --- 3. Initialize System State ---
        self.forbidden_zone = initialize_zone(self.RESIZE_WIDTH, self.RESIZE_HEIGHT)
        self.frame_count = 0
        self.last_emotions = {}
        self.last_weapon_detections = []
        self.last_human_detections = []
        self.last_zone_detections = []
        self.prev_time = 0

    def process_frame(self, frame):
        """Processes a single frame and returns the annotated frame."""
        if frame is None:
            return None

        # --- Resize for performance ---
        frame = cv2.resize(frame, (self.RESIZE_WIDTH, self.RESIZE_HEIGHT))
        
        self.frame_count += 1
        current_time = time.time()
        fps = 1 / (current_time - self.prev_time) if (current_time - self.prev_time) > 0 else 0
        self.prev_time = current_time

        # --- Staggered Inference ---
        if self.frame_count % 3 == 0:
            self.last_weapon_detections = process_weapons(frame, self.weapon_model)
        elif self.frame_count % 3 == 1:
            self.last_human_detections, self.last_emotions = process_humans(frame, self.pose_model, self.frame_count, self.last_emotions)
        elif self.frame_count % 3 == 2:
            self.last_zone_detections = process_zone_breaches(frame, self.object_model, self.forbidden_zone)
        
        # --- Calculate threat level ---
        threat_info = calculate_threat_level(self.last_weapon_detections, self.last_human_detections, self.last_zone_detections)
        
        # --- Draw annotations ---
        annotated_frame = draw_annotations(
            frame.copy(),
            self.last_weapon_detections, 
            self.last_human_detections, 
            self.last_zone_detections, 
            self.forbidden_zone,
            fps,
            threat_info
        )
        
        return annotated_frame