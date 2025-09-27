# src/drawing.py

import cv2
import math
import numpy as np

def draw_annotations(frame, weapon_detections, human_detections, 
                     zone_detections, forbidden_zone, fps, threat_info):
    """
    Draws all annotations onto the frame, including detections, zones, and stats.
    """
    # 1. Draw the forbidden zone for context
    cv2.polylines(frame, [np.array(forbidden_zone, np.int32)], isClosed=True, color=(255, 255, 0), thickness=2)

    # 2. Draw Zone Breach Detections (General Objects like people, cars)
    for box, class_name in zone_detections:
        x1, y1, x2, y2 = map(int, box)
        label = f'BREACH: {class_name}'
        # Use a distinct color for zone breaches, like magenta
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

    # 3. Draw Human Pose and Emotion Detections
    for box, pose, emotion in human_detections:
        x1, y1, x2, y2 = map(int, box)
        # Use a standard color for human detections, like blue
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        
        pose_text = f"Pose: {pose}"
        emotion_text = f"Emotion: {emotion}"
        
        cv2.putText(frame, pose_text, (x1, y1 - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, emotion_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # 4. Draw Specialist Weapon Detections
    for box, score, weapon_type, color in weapon_detections:
        x1, y1, x2, y2 = map(int, box)
        conf_percent = math.ceil(score * 100)
        label = f'**{weapon_type.upper()}**: {conf_percent}%'
        
        # Draw using the specific color defined for this weapon
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # 5. Draw the overall Threat Level and FPS
    threat_level, threat_score, threat_color = threat_info
    threat_text = f"THREAT LEVEL: {threat_level} (Score: {threat_score})"
    cv2.putText(frame, threat_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, threat_color, 2)
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    return frame