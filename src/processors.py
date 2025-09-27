# src/processors.py

import cv2
import math
from ultralytics import YOLO
from deepface import DeepFace

# --- Helper Function for Emotion Analysis ---
def get_face_roi(frame, keypoints):
    """Crops the face region from the frame using keypoints for emotion analysis."""
    try:
        # Keypoint indices for COCO dataset
        L_EYE, R_EYE, NOSE = 1, 2, 0
        left_eye = keypoints[L_EYE][:2]
        right_eye = keypoints[R_EYE][:2]
        nose = keypoints[NOSE][:2]
        
        # Estimate face center and size based on eye distance
        face_center_x = int(nose[0])
        face_center_y = int((left_eye[1] + right_eye[1]) / 2)
        eye_dist = abs(left_eye[0] - right_eye[0])
        if eye_dist < 20: return None # Face is too small
            
        face_width = int(eye_dist * 2.5)
        face_height = int(face_width * 1.2)
        
        # Calculate bounding box, ensuring it's within frame boundaries
        x1 = max(0, face_center_x - face_width // 2)
        y1 = max(0, face_center_y - face_height // 2)
        x2 = x1 + face_width
        y2 = y1 + face_height
        
        return frame[y1:y2, x1:x2]
    except (IndexError, TypeError):
        return None

# --- Main Processing Functions ---

def process_weapons(frame, models_dict):
    """
    Runs inference using multiple specialist weapon models.
    'models_dict' is a dictionary: {'pistol': (model_obj, color), ...}
    Returns a list of detections: [(box, confidence, weapon_type, color), ...]
    """
    CONFIDENCE_THRESHOLD = 0.5
    all_detections = []

    # Iterate through each weapon model provided
    for weapon_type, (model, color) in models_dict.items():
        results = model(frame, stream=True, verbose=False)
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                confidence = box.conf[0].item()
                if confidence < CONFIDENCE_THRESHOLD:
                    continue
                
                # Get bounding box coordinates
                xyxy = box.xyxy[0].cpu().numpy()
                
                # Add the detected weapon info to our list
                all_detections.append((xyxy, confidence, weapon_type, color))

    return all_detections


def process_humans(frame, pose_model, frame_count, last_emotions):
    """
    Performs pose estimation and periodic emotion analysis on detected humans.
    Returns a list of detections and the updated emotions dictionary.
    Detections format: [(box, pose, emotion), ...]
    """
    FRAME_INTERVAL = 15 # Analyze emotion every 15 frames for performance
    CONFIDENCE_THRESHOLD = 0.5
    all_detections = []

    results = pose_model(frame, stream=True, verbose=False)

    for r in results:
        if r.keypoints and len(r.keypoints.xy) > 0:
            keypoints_tensor = r.keypoints.data
            boxes = r.boxes.xyxy.cpu().numpy()
            
            for i, person_keypoints in enumerate(keypoints_tensor):
                box = boxes[i]
                
                # --- Pose Logic (Simplified) ---
                pose = "Unknown"
                try:
                    L_WRIST, R_WRIST = 9, 10
                    L_SHOULDER, R_SHOULDER = 5, 6
                    if person_keypoints[L_WRIST][2] > 0.5 and person_keypoints[R_WRIST][2] > 0.5:
                         if person_keypoints[L_WRIST][1] < person_keypoints[L_SHOULDER][1] and \
                            person_keypoints[R_WRIST][1] < person_keypoints[R_SHOULDER][1]:
                            pose = "Hands Up"
                except IndexError:
                    pass

                # --- Emotion Logic ---
                if frame_count % FRAME_INTERVAL == 0:
                    face_roi = get_face_roi(frame, person_keypoints)
                    if face_roi is not None and face_roi.size > 0:
                        try:
                            analysis = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                            last_emotions[i] = analysis[0]['dominant_emotion'].capitalize()
                        except Exception:
                            last_emotions[i] = "N/A"
                
                current_emotion = last_emotions.get(i, "N/A")
                all_detections.append((box, pose, current_emotion))

    return all_detections, last_emotions


def process_zone_breaches(frame, object_model, forbidden_zone):
    """
    Detects objects of interest and checks if they have entered a forbidden zone.
    Returns a list of detections: [(box, class_name), ...]
    """
    CONFIDENCE_THRESHOLD = 0.5
    OBJECTS_OF_INTEREST = {'person', 'car', 'truck', 'motorcycle', 'bus'}
    all_detections = []

    results = object_model(frame, stream=True, verbose=False)
    
    for r in results:
        boxes = r.boxes
        for box in boxes:
            if box.conf[0] < CONFIDENCE_THRESHOLD:
                continue

            class_id = int(box.cls[0])
            class_name = object_model.names[class_id]
            
            if class_name in OBJECTS_OF_INTEREST:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Check if the center of the object is in the zone
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                if cv2.pointPolygonTest(forbidden_zone, (center_x, center_y), False) >= 0:
                    all_detections.append(((x1, y1, x2, y2), class_name))
    
    return all_detections