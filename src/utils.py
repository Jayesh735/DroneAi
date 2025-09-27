# src/utils.py

import numpy as np

# --- Keypoint Indices for COCO dataset ---
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16

def initialize_zone(frame_width, frame_height):
    """Initializes the forbidden zone as a polygon for the bottom right quadrant."""
    start_x = frame_width // 2
    start_y = frame_height // 2
    end_x = frame_width - 50
    end_y = frame_height - 50
    
    zone = np.array([
        [start_x, start_y], [end_x, start_y],
        [end_x, end_y], [start_x, end_y]
    ], np.int32)
    return zone

def check_pose(keypoints):
    """Analyzes keypoints and returns the name of the detected pose."""
    if keypoints.shape[0] < 17: return "Unknown"
    if is_t_pose(keypoints): return "T-Pose"
    if is_hands_up(keypoints): return "Hands Up"
    if is_standing_straight(keypoints): return "Standing"
    return "Unknown"

def is_hands_up(keypoints):
    try:
        if keypoints[L_WRIST][2] < 0.5 or keypoints[R_WRIST][2] < 0.5: return False
        return keypoints[L_WRIST][1] < keypoints[L_SHOULDER][1] and \
               keypoints[R_WRIST][1] < keypoints[R_SHOULDER][1]
    except IndexError: return False

def is_t_pose(keypoints):
    try:
        # (This function can be copied from your previous human_analysis script)
        return False # Placeholder
    except IndexError: return False

def is_standing_straight(keypoints):
    try:
        # (This function can be copied from your previous human_analysis script)
        return True # Placeholder
    except IndexError: return False

def get_face_roi(frame, keypoints):
    """Crops the face region from the frame using keypoints for emotion analysis."""
    try:
        nose = keypoints[NOSE][:2]
        left_eye = keypoints[L_EYE][:2]
        right_eye = keypoints[R_EYE][:2]
        
        face_center_x = int(nose[0])
        face_center_y = int((left_eye[1] + right_eye[1]) / 2)
        
        eye_dist = abs(left_eye[0] - right_eye[0])
        if eye_dist < 20: return None
            
        face_width = int(eye_dist * 2.5)
        face_height = int(face_width * 1.2)
        
        x1 = max(0, face_center_x - face_width // 2)
        y1 = max(0, face_center_y - face_height // 2)
        face_roi = frame[y1:y1 + face_height, x1:x1 + face_width]
        return face_roi
    except (IndexError, TypeError):
        return None