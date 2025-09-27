

import cv2
import time
import os
from ultralytics import YOLO
from deepface import DeepFace

# --- Configuration ---
OUTPUT_DIR = "action_captures"
os.makedirs(OUTPUT_DIR, exist_ok=True)
CONFIDENCE_THRESHOLD = 0.5
FRAME_INTERVAL = 10 

# --- Keypoint Indices for COCO dataset ---
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16

# --- Helper & Logic Functions ---

def get_face_roi(frame, keypoints):
    """Crops the face region from the frame using keypoints."""
    try:
        left_eye = keypoints[L_EYE][:2]
        right_eye = keypoints[R_EYE][:2]
        nose = keypoints[NOSE][:2]
        
        face_center_x = int(nose[0])
        face_center_y = int((left_eye[1] + right_eye[1]) / 2)
        
        eye_dist = abs(left_eye[0] - right_eye[0])
        if eye_dist < 20: return None
            
        face_width = int(eye_dist * 2.5)
        face_height = int(face_width * 1.2)
        
        x1 = max(0, face_center_x - face_width // 2)
        y1 = max(0, face_center_y - face_height // 2)
        x2 = x1 + face_width
        y2 = y1 + face_height
        
        face_roi = frame[y1:y2, x1:x2]
        return face_roi
    except (IndexError, TypeError):
        return None

def check_pose(keypoints):
    """Analyzes keypoints and returns the name of the detected pose."""
    if keypoints.shape[0] < 17: return "Unknown"
    if is_t_pose(keypoints): return "T-Pose"
    if is_hands_up(keypoints): return "Hands Up"
    if is_standing_straight(keypoints): return "Standing"
    return "Unknown"

def is_hands_up(keypoints):
    """Checks if hands are raised above shoulders."""
    try:
        if keypoints[L_WRIST][2] < 0.5 or keypoints[R_WRIST][2] < 0.5: return False
        return keypoints[L_WRIST][1] < keypoints[L_SHOULDER][1] and \
               keypoints[R_WRIST][1] < keypoints[R_SHOULDER][1]
    except IndexError: return False

def is_t_pose(keypoints):
    """Checks for T-pose: arms straight out and horizontal."""
    try:
        for kp_index in [L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST]:
            if keypoints[kp_index][2] < 0.5: return False
        
        shoulder_y_avg = (keypoints[L_SHOULDER][1] + keypoints[R_SHOULDER][1]) / 2
        tolerance = abs(keypoints[L_SHOULDER][1] - keypoints[L_HIP][1]) * 0.2
        
        horizontal_check = keypoints[L_WRIST][0] < keypoints[L_SHOULDER][0] and \
                           keypoints[R_WRIST][0] > keypoints[R_SHOULDER][0]

        return horizontal_check and \
               abs(keypoints[L_ELBOW][1] - shoulder_y_avg) < tolerance and \
               abs(keypoints[R_ELBOW][1] - shoulder_y_avg) < tolerance and \
               abs(keypoints[L_WRIST][1] - shoulder_y_avg) < tolerance and \
               abs(keypoints[R_WRIST][1] - shoulder_y_avg) < tolerance
    except IndexError: return False

def is_standing_straight(keypoints):
    """Checks if the person is standing relatively straight."""
    try:
        for kp_index in [L_HIP, R_HIP, L_WRIST, R_WRIST, L_ANKLE, R_ANKLE]:
            if keypoints[kp_index][2] < 0.5: return False
        
        hands_down = keypoints[L_WRIST][1] > keypoints[L_HIP][1] and \
                     keypoints[R_WRIST][1] > keypoints[R_HIP][1]
                     
        vertical_alignment = abs(keypoints[L_ANKLE][0] - keypoints[L_HIP][0]) < 50 and \
                             abs(keypoints[R_ANKLE][0] - keypoints[R_HIP][0]) < 50
        
        return hands_down and vertical_alignment
    except IndexError: return False


def run_human_analysis(video_source):
    print("Loading YOLOv8n-Pose model...")
    model = YOLO('yolov8n-pose.pt')
    print("Model loaded!")

    try:
        cap = cv2.VideoCapture(int(video_source))
    except ValueError:
        cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source '{video_source}'.")
        return

    window_name = "Human Action & Emotion Analysis"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    prev_time = 0
    frame_count = 0
    last_emotions = {}
    last_poses = {}

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1

        current_time = time.time()
        fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        prev_time = current_time

        results = model(frame, stream=True, verbose=False)

        for r in results:
            if r.keypoints and len(r.keypoints.xy) > 0:
                keypoints_tensor = r.keypoints.data
                boxes = r.boxes.xyxy
                
                for i, person_keypoints in enumerate(keypoints_tensor):
                    box = boxes[i]
                    x1, y1, x2, y2 = map(int, box)
                    
                    # --- Get Pose and Emotion Data ---
                    last_poses[i] = check_pose(person_keypoints)
                    
                    if frame_count % FRAME_INTERVAL == 0:
                        face_roi = get_face_roi(frame, person_keypoints)
                        if face_roi is not None and face_roi.size > 0:
                            try:
                                result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                                last_emotions[i] = result[0]['dominant_emotion'].capitalize()
                            except Exception as e:
                                last_emotions[i] = "Unknown"
                    
                    # --- Draw Bounding Box and Separate Labels ---
                    current_pose = last_poses.get(i, "Unknown")
                    current_emotion = last_emotions.get(i, "Unknown")
                    
                    # Draw a standard blue box for all detected persons
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    
                    # Create and draw the POSE label
                    pose_text = f"Pose: {current_pose}"
                    cv2.putText(frame, pose_text, (x1, y1 - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                    
                    # Create and draw the EMOTION label
                    emotion_text = f"Emotion: {current_emotion}"
                    cv2.putText(frame, emotion_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        cv2.putText(frame, f"FPS: {int(fps)}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow(window_name, frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_human_analysis(video_source=0)