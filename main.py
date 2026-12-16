import cv2
import mediapipe as mp
import numpy as np
import time
import math

mp_face = mp.solutions.face_detection
mp_hands = mp.solutions.hands
face_detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)
hand_tracker = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

MODES = ["BLUR", "PIXELATE", "BLACK_BAR"]
current_mode_idx = 0

tracked_faces = {}
next_face_id = 0

hover_face_id = None
hover_start_time = 0
DWELL_TIME = 1.0

last_pinch_time = 0
PINCH_COOLDOWN = 1.0

def apply_censor(frame, x, y, w, h, mode):
    h_img, w_img, _ = frame.shape
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w_img, x + w), min(h_img, y + h)
    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return frame

    if mode == "BLUR":
        k = max(15, (w // 3) | 1)
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 30)
    elif mode == "PIXELATE":
        small = cv2.resize(roi, (12, 12), interpolation=cv2.INTER_LINEAR)
        frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    elif mode == "BLACK_BAR":
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), -1)

    return frame

def update_face_tracking(detected_boxes):
    global tracked_faces, next_face_id
    updated_faces = {}

    for (x, y, w, h) in detected_boxes:
        cx, cy = x + w // 2, y + h // 2
        matched_id = None
        min_dist = 90

        for fid, data in tracked_faces.items():
            prev_cx, prev_cy = data["centroid"]
            dist = math.hypot(cx - prev_cx, cy - prev_cy)
            if dist < min_dist:
                min_dist = dist
                matched_id = fid

        if matched_id is not None:
            updated_faces[matched_id] = {
                "centroid": (cx, cy),
                "box": (x, y, w, h),
                "censored": tracked_faces[matched_id]["censored"]
            }
        else:
            updated_faces[next_face_id] = {
                "centroid": (cx, cy),
                "box": (x, y, w, h),
                "censored": True
            }
            next_face_id += 1

    tracked_faces = updated_faces

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Check macOS Camera permissions for VS Code / Terminal.")
        break

    frame = cv2.flip(frame, 1)
    h_img, w_img, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_results = face_detector.process(rgb_frame)
    detected_boxes = []
    if face_results.detections:
        for detection in face_results.detections:
            bbox = detection.location_data.relative_bounding_box
            x = int(bbox.xmin * w_img)
            y = int(bbox.ymin * h_img)
            w = int(bbox.width * w_img)
            h = int(bbox.height * h_img)
            detected_boxes.append((x, y, w, h))

    update_face_tracking(detected_boxes)

    hand_results = hand_tracker.process(rgb_frame)
    tip_pos = None

    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            index_tip = hand_landmarks.landmark[8]
            thumb_tip = hand_landmarks.landmark[4]

            ix, iy = int(index_tip.x * w_img), int(index_tip.y * h_img)
            tx, ty = int(thumb_tip.x * w_img), int(thumb_tip.y * h_img)
            tip_pos = (ix, iy)

            pinch_dist = math.hypot(ix - tx, iy - ty)
            if pinch_dist < 35 and (time.time() - last_pinch_time) > PINCH_COOLDOWN:
                current_mode_idx = (current_mode_idx + 1) % len(MODES)
                last_pinch_time = time.time()

    currently_hovering = None
    if tip_pos:
        px, py = tip_pos
        for fid, data in tracked_faces.items():
            x, y, w, h = data["box"]
            if x <= px <= x + w and y <= py <= y + h:
                currently_hovering = fid
                break

    if currently_hovering is not None:
        if hover_face_id == currently_hovering:
            elapsed = time.time() - hover_start_time
            progress = min(1.0, elapsed / DWELL_TIME)
            cv2.ellipse(frame, tip_pos, (24, 24), 0, 0, int(360 * progress), (0, 255, 0), 4)

            if elapsed >= DWELL_TIME:
                tracked_faces[currently_hovering]["censored"] = not tracked_faces[currently_hovering]["censored"]
                hover_start_time = time.time() + 0.5
        else:
            hover_face_id = currently_hovering
            hover_start_time = time.time()
    else:
        hover_face_id = None

    mode = MODES[current_mode_idx]
    for fid, data in tracked_faces.items():
        x, y, w, h = data["box"]
        if data["censored"]:
            frame = apply_censor(frame, x, y, w, h, mode)
            color = (0, 0, 255)
            label = f"ID {fid}: CENSORED"
        else:
            color = (0, 255, 0)
            label = f"ID {fid}: CLEAR"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if tip_pos:
        cv2.circle(frame, tip_pos, 10, (255, 255, 0), -1)

    cv2.putText(frame, f"Mode: {mode} | Pinch or Press 'M' to switch | 'Q' to quit", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2)

    cv2.imshow("Interactive Finger Censor (macOS)", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('m'):
        current_mode_idx = (current_mode_idx + 1) % len(MODES)

cap.release()
cv2.destroyAllWindows()
