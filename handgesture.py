"""
Hand Gesture Mouse
- Tracks hand using MediaPipe
- Moves mouse with index-finger tip
- Left click: pinch (thumb tip + index tip)
- Right click: index tip + middle tip pinch
- Drag: hold pinch (left-click) while moving
- Smooths cursor movement to reduce jitter

Requirements:
    pip install opencv-python mediapipe pyautogui
Run:
    python hand_gesture_mouse.py
Press 'q' to quit.
"""
import cv2
import mediapipe as mp
import pyautogui
import math
import time

SMOOTHING = 0.2         
CLICK_THRESH = 0.04     
RIGHT_CLICK_THRESH = 0.04
CAMERA_INDEX = 0
FRAME_REDUCTION = 100   
# ----------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(3, 1280)
cap.set(4, 720)

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.5)

# Smoothing state
prev_x, prev_y = 0, 0

# Click / drag state
left_down = False
right_down = False
last_left_click_time = 0
LEFT_CLICK_COOLDOWN = 0.28  

def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def norm_to_screen(norm_x, norm_y, frame_w, frame_h):
    """
    Map normalized coords (0..1) from mediapipe to screen coords,
    optionally applying a frame reduction margin for better control.
    """
    # Convert normalized to pixel in camera
    cam_x = int(norm_x * frame_w)
    cam_y = int(norm_y * frame_h)
    # Apply frame reduction (margin)
    margin = FRAME_REDUCTION
    cam_x = max(margin, min(frame_w - margin, cam_x))
    cam_y = max(margin, min(frame_h - margin, cam_y))
    # Map to screen
    # Normalize within the reduced area
    effective_w = frame_w - 2 * margin
    effective_h = frame_h - 2 * margin
    rel_x = (cam_x - margin) / effective_w
    rel_y = (cam_y - margin) / effective_h
    scr_x = int(rel_x * screen_w)
    scr_y = int(rel_y * screen_h)
    return scr_x, scr_y

print("Starting Hand Gesture Mouse. Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_h, frame_w, _ = frame.shape

    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        lm = hand_landmarks.landmark

        thumb_tip = (lm[4].x, lm[4].y)
        index_tip = (lm[8].x, lm[8].y)
        middle_tip = (lm[12].x, lm[12].y)

        target_x, target_y = norm_to_screen(index_tip[0], index_tip[1], frame_w, frame_h)
        if prev_x == 0 and prev_y == 0:
            smooth_x, smooth_y = target_x, target_y
        else:
            smooth_x = int(prev_x + (target_x - prev_x) * SMOOTHING)
            smooth_y = int(prev_y + (target_y - prev_y) * SMOOTHING)

        # Move mouse
        try:
            pyautogui.moveTo(smooth_x, smooth_y)
        except Exception as e:
            # PyAutoGUI might throw if permissions are missing; keep app running
            print("pyautogui move error:", e)

        prev_x, prev_y = smooth_x, smooth_y

        # Distances in normalized coordinates (hand landmark coordinates are normalized)
        d_thumb_index = distance(thumb_tip, index_tip)
        d_index_middle = distance(index_tip, middle_tip)

        # LEFT CLICK: thumb-index pinch
        now = time.time()
        if d_thumb_index < CLICK_THRESH:
            # pinch detected
            if not left_down and (now - last_left_click_time) > LEFT_CLICK_COOLDOWN:
                # trigger single click
                pyautogui.mouseDown()
                left_down = True
                last_left_click_time = now
            # if already down, keep dragging (mouseDown already called)
        else:
            # pinch released
            if left_down:
                pyautogui.mouseUp()
                left_down = False

        # RIGHT CLICK: index-middle pinch (single click)
        if d_index_middle < RIGHT_CLICK_THRESH:
            if not right_down and (now - last_left_click_time) > LEFT_CLICK_COOLDOWN:
                # perform right click
                pyautogui.click(button='right')
                right_down = True
                last_left_click_time = now
        else:
            right_down = False

        # Draw UI on frame for feedback
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        # Show distances and statuses
        cv2.putText(frame, f"Thumb-Index: {d_thumb_index:.3f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f"Index-Middle: {d_index_middle:.3f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f"LeftDown: {left_down}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("Hand Gesture Mouse", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
