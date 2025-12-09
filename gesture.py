import cv2
import mediapipe as mp
from pynput.keyboard import Controller

# --------------------------
# Setup MediaPipe
# --------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.6)
mp_drawing = mp.solutions.drawing_utils

keyboard = Controller()


# --------------------------
# Gesture Detection
# --------------------------
def detect_gesture(hand_landmarks, hand_label):
    """
    Detects gesture based on hand landmarks and returns one of:
    'Open Palm', 'Fist', 'Pinky', 'Index', 'Thumb', or 'Unknown'
    """
    landmarks = hand_landmarks.landmark
    fingers = {}

    # Thumb detection (differs for left/right)
    if hand_label == "Right":
        fingers['thumb'] = landmarks[4].x < landmarks[3].x
    else:
        fingers['thumb'] = landmarks[4].x > landmarks[3].x

    # Finger extension check: tip.y < pip.y means finger is raised
    fingers['index'] = landmarks[8].y < landmarks[6].y
    fingers['middle'] = landmarks[12].y < landmarks[10].y
    fingers['ring'] = landmarks[16].y < landmarks[14].y
    fingers['pinky'] = landmarks[20].y < landmarks[18].y

    # Gesture classification
    if all([fingers['index'], fingers['middle'], fingers['ring'], fingers['pinky']]) and not fingers['thumb']:
        return "Open Palm"  # Move forward
    if not any(fingers.values()):
        return "Fist"       # Move backward
    if fingers['pinky'] and not any([fingers['thumb'], fingers['index'], fingers['middle'], fingers['ring']]):
        return "Pinky"      # Move left
    if fingers['index'] and not any([fingers['thumb'], fingers['middle'], fingers['ring'], fingers['pinky']]):
        return "Index"      # Move right
    if fingers['thumb'] and not any([fingers['index'], fingers['middle'], fingers['ring'], fingers['pinky']]):
        return "Thumb"      # Stop
    return "Unknown"


# --------------------------
# Keyboard Helper
# --------------------------
def release_all():
    """Release all movement keys"""
    for key in ['w', 'a', 's', 'd']:
        keyboard.release(key)


# --------------------------
# Main Loop
# --------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("❌ Could not open webcam. Please check your camera connection.")

print("✅ Gesture Control Active — Press 'Q' to quit.\n")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        current_gesture = "No Hand"

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                hand_label = handedness.classification[0].label
                gesture = detect_gesture(hand_landmarks, hand_label)
                current_gesture = gesture

                # Reset all keys before new gesture
                release_all()

                # --------------------------
                # Map Gesture → Action
                # --------------------------
                if gesture == "Open Palm":
                    keyboard.press('w')  # forward
                elif gesture == "Fist":
                    keyboard.press('s')  # backward
                elif gesture == "Pinky":
                    keyboard.press('a')  # left
                elif gesture == "Index":
                    keyboard.press('d')  # right
                elif gesture == "Thumb":
                    release_all()        # stop
                else:
                    release_all()

        else:
            # No hands detected — stop movement
            release_all()

        # --------------------------
        # Display Info
        # --------------------------
        cv2.putText(frame, f"Gesture: {current_gesture}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("🚗 Gesture Control (Q to Quit)", frame)

        if cv2.waitKey(5) & 0xFF in [ord('q'), ord('Q')]:
            break

except KeyboardInterrupt:
    print("\n🛑 Interrupted by user.")

finally:
    release_all()
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("✅ Closed gracefully.")
