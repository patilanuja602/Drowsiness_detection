import cv2
import mediapipe as mp
import numpy as np
import time
import platform
import sounddevice as sd
# Windows-only beep support; skipped entirely on Linux/macOS
if platform.system() == "Windows":
    import winsound

# --- Configuration ---
EAR_THRESHOLD = 0.25
DROWSY_DURATION_SEC = 0.5
MAR_THRESHOLD = 0.5
HEAD_TILT_THRESHOLD = 0.3

# Eye indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# --- Utility Functions ---
def distance(p1, p2):
    return np.linalg.norm(
        np.array([p1.x, p1.y]) - np.array([p2.x, p2.y])
    )

def calculate_ear(landmarks, eye):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye]

    vertical = distance(p2, p6) + distance(p3, p5)
    horizontal = distance(p1, p4)

    if horizontal == 0:
        return 0

    return vertical / (2.0 * horizontal)

def calculate_mar(landmarks):
    p_left = landmarks[61]
    p_right = landmarks[291]
    p_top = landmarks[13]
    p_bottom = landmarks[14]

    vertical = distance(p_top, p_bottom)
    horizontal = distance(p_left, p_right)

    if horizontal == 0:
        return 0

    return vertical / horizontal

def detect_head_tilt(landmarks):
    nose = landmarks[1]
    left_eye_inner = landmarks[133]
    right_eye_inner = landmarks[362]

    eye_center_x = (left_eye_inner.x + right_eye_inner.x) / 2.0
    tilt_distance = abs(nose.x - eye_center_x)

    return tilt_distance > HEAD_TILT_THRESHOLD

import sounddevice as sd

def play_alert():
    """Cross-platform audible beep using sounddevice (works on Linux/macOS/Windows)."""
    duration = 0.3   # seconds
    freq = 1000       # Hz
    sample_rate = 44100
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    tone = 0.5 * np.sin(2 * np.pi * freq * t)
    sd.play(tone, sample_rate)
    sd.wait()
# --- Main ---
def main():
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(2)

    drowsy_start_time = None
    last_beep_time = 0

    print("Starting Driver Monitoring System...")
    print("Press 'q' to quit.")

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            continue

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(image_rgb)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark

                # --- Calculations ---
                left_ear = calculate_ear(landmarks, LEFT_EYE)
                right_ear = calculate_ear(landmarks, RIGHT_EYE)
                avg_ear = (left_ear + right_ear) / 2.0

                mar = calculate_mar(landmarks)
                is_yawning = mar > MAR_THRESHOLD
                is_head_tilted = detect_head_tilt(landmarks)

                # --- Display ---
                cv2.putText(image, f"EAR: {avg_ear:.2f}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

                cv2.putText(image, f"MAR: {mar:.2f}", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

                if is_yawning:
                    cv2.putText(image, "YAWNING", (20, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,165,255), 2)

                if is_head_tilted:
                    cv2.putText(image, "HEAD TILT", (20, 160),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

                # --- Drowsiness Logic ---
                if avg_ear < EAR_THRESHOLD:
                    if drowsy_start_time is None:
                        drowsy_start_time = time.time()

                    elif time.time() - drowsy_start_time > DROWSY_DURATION_SEC:
                        cv2.putText(image, "DROWSY ALERT!", (20, 220),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)

                        current_time = time.time()
                        if current_time - last_beep_time > 0.5:
                            play_alert()
                            last_beep_time = current_time
                else:
                    drowsy_start_time = None

        cv2.imshow("Driver Monitoring System", image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()