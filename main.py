import cv2
import mediapipe as mp
import pyautogui

# -------------------------------
# MEDIAPIPE SETUP
# -------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5
)

landmarker = HandLandmarker.create_from_options(options)

# -------------------------------
# CAMERA
# -------------------------------

cap = cv2.VideoCapture(0)

# -------------------------------
# SCREEN / MOUSE
# -------------------------------

screen_w, screen_h = pyautogui.size()

prev_x = 0
prev_y = 0

# Higher number = smoother but slower
smooth = 5

# Makes PyAutoGUI react faster
pyautogui.PAUSE = 0.01

# -------------------------------
# HAND CONNECTIONS
# -------------------------------

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (0, 17)
]

# -------------------------------
# MAIN LOOP
# -------------------------------

while True:

    success, frame = cap.read()

    if not success:
        print("Camera error")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # Convert BGR -> RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert to MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    # Detect hand
    result = landmarker.detect(mp_image)

    h, w, _ = frame.shape

    # -------------------------------
    # IF HAND DETECTED
    # -------------------------------

    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        # ---------------------------
        # INDEX FINGER MOUSE CONTROL
        # Landmark 8 = index fingertip
        # ---------------------------

        index_tip = hand[8]

        target_x = index_tip.x * screen_w
        target_y = index_tip.y * screen_h

        # Smooth cursor movement
        current_x = prev_x + (target_x - prev_x) / smooth
        current_y = prev_y + (target_y - prev_y) / smooth

        # Prevent coordinates going outside screen
        current_x = max(0, min(screen_w - 1, current_x))
        current_y = max(0, min(screen_h - 1, current_y))

        # Move actual mouse
        pyautogui.moveTo(
            current_x,
            current_y
        )

        prev_x = current_x
        prev_y = current_y

        # ---------------------------
        # DRAW HAND
        # ---------------------------

        points = []

        for landmark in hand:

            x = int(landmark.x * w)
            y = int(landmark.y * h)

            points.append((x, y))

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )

        # Draw skeleton
        for start, end in connections:

            cv2.line(
                frame,
                points[start],
                points[end],
                (255, 255, 255),
                2
            )

        # Highlight index fingertip
        index_x, index_y = points[8]

        cv2.circle(
            frame,
            (index_x, index_y),
            12,
            (0, 0, 255),
            3
        )

        cv2.putText(
            frame,
            "MOUSE ACTIVE",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "SHOW YOUR HAND",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # -------------------------------
    # DISPLAY
    # -------------------------------

    cv2.imshow("Finger Control", frame)

    # Q = quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# -------------------------------
# CLEANUP
# -------------------------------

cap.release()
landmarker.close()
cv2.destroyAllWindows()