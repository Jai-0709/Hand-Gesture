import cv2
import mediapipe as mp

# MediaPipe Setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        print("Camera Error")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):

            hand_label = results.multi_handedness[idx].classification[0].label

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(
                    color=(0, 255, 0),
                    thickness=2,
                    circle_radius=2
                ),
                mp_draw.DrawingSpec(
                    color=(255, 0, 0),
                    thickness=2
                )
            )

            h, w, c = frame.shape

            landmarks = []

            for lm in hand_landmarks.landmark:
                cx = int(lm.x * w)
                cy = int(lm.y * h)
                landmarks.append((cx, cy))

            if len(landmarks) == 0:
                continue

            # ---------------------------
            # Finger States
            # ---------------------------

            thumb = 0
            index = 0
            middle = 0
            ring = 0
            pinky = 0

            # Thumb Detection
            if hand_label == "Right":

                if landmarks[4][0] < landmarks[3][0]:
                    thumb = 1

            else:  # Left Hand

                if landmarks[4][0] > landmarks[3][0]:
                    thumb = 1

            # Index
            if landmarks[8][1] < landmarks[6][1]:
                index = 1

            # Middle
            if landmarks[12][1] < landmarks[10][1]:
                middle = 1

            # Ring
            if landmarks[16][1] < landmarks[14][1]:
                ring = 1

            # Pinky
            if landmarks[20][1] < landmarks[18][1]:
                pinky = 1

            finger_count = thumb + index + middle + ring + pinky

            # ---------------------------
            # Gesture Recognition
            # ---------------------------

            thumb_tip_y = landmarks[4][1]
            wrist_y = landmarks[0][1]

            gesture = "UNKNOWN"

            # 👍 Thumbs Up
            if (
                thumb == 1 and
                index == 0 and
                middle == 0 and
                ring == 0 and
                pinky == 0 and
                thumb_tip_y < wrist_y
            ):
                gesture = "THUMBS UP"

            # 👎 Thumbs Down
            elif (
                thumb == 1 and
                index == 0 and
                middle == 0 and
                ring == 0 and
                pinky == 0 and
                thumb_tip_y > wrist_y
            ):
                gesture = "THUMBS DOWN"

            # 🤟 I Love You
            elif (
                thumb == 1 and
                index == 1 and
                middle == 0 and
                ring == 0 and
                pinky == 1
            ):
                gesture = "I LOVE YOU"

            # ✌️ Victory
            elif (
                thumb == 0 and
                index == 1 and
                middle == 1 and
                ring == 0 and
                pinky == 0
            ):
                gesture = "VICTORY"

            # ✊ Fist
            elif finger_count == 0:
                gesture = "FIST"

            # ☝️ One
            elif (
                thumb == 0 and
                index == 1 and
                middle == 0 and
                ring == 0 and
                pinky == 0
            ):
                gesture = "ONE"

            # ✌️ Two
            elif (
                thumb == 0 and
                index == 1 and
                middle == 1 and
                ring == 0 and
                pinky == 0
            ):
                gesture = "TWO"

            # 3️⃣ Three
            elif (
                thumb == 0 and
                index == 1 and
                middle == 1 and
                ring == 1 and
                pinky == 0
            ):
                gesture = "THREE"

            # 4️⃣ Four
            elif (
                thumb == 0 and
                index == 1 and
                middle == 1 and
                ring == 1 and
                pinky == 1
            ):
                gesture = "FOUR"

            # ✋ Palm Open
            elif finger_count == 5:
                gesture = "PALM OPEN"

            wrist_x = landmarks[0][0]
            wrist_y = landmarks[0][1]

            cv2.putText(
                frame,
                f"{hand_label} Hand",
                (wrist_x - 50, wrist_y - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Gesture: {gesture}",
                (wrist_x - 50, wrist_y - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Fingers: {finger_count}",
                (wrist_x - 50, wrist_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

    cv2.imshow("Advanced Hand Gesture Recognition", frame)

    key = cv2.waitKey(1)

    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()