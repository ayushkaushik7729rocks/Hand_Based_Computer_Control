import cv2
import mediapipe as mp
import csv
import os

gesture_name = input("Enter gesture name: ")
target_samples = 1250  

os.makedirs("data", exist_ok=True)
file_path = "data/dataset.csv"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

sample_count = 0

with open(file_path, "a", newline="") as f:
    writer = csv.writer(f)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        if results.multi_hand_landmarks:

            hand_landmarks = results.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            row = []

            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])

            row.append(gesture_name)
            writer.writerow(row)

            sample_count += 1

        cv2.rectangle(frame, (0, 0), (640, 80), (0, 0, 0), -1)

        cv2.putText(frame,
                    f"Gesture: {gesture_name}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2)

        cv2.putText(frame,
                    f"Samples: {sample_count}/{target_samples}",
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2)

        cv2.circle(frame, (600, 40), 10, (0, 0, 255), -1)

        cv2.imshow("Gesture Data Collection", frame)

        key = cv2.waitKey(1)

        if key == 27 or sample_count >= target_samples:
            break

cap.release()
cv2.destroyAllWindows()

print(f"\nCollected {sample_count} samples for '{gesture_name}'")
