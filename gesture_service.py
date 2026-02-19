import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
from collections import deque
from action_controller import execute_action

model = tf.keras.models.load_model("gesture_model.h5")

with open("data/labels.pkl", "rb") as f:
    encoder = pickle.load(f)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

prediction_buffer = deque(maxlen=5)
CONFIDENCE_THRESHOLD = 0.75

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)


if not cap.isOpened():
    print("ERROR: Camera not accessible")
    exit()

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    gesture_text = "No Hand"

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        row = []

        for lm in hand_landmarks.landmark:
            row.extend([lm.x, lm.y, lm.z])

        row = np.array(row).reshape(1, -1)

        pred = model.predict(row, verbose=0)
        confidence = np.max(pred)
        class_id = np.argmax(pred)

        if confidence > CONFIDENCE_THRESHOLD:

            gesture = encoder.inverse_transform([class_id])[0]
            prediction_buffer.append(gesture)

            if len(prediction_buffer) == prediction_buffer.maxlen:

                gesture = max(set(prediction_buffer),
                              key=prediction_buffer.count)

                gesture_text = gesture

                execute_action(gesture)

    cv2.putText(frame,
                f"Gesture: {gesture_text}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2)

    cv2.imshow("Gesture Control", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break


cap.release()
cv2.destroyAllWindows()
