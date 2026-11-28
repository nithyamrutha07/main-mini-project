import cv2
import mediapipe as mp
import joblib
import numpy as np
from collections import deque, Counter

from shared.hand_detection import extract_landmarks

# Load trained alphabet model
model = joblib.load("alphabet/models/alphabet_model.pkl")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Store the last 10 predictions and confidence scores
prediction_history = deque(maxlen=10)
confidence_history = deque(maxlen=10)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam could not be opened.")
    exit()

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
) as hands:

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to read webcam frame.")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:

            hand = result.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            features = extract_landmarks(hand)

            input_data = np.array(features).reshape(1, -1)

            probabilities = model.predict_proba(input_data)

            predicted_index = np.argmax(probabilities[0])

            letter = model.classes_[predicted_index]

            confidence = probabilities[0][predicted_index] * 100

            # Store current prediction
            prediction_history.append(letter)
            confidence_history.append(confidence)

            # Find most frequent letter in recent predictions
            letter_counts = Counter(prediction_history)

            stable_letter = letter_counts.most_common(1)[0][0]

            # Average confidence for the stable letter only
            stable_confidences = [
                score
                for predicted_letter, score in zip(
                    prediction_history,
                    confidence_history
                )
                if predicted_letter == stable_letter
            ]

            stable_confidence = np.mean(stable_confidences)

            cv2.putText(
                frame,
                f"Letter: {stable_letter}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                f"Confidence: {stable_confidence:.2f}%",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

        else:
            # Clear history when no hand is detected
            prediction_history.clear()
            confidence_history.clear()

            cv2.putText(
                frame,
                "No hand detected",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        cv2.imshow("ASL Alphabet Recognition", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()