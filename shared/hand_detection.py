
import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def extract_landmarks(hand_landmarks):
    """Convert 21 hand landmarks into 63 normalized values."""

    coords = np.array([
        [lm.x, lm.y, lm.z]
        for lm in hand_landmarks.landmark
    ], dtype=np.float32)

    # Make coordinates relative to the wrist
    coords -= coords[0]

    # Scale for consistency between hand sizes and distances
    scale = np.max(np.abs(coords[:, :2]))
    if scale > 0:
        coords /= scale

    return coords.flatten()


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Webcam could not be opened.")
        return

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
                for hand in result.multi_hand_landmarks:

                    mp_draw.draw_landmarks(
                        frame,
                        hand,
                        mp_hands.HAND_CONNECTIONS
                    )

                    features = extract_landmarks(hand)

                    cv2.putText(
                        frame,
                        "Hand Detected!",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                    print("Landmark features:", len(features))

            cv2.imshow("Hand Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
