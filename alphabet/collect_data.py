import cv2
import mediapipe as mp
import pandas as pd
from pathlib import Path

from shared.hand_detection import extract_landmarks

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Collect only additional G samples
SAMPLES_TO_COLLECT = 25

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = DATASET_DIR / "alphabet_data.csv"

columns = [f"feature_{i}" for i in range(63)] + ["label"]

# Load existing dataset without deleting anything
if CSV_FILE.exists():
    df = pd.read_csv(CSV_FILE)
else:
    df = pd.DataFrame(columns=columns)

# Count existing G samples
existing_g_count = (df["label"] == "G").sum()
new_g_count = 0

message = "Show ASL G and press SPACE to save"
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam could not be opened.")
    exit()

with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
) as hands:

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        hand = None

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

        cv2.putText(
            frame,
            f"New G samples: {new_g_count}/{SAMPLES_TO_COLLECT}",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            message,
            (10, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 255, 255), 2
        )

        cv2.putText(
            frame,
            "SPACE: Save G | ESC: Exit",
            (10, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 2
        )

        cv2.imshow("Collect Additional ASL G Samples", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break

        elif key == 32:  # SPACE key

            if new_g_count >= SAMPLES_TO_COLLECT:
                message = "All 25 new G samples collected!"

            elif hand is None:
                message = "No hand detected! Try again."

            else:
                features = extract_landmarks(hand)

                if features is not None:
                    row = list(features) + ["G"]

                    df.loc[len(df)] = row
                    new_g_count += 1

                    # Save immediately
                    df.to_csv(CSV_FILE, index=False)

                    message = f"G sample {new_g_count} saved!"

                    print(
                        f"New G sample: "
                        f"{new_g_count}/{SAMPLES_TO_COLLECT} saved"
                    )

                else:
                    message = "Landmark extraction failed!"

            if new_g_count >= SAMPLES_TO_COLLECT:
                message = "Completed! Press ESC to exit."

cap.release()
cv2.destroyAllWindows()

print("\nAdditional G collection completed!")
print("New G samples:", new_g_count)
print("Total dataset samples:", len(df))
print("Total G samples:", (df["label"] == "G").sum())
print("Saved:", CSV_FILE)