import cv2
import mediapipe as mp
import csv
import os

# --- Setup MediaPipe ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# --- Setup Webcam ---
cap = cv2.VideoCapture(0)

# --- Dataset file ---
dataset_file = "dataset.csv"

# Create the file with headers if it doesn't exist yet
if not os.path.exists(dataset_file):
    with open(dataset_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        # 21 landmarks x 3 values (x, y, z) = 63 columns + 1 label column
        header = [f"{axis}{i}" for i in range(21) for axis in ['x', 'y', 'z']] + ['label']
        writer.writerow(header)

print("SignSpeak Data Collector")
print("========================")
print("Show a sign and press a KEY to save it as that label")
print("Example: press 'a' while showing the ASL letter A")
print("Press ESC to quit\n")

current_label = None
landmark_data = None

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    landmark_data = None  # reset each frame

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks on screen
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract all 21 landmark x, y, z values into a flat list
            landmark_data = []
            for lm in hand_landmarks.landmark:
                landmark_data.extend([lm.x, lm.y, lm.z])

    # Show instructions on screen
    cv2.putText(frame, "Press a key to save sign as that label", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if current_label:
        cv2.putText(frame, f"Last saved: {current_label}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("SignSpeak - Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    # ESC to quit
    if key == 27:
        break

    # If a letter/number key is pressed and we have landmark data — save it
    if key != 255 and landmark_data is not None:
        current_label = chr(key)  # converts key press to character e.g. 'a'
        row = landmark_data + [current_label]

        with open(dataset_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)

        print(f"Saved sample for: '{current_label}'")

cap.release()
cv2.destroyAllWindows()