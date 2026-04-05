import cv2
import mediapipe as mp
import numpy as np
import pickle

# --- Load the trained model ---
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

print("Model loaded!")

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

print("SignSpeak is running... Press ESC to quit")

# --- For building words ---
current_letter = ""
word = ""
last_letter = ""
stable_count = 0          # counts how many frames the same letter has been held
STABLE_THRESHOLD = 20     # letter must be held for 20 frames before it's added to word

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    prediction = ""

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract landmark data
            landmark_data = []
            for lm in hand_landmarks.landmark:
                landmark_data.extend([lm.x, lm.y, lm.z])

            # Feed into model and predict
            input_data = np.array(landmark_data).reshape(1, -1)  # model expects 2D array
            prediction = model.predict(input_data)[0]            # get the predicted label

            # --- Word building logic ---
            if prediction == last_letter:
                stable_count += 1
            else:
                stable_count = 0  # reset if sign changed

            # If same letter held long enough, add to word
            if stable_count == STABLE_THRESHOLD:
                word += prediction
                print(f"Added '{prediction}' → Word so far: '{word}'")

            last_letter = prediction

    # --- Display on screen ---
    # Show predicted letter
    cv2.putText(frame, f"Sign: {prediction}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    # Show built word
    cv2.putText(frame, f"Word: {word}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)

    # Instructions
    cv2.putText(frame, "SPACE = clear word | ESC = quit", (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow("SignSpeak", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:       # ESC to quit
        break
    elif key == 32:     # SPACE to clear word
        word = ""
        print("Word cleared!")

cap.release()
cv2.destroyAllWindows()