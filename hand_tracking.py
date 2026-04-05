import cv2
import mediapipe as mp

# --- Setup MediaPipe ---
mp_hands = mp.solutions.hands          # loads the hand tracking model
mp_draw = mp.solutions.drawing_utils   # helps us draw the landmarks on screen

hands = mp_hands.Hands(
    static_image_mode=False,           # False = treat input as video stream (not single images)
    max_num_hands=1,                   # only detect 1 hand for now
    min_detection_confidence=0.7,      # how confident it needs to be to detect a hand (0-1)
    min_tracking_confidence=0.7        # how confident it needs to be to keep tracking it (0-1)
)

# --- Setup Webcam ---
cap = cv2.VideoCapture(0)              # 0 = your default webcam

print("Starting SignSpeak Hand Tracker... Press Q to quit")

# --- Main Loop ---
while True:
    success, frame = cap.read()        # read a frame from the webcam

    if not success:
        print("Could not access webcam")
        break

    # Flip the frame so it acts like a mirror (more natural)
    frame = cv2.flip(frame, 1)

    # Convert frame from BGR (OpenCV default) to RGB (MediaPipe needs RGB)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame and detect hands
    results = hands.process(rgb_frame)

    # If a hand is detected
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw the landmarks and connections on the original frame
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Show the frame in a window called SignSpeak
    cv2.imshow("SignSpeak", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
cap.release()                          # release the webcam
cv2.destroyAllWindows()                # close all windows