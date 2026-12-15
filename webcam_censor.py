import cv2

# Load OpenCV's built-in face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

# Default mode: 'blur' | Options: 'blur', 'pixelate', 'black', 'off'
mode = 'blur'

print("Controls: [B] Blur | [P] Pixelate | [X] Black Bar | [O] Off | [Q] Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    for x, y, w, h in faces:
        face_region = frame[y : y + h, x : x + w]

        if mode == 'blur':
            frame[y : y + h, x : x + w] = cv2.GaussianBlur(face_region, (99, 99), 30)

        elif mode == 'pixelate':
            # Shrink to 10x10 pixels, then scale back up with sharp blocky edges
            small = cv2.resize(face_region, (10, 10), interpolation=cv2.INTER_LINEAR)
            pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
            frame[y : y + h, x : x + w] = pixelated

        elif mode == 'black':
            # Fill face box with solid black (-1 means filled rectangle)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), -1)

    # Display active mode banner in the top-left corner
    cv2.putText(
        frame,
        f"Mode: {mode.upper()} (B/P/X/O | Q to quit)",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
    )

    cv2.imshow('Face Censor - Interactive Modes', frame)

    # Listen for key presses
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('b'):
        mode = 'blur'
    elif key == ord('p'):
        mode = 'pixelate'
    elif key == ord('x'):
        mode = 'black'
    elif key == ord('o'):
        mode = 'off'

cap.release()
cv2.destroyAllWindows()
