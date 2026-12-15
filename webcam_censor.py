import cv2

# Load OpenCV's built-in face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Start your Mac's webcam
cap = cv2.VideoCapture(0)

print("Camera started! Press 'q' on the video window to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from camera.")
        break

    # Convert frame to grayscale for faster face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces -> returns coordinates (x, y, width, height)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    # Loop through every detected face and apply Gaussian Blur
    for x, y, w, h in faces:
        face_region = frame[y : y + h, x : x + w]
        blurred_face = cv2.GaussianBlur(face_region, (99, 99), 30)
        frame[y : y + h, x : x + w] = blurred_face

    # Display the live output window
    cv2.imshow('Face Censor - Press Q to Quit', frame)

    # Stop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
