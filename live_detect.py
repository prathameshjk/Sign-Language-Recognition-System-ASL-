import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model("asl_model.keras")

# Class labels for 29 classes (A-Z + del, nothing, space)
class_labels = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
    'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R',
    'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
    'del', 'nothing', 'space'
]

# Open webcam
cap = cv2.VideoCapture(0)
print(" Press 'q' to quit.")

# For FPS calculation Frame\s per second
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Define region of interest (ROI)
    x, y, w, h = 100, 100, 200, 200
    roi = frame[y:y+h, x:x+w]

    # Preprocess the ROI
    img = cv2.resize(roi, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict the class
    prediction = model.predict(img, verbose=0)
    class_index = np.argmax(prediction)

    # Label prediction
    label = class_labels[class_index] if class_index < len(class_labels) else "Unknown"

    # Draw rectangle and prediction label
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(frame, f"Prediction: {label}", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # FPS calculation
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    # Display FPS
    cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    # Show the frame
    cv2.imshow("ASL Live Detection", frame)

    # Break the loop on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
