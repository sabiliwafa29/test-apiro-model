from ultralytics import YOLO
import cv2

# Load model
model = YOLO("best_yolov11n_v2.pt")  # atau path ke model kamu

# Open webcam
cap = cv2. VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Inference
    results = model(frame)
    
    # Visualize
    annotated_frame = results[0].plot()
    
    # Display
    cv2.imshow("APIRO Object Detection", annotated_frame)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2. destroyAllWindows()