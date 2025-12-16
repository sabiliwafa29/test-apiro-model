import cv2
import numpy as np
import os
import time

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf

# ============================================
# Configuration
# ============================================
MODEL_PATH = "best_float32_320_v2.tflite"
CONFIDENCE_THRESHOLD = 0.65  # Turunkan dulu untuk testing
IOU_THRESHOLD = 0.45
CLASS_NAMES = ["robot_apiro"]
COLORS = [(0, 255, 0)]

# ============================================
# Load Model
# ============================================
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter. get_input_details()
output_details = interpreter.get_output_details()

input_shape = input_details[0]['shape']
input_h, input_w = input_shape[1], input_shape[2]

print(f"✅ Model loaded!  Input: {input_w}x{input_h}")

# ============================================
# Functions
# ============================================
def preprocess(frame):
    img = cv2.resize(frame, (input_w, input_h))
    img = cv2. cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    return np.expand_dims(img, axis=0)

def postprocess(output, orig_shape, conf_threshold=0.25):
    boxes, scores, class_ids = [], [], []
    orig_h, orig_w = orig_shape[:2]
    
    # [1, 5, 8400] -> [8400, 5]
    predictions = output[0].T
    
    for det in predictions:
        x_center, y_center, w, h, conf = det
        
        if conf > conf_threshold:
            # ⭐ KEY FIX: Coordinates are NORMALIZED (0-1)
            # Scale directly to original frame size
            x1 = int((x_center - w/2) * orig_w)
            y1 = int((y_center - h/2) * orig_h)
            x2 = int((x_center + w/2) * orig_w)
            y2 = int((y_center + h/2) * orig_h)
            
            # Clamp to frame boundaries
            x1 = max(0, min(x1, orig_w))
            y1 = max(0, min(y1, orig_h))
            x2 = max(0, min(x2, orig_w))
            y2 = max(0, min(y2, orig_h))
            
            # Skip invalid boxes
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(float(conf))
                class_ids.append(0)
    
    # NMS
    if len(boxes) > 0:
        indices = cv2.dnn.NMSBoxes(boxes, scores, conf_threshold, IOU_THRESHOLD)
        if len(indices) > 0:
            indices = indices.flatten()
            return (
                [[boxes[i][0], boxes[i][1], boxes[i][0]+boxes[i][2], boxes[i][1]+boxes[i][3]] for i in indices],
                [scores[i] for i in indices],
                [class_ids[i] for i in indices]
            )
    
    return [], [], []

def draw_detections(frame, boxes, scores, class_ids):
    for box, score, class_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = [int(v) for v in box]
        
        # Draw thick green box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        
        # Label
        label = f"{CLASS_NAMES[0]}: {score:.2f}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, y1 - lh - 10), (x1 + lw + 10, y1), (0, 255, 0), -1)
        cv2.putText(frame, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Debug: print coordinates
        print(f"📦 Box: ({x1}, {y1}) -> ({x2}, {y2}), conf: {score:.3f}")
    
    return frame

# ============================================
# Main Loop
# ============================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Webcam error!")
    exit()

print(f"✅ Webcam ready!  Threshold: {CONFIDENCE_THRESHOLD}")
print("   Press 'q' to quit, '+'/'-' adjust threshold, 's' to save frame")

prev_time = time.time()
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # Inference
    img_input = preprocess(frame)
    interpreter.set_tensor(input_details[0]['index'], img_input)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    
    # Post-process
    boxes, scores, class_ids = postprocess(output, frame.shape, CONFIDENCE_THRESHOLD)
    
    # Draw
    frame = draw_detections(frame, boxes, scores, class_ids)
    
    # FPS
    fps = 1 / (time.time() - prev_time)
    prev_time = time.time()
    
    # Info overlay
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Threshold: {CONFIDENCE_THRESHOLD:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Detections: {len(boxes)}", (10, 90), cv2. FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    cv2.imshow("APIRO Detection - TFLite", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('+') or key == ord('='):
        CONFIDENCE_THRESHOLD = min(0.95, CONFIDENCE_THRESHOLD + 0.05)
        print(f"Threshold: {CONFIDENCE_THRESHOLD:.2f}")
    elif key == ord('-'):
        CONFIDENCE_THRESHOLD = max(0.01, CONFIDENCE_THRESHOLD - 0.05)
        print(f"Threshold: {CONFIDENCE_THRESHOLD:.2f}")
    elif key == ord('s'):
        cv2.imwrite(f"capture_{frame_count}.jpg", frame)
        print(f"✅ Saved capture_{frame_count}.jpg")

cap.release()
cv2. destroyAllWindows()