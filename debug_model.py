import cv2
import numpy as np
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf

# Load model
MODEL_PATH = "best_float32.tflite"
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter. get_input_details()
output_details = interpreter.get_output_details()

# Capture 1 frame dari webcam
cap = cv2. VideoCapture(0)
ret, frame = cap.read()
cap.release()

if not ret:
    print("❌ Gagal capture frame!")
    exit()

print(f"Frame shape: {frame.shape}")

# Preprocess
input_shape = input_details[0]['shape']
input_h, input_w = input_shape[1], input_shape[2]

img = cv2.resize(frame, (input_w, input_h))
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_normalized = img_rgb.astype(np.float32) / 255.0
img_input = np.expand_dims(img_normalized, axis=0)

# Inference
interpreter.set_tensor(input_details[0]['index'], img_input)
interpreter. invoke()
output = interpreter.get_tensor(output_details[0]['index'])

print(f"Output shape: {output.shape}")
print(f"Output min: {output.min():.4f}, max: {output.max():.4f}")

# Analyze raw output
predictions = output[0]  # Shape: [5, 8400]

print(f"\n📊 RAW OUTPUT ANALYSIS (sebelum transpose):")
print(f"   Row 0 (x_center?) - min: {predictions[0]. min():.4f}, max: {predictions[0].max():.4f}")
print(f"   Row 1 (y_center?) - min: {predictions[1].min():.4f}, max: {predictions[1].max():.4f}")
print(f"   Row 2 (width?)    - min: {predictions[2]. min():.4f}, max: {predictions[2].max():.4f}")
print(f"   Row 3 (height?)   - min: {predictions[3].min():.4f}, max: {predictions[3].max():.4f}")
print(f"   Row 4 (conf?)     - min: {predictions[4].min():.4f}, max: {predictions[4].max():.4f}")

# Check if bbox values are in pixel space (0-640) or normalized (0-1)
if predictions[0].max() > 1.0:
    print("\n✅ Bbox coordinates are in PIXEL SPACE (0-640)")
    scale_factor = 1.0
else:
    print("\n⚠️ Bbox coordinates are NORMALIZED (0-1)")
    scale_factor = input_w  # Will need to multiply by input size

# Transpose untuk analisis per detection
predictions_t = predictions.T  # [8400, 5]

# Confidence scores
confidences = predictions_t[:, 4]

print(f"\n📊 CONFIDENCE ANALYSIS:")
print(f"   Min: {confidences.min():.6f}")
print(f"   Max: {confidences.max():.6f}")
print(f"   Mean: {confidences. mean():.6f}")
print(f"   Std: {confidences.std():.6f}")

# Coba apply sigmoid ke confidence (jika belum di-apply)
confidences_sigmoid = 1 / (1 + np.exp(-confidences))
print(f"\n📊 CONFIDENCE AFTER SIGMOID:")
print(f"   Min: {confidences_sigmoid.min():.6f}")
print(f"   Max: {confidences_sigmoid.max():.6f}")

# Top detections dengan sigmoid
top_indices = np.argsort(confidences_sigmoid)[-10:][::-1]
print(f"\n🎯 TOP 10 DETECTIONS (with sigmoid):")
for i, idx in enumerate(top_indices):
    det = predictions_t[idx]
    conf_raw = det[4]
    conf_sig = 1 / (1 + np.exp(-conf_raw))
    x, y, w, h = det[:4]
    
    # Scale coordinates if normalized
    if scale_factor > 1:
        x_scaled, y_scaled = x * scale_factor, y * scale_factor
        w_scaled, h_scaled = w * scale_factor, h * scale_factor
    else:
        x_scaled, y_scaled, w_scaled, h_scaled = x, y, w, h
    
    print(f"   {i+1}. Raw:{conf_raw:.4f} Sigmoid:{conf_sig:.4f} | x:{x_scaled:.1f} y:{y_scaled:.1f} w:{w_scaled:.1f} h:{h_scaled:.1f}")

# Save frame for reference
cv2.imwrite("debug_frame.jpg", frame)
print(f"\n✅ Debug frame saved!")