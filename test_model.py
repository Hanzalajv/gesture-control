import os
import json
import numpy as np
import tensorflow as tf

# Try gesture_model_legacy.h5 first, then gesture_model.h5
model_path = 'gesture_model_legacy.h5' if os.path.exists('gesture_model_legacy.h5') else 'gesture_model.h5'
print(f"Loading model from: {model_path}")
model = tf.keras.models.load_model(model_path)
print("Model loaded successfully")
print(f"Input shape: {model.input_shape}")
print(f"Output shape: {model.output_shape}")

# Load labels
with open('label_mapping.json') as f:
    mapping = json.load(f)

print(f"\nLabels: {mapping['idx_to_label']}")

# Test with random input
test_input = np.random.rand(1, 37, 63).astype(np.float32)
prediction = model.predict(test_input, verbose=0)
predicted_class = np.argmax(prediction)
confidence = np.max(prediction)

print(f"\nTest prediction:")
print(f"  Class: {predicted_class} ({mapping['idx_to_label'][str(predicted_class)]})")
print(f"  Confidence: {confidence:.2%}")

# Test with validation dataset if available
if os.path.exists('X_val.npy') and os.path.exists('y_val.npy'):
    X_val = np.load('X_val.npy')
    y_val = np.load('y_val.npy')
    val_preds = model.predict(X_val, verbose=0)
    val_acc = np.mean(np.argmax(val_preds, axis=1) == y_val)
    print(f"\nValidation accuracy on X_val.npy: {val_acc:.2%}")
