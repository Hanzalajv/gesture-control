import json
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

def load_mouse_model(weights_path="mouse_model_weights.npz", num_classes=8):
    model = models.Sequential([
        layers.Input(shape=(63,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    data = np.load(weights_path)
    model.set_weights([data[f"arr_{i}"] for i in range(len(data.files))])
    return model

def main():
    print(f"TensorFlow version: {tf.__version__}")
    weights_path = "mouse_model_weights.npz"
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"{weights_path} not found!")

    with open("mouse_label_mapping.json", "r") as f:
        mapping = json.load(f)["idx_to_label"]

    print("Building and loading model weights from:", weights_path)
    model = load_mouse_model(weights_path, num_classes=len(mapping))
    print("Model summary:")
    model.summary()

    # Load validation data
    X_val = np.load("X_mouse_val.npy")
    y_val = np.load("y_mouse_val.npy")
    print(f"\nLoaded validation data: X_val shape = {X_val.shape}, y_val shape = {y_val.shape}")

    # Predict
    preds = model.predict(X_val, verbose=0)
    pred_classes = np.argmax(preds, axis=1)
    acc = np.mean(pred_classes == y_val)
    print(f"Validation Accuracy: {acc * 100:.2f}% ({np.sum(pred_classes == y_val)}/{len(y_val)})")

    # Per-class accuracy
    print("\nPer-class performance:")
    for idx, name in mapping.items():
        idx_int = int(idx)
        mask = (y_val == idx_int)
        total_class = np.sum(mask)
        if total_class > 0:
            correct = np.sum(pred_classes[mask] == idx_int)
            print(f"  [{idx_int}] {name:15s}: {correct}/{total_class} ({correct/total_class*100:.1f}%)")

if __name__ == "__main__":
    main()
