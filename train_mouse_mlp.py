import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from mouse_landmark_utils import (
    GESTURE_CLASSES,
    IDX_TO_LABEL,
    LABEL_TO_IDX,
    NUM_CLASSES,
    build_mouse_mlp,
    normalize_landmarks,
    save_label_mapping,
    save_mouse_model_weights_npz,
)


# ---------------------------------------------------------------------------
# Synthetic Dataset Generator (For Instant Testing & Verification)
# ---------------------------------------------------------------------------
def generate_synthetic_samples(samples_per_class: int = 250) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates realistic synthetic 63-D landmark vectors for the 7 Mode 2 gestures.
    Used for immediate pipeline verification before physical webcam recording.
    """
    print(f"⚡ Generating realistic synthetic dataset ({samples_per_class} samples/class)...")
    X_list = []
    y_list = []

    np.random.seed(42)

    for g in GESTURE_CLASSES:
        gid = g["id"]
        for _ in range(samples_per_class):
            # Base skeleton (21, 3): wrist at (0, 0, 0), middle MCP at (0, 0.5, 0)
            coords = np.zeros((21, 3), dtype=np.float32)
            coords[0] = [0.0, 0.0, 0.0]  # Wrist

            # Palm base landmarks
            coords[5]  = [-0.15, 0.45, 0.0]  # Index MCP
            coords[9]  = [ 0.00, 0.50, 0.0]  # Middle MCP (defines palm size)
            coords[13] = [ 0.15, 0.45, 0.0]  # Ring MCP
            coords[17] = [ 0.25, 0.40, 0.0]  # Pinky MCP

            # Natural finger curled baselines (PIP, DIP, TIP curl downwards)
            def _curled(mcp_idx, pip_idx, dip_idx, tip_idx, x_off):
                coords[pip_idx] = [x_off, 0.42, -0.05]
                coords[dip_idx] = [x_off, 0.35, -0.10]
                coords[tip_idx] = [x_off, 0.28, -0.08]

            def _extended(mcp_idx, pip_idx, dip_idx, tip_idx, x_off):
                coords[pip_idx] = [x_off, 0.65, 0.0]
                coords[dip_idx] = [x_off, 0.80, 0.0]
                coords[tip_idx] = [x_off, 0.95, 0.0]

            # Thumb default curled
            coords[1] = [-0.10, 0.15, 0.0]
            coords[2] = [-0.20, 0.25, 0.0]
            coords[3] = [-0.22, 0.35, 0.0]
            coords[4] = [-0.18, 0.38, 0.0]

            # Setup fingers based on gesture class
            if gid == 0:  # Move Mouse: Index up only
                _extended(5, 6, 7, 8, -0.15)
                _curled(9, 10, 11, 12, 0.0)
                _curled(13, 14, 15, 16, 0.15)
                _curled(17, 18, 19, 20, 0.25)
                coords[4] = [-0.22, 0.30, 0.0]

            elif gid == 1:  # Stop Mouse: Open Palm (all extended)
                _extended(5, 6, 7, 8, -0.18)
                _extended(9, 10, 11, 12, 0.0)
                _extended(13, 14, 15, 16, 0.18)
                _extended(17, 18, 19, 20, 0.30)
                coords[2] = [-0.28, 0.28, 0.0]
                coords[3] = [-0.38, 0.40, 0.0]
                coords[4] = [-0.45, 0.50, 0.0]

            elif gid == 2:  # Left Click: Index-Thumb Pinch
                _curled(9, 10, 11, 12, 0.0)
                _curled(13, 14, 15, 16, 0.15)
                _curled(17, 18, 19, 20, 0.25)
                # Pinch Index tip (8) and Thumb tip (4) together
                pinch_pt = np.array([-0.18, 0.65, 0.0])
                coords[6] = [-0.15, 0.55, 0.0]
                coords[7] = [-0.17, 0.62, 0.0]
                coords[8] = pinch_pt + np.random.normal(0, 0.01, size=3)
                coords[2] = [-0.22, 0.30, 0.0]
                coords[3] = [-0.22, 0.48, 0.0]
                coords[4] = pinch_pt + np.random.normal(0, 0.01, size=3)

            elif gid == 3:  # Right Click: Middle-Thumb Pinch
                _curled(5, 6, 7, 8, -0.15)
                _curled(13, 14, 15, 16, 0.15)
                _curled(17, 18, 19, 20, 0.25)
                # Pinch Middle tip (12) and Thumb tip (4) together
                pinch_pt = np.array([-0.05, 0.65, 0.0])
                coords[10] = [ 0.00, 0.56, 0.0]
                coords[11] = [-0.03, 0.62, 0.0]
                coords[12] = pinch_pt + np.random.normal(0, 0.01, size=3)
                coords[2] = [-0.20, 0.30, 0.0]
                coords[3] = [-0.15, 0.48, 0.0]
                coords[4] = pinch_pt + np.random.normal(0, 0.01, size=3)

            elif gid == 4:  # Scroll: Two fingers up (Index + Middle)
                _extended(5, 6, 7, 8, -0.10)
                _extended(9, 10, 11, 12, 0.05)
                _curled(13, 14, 15, 16, 0.18)
                _curled(17, 18, 19, 20, 0.28)
                coords[4] = [-0.22, 0.30, 0.0]

            elif gid == 5:  # Volume Up: Fist with thumb pointed UP
                _curled(5, 6, 7, 8, -0.15)
                _curled(9, 10, 11, 12, 0.0)
                _curled(13, 14, 15, 16, 0.15)
                _curled(17, 18, 19, 20, 0.25)
                # Thumb pointing up
                coords[1] = [-0.10, 0.20, 0.0]
                coords[2] = [-0.15, 0.35, 0.0]
                coords[3] = [-0.18, 0.55, 0.0]
                coords[4] = [-0.20, 0.75, 0.0]

            elif gid == 6:  # Volume Down: Fist with thumb pointed DOWN
                _curled(5, 6, 7, 8, -0.15)
                _curled(9, 10, 11, 12, 0.0)
                _curled(13, 14, 15, 16, 0.15)
                _curled(17, 18, 19, 20, 0.25)
                # Thumb pointing down
                coords[1] = [-0.10, 0.15, 0.0]
                coords[2] = [-0.18, 0.05, 0.0]
                coords[3] = [-0.22, -0.10, 0.0]
                coords[4] = [-0.25, -0.25, 0.0]

            # Add random natural hand rotation (yaw, pitch, roll) and sensor jitter
            yaw = np.random.uniform(-0.15, 0.15)
            pitch = np.random.uniform(-0.15, 0.15)
            roll = np.random.uniform(-0.15, 0.15)

            # 3D rotation matrices
            Ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
            Rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
            Rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
            R = Rz @ Ry @ Rx
            coords = (coords @ R.T) + np.random.normal(0, 0.012, size=coords.shape).astype(np.float32)

            # Apply standard normalization
            norm_vec = normalize_landmarks(coords)
            X_list.append(norm_vec)
            y_list.append(gid)

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)


# ---------------------------------------------------------------------------
# Training-Only Augmentation (Zero Leakage, Applied Strictly to X_train)
# ---------------------------------------------------------------------------
def augment_training_data(X_train: np.ndarray, y_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies training-only domain-preserving augmentations:
    1. Mirror Augmentation (Left/Right Hand Invariance): flips x coordinate (x = -x).
    2. Small Gaussian Jitter (std=0.015): simulates subtle webcam landmark noise.
    """
    augmented_X = [X_train]
    augmented_y = [y_train]

    # 1. Mirror Augmentation
    X_mirrored = np.zeros_like(X_train)
    for i in range(len(X_train)):
        pts = X_train[i].reshape(21, 3).copy()
        pts[:, 0] = -pts[:, 0]  # Flip x coordinate
        X_mirrored[i] = pts.flatten()

    augmented_X.append(X_mirrored)
    augmented_y.append(y_train)

    # 2. Gaussian Jitter
    noise = np.random.normal(0, 0.015, size=X_train.shape).astype(np.float32)
    X_jittered = X_train + noise
    augmented_X.append(X_jittered)
    augmented_y.append(y_train)

    # Combine & Shuffle
    X_aug = np.vstack(augmented_X)
    y_aug = np.concatenate(augmented_y)

    indices = np.arange(len(X_aug))
    np.random.seed(42)
    np.random.shuffle(indices)

    return X_aug[indices], y_aug[indices]


# ---------------------------------------------------------------------------
# Main Training & Evaluation Pipeline
# ---------------------------------------------------------------------------
def run_trainer(force_synthetic: bool = False, epochs: int = 80, batch_size: int = 32):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "custom_mouse_data")
    eval_dir = os.path.join(base_dir, "evaluation_results")
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    print("\n" + "=" * 75)
    print("   🧠 Mode 2 Local MLP Training & Comprehensive Evaluation Pipeline")
    print("=" * 75)

    # 1. Discover & Load Data Files
    npz_pattern = os.path.join(data_dir, "*_data.npz")
    npz_files = glob.glob(npz_pattern)

    loaded_X: List[np.ndarray] = []
    loaded_y: List[np.ndarray] = []

    if force_synthetic or len(npz_files) == 0:
        if len(npz_files) == 0:
            print(f"⚠️  No user data files (*_data.npz) found in '{data_dir}'.")
            print("   Using high-fidelity synthetic geometric data to bootstrap model training.")
        else:
            print("ℹ️  '--synthetic' flag passed. Using synthetic verification dataset.")

        X_synth, y_synth = generate_synthetic_samples(samples_per_class=300)
        loaded_X.append(X_synth)
        loaded_y.append(y_synth)
        synth_out = os.path.join(data_dir, "synthetic_baseline_data.npz")
        np.savez_compressed(synth_out, X=X_synth, y=y_synth)
        print(f"   Saved baseline dataset to: {synth_out}")
    else:
        print(f"📂 Found {len(npz_files)} contributor data file(s) in '{data_dir}':")
        for fpath in npz_files:
            fname = os.path.basename(fpath)
            try:
                data = np.load(fpath)
                x_sub, y_sub = data["X"], data["y"]
                loaded_X.append(x_sub)
                loaded_y.append(y_sub)
                print(f"   - {fname:<30s}: {len(x_sub)} samples")
            except Exception as e:
                print(f"   ❌ Error loading {fname}: {e}")

    # Combine into monolithic dataset
    X_all = np.vstack(loaded_X).astype(np.float32)
    y_all = np.concatenate(loaded_y).astype(np.int32)

    total_samples = len(X_all)
    print("-" * 75)
    print(f"📊 Combined Dataset: {total_samples} samples, feature shape: {X_all.shape[1:]}")
    print("   Class Distribution:")
    for g in GESTURE_CLASSES:
        cid = g["id"]
        cnt = int(np.sum(y_all == cid))
        pct = (cnt / total_samples) * 100 if total_samples > 0 else 0
        print(f"     [{cid}] {g['name']:<18s}: {cnt:>5d} samples ({pct:.1f}%)")

    # 2. Leakage-Free Stratified 70/15/15 Split
    print("\n✂️  Performing Leakage-Free Stratified Split (70% Train / 15% Val / 15% Test)...")
    X_train_raw, X_temp, y_train_raw, y_temp = train_test_split(
        X_all, y_all, test_size=0.30, stratify=y_all, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    print(f"   Train set:      {X_train_raw.shape[0]:>5d} samples ({X_train_raw.shape[0]/total_samples*100:.1f}%)")
    print(f"   Validation set: {X_val.shape[0]:>5d} samples ({X_val.shape[0]/total_samples*100:.1f}%)")
    print(f"   Unseen Test set:{X_test.shape[0]:>5d} samples ({X_test.shape[0]/total_samples*100:.1f}%)")

    # Save true unseen test set for grading/reporting
    test_x_path = os.path.join(base_dir, "X_mouse_custom_test.npy")
    test_y_path = os.path.join(base_dir, "y_mouse_custom_test.npy")
    np.save(test_x_path, X_test)
    np.save(test_y_path, y_test)
    print(f"   Saved unseen test set to: '{test_x_path}' and '{test_y_path}'")

    # 3. Training-Only Augmentation (Zero Leakage)
    print("\n🔄 Applying Smart Training-Only Augmentation (Mirroring + Gaussian Jitter)...")
    X_train_aug, y_train_aug = augment_training_data(X_train_raw, y_train_raw)
    print(f"   Training set augmented: {len(X_train_raw)} -> {len(X_train_aug)} samples (3x expansion)")

    # 4. Construct & Train MLP
    print("\n🏗️  Constructing Mode 2 MLP Model (TF 2.13 Compatible)...")
    model = build_mouse_mlp(num_classes=NUM_CLASSES)
    model.summary()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=14, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5, verbose=1),
    ]

    print(f"\n🚀 Training on CPU (epochs={epochs}, batch_size={batch_size})...")
    history = model.fit(
        X_train_aug,
        y_train_aug,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # 5. Save Model Weights & Label Mapping
    weights_path = os.path.join(base_dir, "mouse_model_custom_weights.npz")
    mapping_path = os.path.join(base_dir, "mouse_label_mapping_custom.json")
    save_mouse_model_weights_npz(model, weights_path)
    save_label_mapping(mapping_path)
    print(f"\n💾 Saved custom trained weights to: '{weights_path}'")
    print(f"💾 Saved custom label mapping to:   '{mapping_path}'")

    # 6. Strict Evaluation on Unseen Test Set
    print("\n" + "=" * 75)
    print("   🏆 UNSEEN TEST SET EVALUATION (ZERO DATA LEAKAGE)")
    print("=" * 75)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Overall Test Accuracy: {test_acc * 100:.2f}% | Test Loss: {test_loss:.4f}\n")

    test_preds = model.predict(X_test, verbose=0)
    y_pred = np.argmax(test_preds, axis=1)

    target_names = [IDX_TO_LABEL[i] for i in range(NUM_CLASSES)]
    report = classification_report(y_test, y_pred, target_names=target_names, digits=4)
    print(report)

    # 7. Generate & Save High-Resolution Evaluation Artifacts
    print("📊 Generating report-ready evaluation plots...")

    # A. Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(9, 7), dpi=300)
    annot_matrix = np.empty_like(cm, dtype=object)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            annot_matrix[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    sns.heatmap(
        cm_norm,
        annot=annot_matrix,
        fmt="",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        cbar_kws={"label": "Normalized Recall"},
        linewidths=1,
        linecolor="#dddddd",
    )
    plt.title(f"Mode 2 Custom Gesture MLP - Confusion Matrix\n(Unseen Test Accuracy: {test_acc*100:.2f}%)", fontsize=13, fontweight="bold", pad=14)
    plt.xlabel("Predicted Class", fontsize=11, fontweight="bold")
    plt.ylabel("True Class", fontsize=11, fontweight="bold")
    plt.xticks(rotation=25, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    cm_plot_path = os.path.join(eval_dir, "mode2_custom_confusion_matrix.png")
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()
    print(f"   [✓] Saved: {cm_plot_path}")

    # B. Training Curves Plot (Loss & Accuracy)
    epochs_trained = range(1, len(history.history["loss"]) + 1)
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Subplot 1: Accuracy
    ax1.plot(epochs_trained, history.history["accuracy"], label="Train Accuracy", color="#1976D2", lw=2.2)
    ax1.plot(epochs_trained, history.history["val_accuracy"], label="Val Accuracy", color="#388E3C", lw=2.2, ls="--")
    ax1.axvline(best_epoch, color="#D32F2F", ls=":", lw=1.5, label=f"Best Epoch ({best_epoch})")
    ax1.set_title("Training & Validation Accuracy", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Accuracy", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="lower right", frameon=True)
    ax1.set_ylim([max(0.0, min(history.history["accuracy"]) - 0.05), 1.02])

    # Subplot 2: Loss
    ax2.plot(epochs_trained, history.history["loss"], label="Train Loss", color="#D32F2F", lw=2.2)
    ax2.plot(epochs_trained, history.history["val_loss"], label="Val Loss", color="#F57C00", lw=2.2, ls="--")
    ax2.axvline(best_epoch, color="#D32F2F", ls=":", lw=1.5, label=f"Best Epoch ({best_epoch})")
    ax2.set_title("Training & Validation Loss", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Cross-Entropy Loss", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="upper right", frameon=True)

    plt.suptitle("Mode 2 Gesture MLP Optimization Curves (CPU Trained)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    curves_plot_path = os.path.join(eval_dir, "mode2_custom_training_curves.png")
    plt.savefig(curves_plot_path, dpi=300)
    plt.close()
    print(f"   [✓] Saved: {curves_plot_path}")

    print("\n" + "=" * 75)
    print("   🎉 TRAINING & ARTIFACT GENERATION COMPLETED SUCCESSFULLY!")
    print("=" * 75)
    return test_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mode 2 Local MLP Training & Evaluation")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic dataset generation")
    parser.add_argument("--epochs", type=int, default=80, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    args = parser.parse_args()

    run_trainer(force_synthetic=args.synthetic, epochs=args.epochs, batch_size=args.batch_size)
