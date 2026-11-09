import numpy as np
import json
import os

# Current folder
DATA_DIR = "."

# Load files
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
X_val = np.load(os.path.join(DATA_DIR, "X_val.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_val.npy"))

with open(os.path.join(DATA_DIR, "label_mapping.json")) as f:
    mapping = json.load(f)

print("=== Shapes ===")
print(f"X_train: {X_train.shape}, dtype={X_train.dtype}")
print(f"y_train: {y_train.shape}, dtype={y_train.dtype}")
print(f"X_val: {X_val.shape}, dtype={X_val.dtype}")
print(f"y_val: {y_val.shape}, dtype={y_val.dtype}")

print("\n=== Data Range ===")
print(f"X_train min: {X_train.min():.4f}, max: {X_train.max():.4f}")
print(f"X_val min: {X_val.min():.4f}, max: {X_val.max():.4f}")

print("\n=== Non-Zero Check ===")
non_zero_train = (X_train != 0).sum()
total_train = X_train.size
print(f"X_train non-zero: {non_zero_train}/{total_train} ({100*non_zero_train/total_train:.1f}%)")

non_zero_val = (X_val != 0).sum()
total_val = X_val.size
print(f"X_val non-zero: {non_zero_val}/{total_val} ({100*non_zero_val/total_val:.1f}%)")

print("\n=== Frame Analysis (First 100 Samples) ===")
frames_with_hand = 0
total_frames = 0
for i in range(min(100, X_train.shape[0])):
    for f in range(X_train.shape[1]):
        total_frames += 1
        if (X_train[i][f] != 0).any():
            frames_with_hand += 1
print(f"Frames with hand: {frames_with_hand}/{total_frames} ({100*frames_with_hand/total_frames:.1f}%)")

print("\n=== Labels ===")
print(f"Unique labels in y_train: {sorted(set(y_train))}")
print(f"Unique labels in y_val: {sorted(set(y_val))}")
print(f"Label mapping: {mapping.get('idx_to_label', mapping.get('label_to_idx'))}")

print("\n=== Sample Data ===")
print(f"Sample 0, Frame 0, first 10 values:")
print(X_train[0][0][:10])
print(f"\nSample 0, Frame 10, first 10 values:")
print(X_train[0][10][:10])

# Check how many frames in sample 0 have a hand
print("\n=== Sample 0 Frame-by-Frame ===")
for f in range(37):
    has_hand = (X_train[0][f] != 0).any()
    print(f"  Frame {f}: {'has hand' if has_hand else 'no hand'}")

print("\n=== Verdict ===")
if non_zero_train / total_train > 0.1:
    print("✅ Data looks GOOD — non-zero elements > 10%")
    print("   The files are usable for training.")
else:
    print("❌ Data looks BAD — non-zero elements < 10%")
    print("   The files are mostly zeros. Re-run preprocessing.")