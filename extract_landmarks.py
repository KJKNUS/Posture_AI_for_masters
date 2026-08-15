"""
Phase 1: Extract MediaPipe Pose Landmarks from Videos
Outputs: data/X.npy  (N, SEQ_LEN, 132)
         data/y.npy  (N,)
         data/label_map.json
"""

import os
import json
import numpy as np
import cv2
import mediapipe as mp
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.abspath(os.path.dirname(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "Blurred")
OUT_DIR    = os.path.join(BASE_DIR, "data")
SEQ_LEN    = 30          # frames per sample
MIN_FRAMES = 10          # skip videos shorter than this
IMG_SIZE   = (256, 256)  # resize for mediapipe

# 6 classes in alphabetical order (same order as folder names)
CLASS_NAMES = [
    "Arm Raise Correct",
    "Arm Raise Incorrect",
    "Knee Extension Correct",
    "Knee Extension Incorrect",
    "Sit To Stand Correct",
    "Sit To Stand Incorrect",
]

os.makedirs(OUT_DIR, exist_ok=True)

# ── MediaPipe setup ──────────────────────────────────────────────────────────
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

base_options = mp_python.BaseOptions(model_asset_path=os.path.join(BASE_DIR, "models", "pose_landmarker.task"))
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False)
pose_proc = vision.PoseLandmarker.create_from_options(options)

N_LANDMARKS = 33
FEATURE_DIM = N_LANDMARKS * 4   # x, y, z, visibility


def extract_sequence(video_path: str) -> np.ndarray | None:
    """
    Read a video and return a (SEQ_LEN, FEATURE_DIM) float32 array,
    or None if the video has too few frames / all frames fail detection.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    # Collect all frames first (fast read)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if len(frames) < MIN_FRAMES:
        return None

    # Uniformly sample SEQ_LEN indices
    indices = np.linspace(0, len(frames) - 1, SEQ_LEN, dtype=int)
    selected = [frames[i] for i in indices]

    sequence = []
    fallback  = np.zeros(FEATURE_DIM, dtype=np.float32)

    for frame in selected:
        img_rgb = cv2.cvtColor(
            cv2.resize(frame, IMG_SIZE), cv2.COLOR_BGR2RGB
        )
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        results = pose_proc.detect(mp_image)
        if results.pose_landmarks:
            lm = results.pose_landmarks[0]
            vec = np.array(
                [[l.x, l.y, l.z, l.visibility] for l in lm],
                dtype=np.float32,
            ).flatten()
        else:
            vec = fallback
        sequence.append(vec)

    sequence = np.array(sequence, dtype=np.float32)  # (SEQ_LEN, 132)

    # If more than half frames have zero vectors, skip
    zero_rows = np.all(sequence == 0, axis=1).sum()
    if zero_rows > SEQ_LEN // 2:
        return None

    # Forward-fill zero frames from previous valid frame
    for i in range(1, SEQ_LEN):
        if np.all(sequence[i] == 0):
            sequence[i] = sequence[i - 1]

    return sequence


# ── Main extraction loop ─────────────────────────────────────────────────────
label_map = {name: idx for idx, name in enumerate(CLASS_NAMES)}
with open(os.path.join(OUT_DIR, "label_map.json"), "w") as f:
    json.dump(label_map, f, indent=2)

X_list, y_list, skipped = [], [], []

for class_name, label_idx in label_map.items():
    folder = os.path.join(DATA_DIR, class_name)
    if not os.path.isdir(folder):
        print(f"[WARN] Folder not found: {folder}")
        continue

    video_files = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))
    ]

    print(f"\n── {class_name} (label {label_idx}) — {len(video_files)} videos ──")
    for vf in tqdm(video_files, desc=class_name[:20]):
        path = os.path.join(folder, vf)
        seq  = extract_sequence(path)
        if seq is None:
            skipped.append(path)
            continue
        X_list.append(seq)
        y_list.append(label_idx)

pose_proc.close()

if not X_list:
    print("[ERROR] No valid samples extracted. Check video paths and mediapipe install.")
    exit(1)

X = np.array(X_list, dtype=np.float32)   # (N, SEQ_LEN, 132)
y = np.array(y_list,  dtype=np.int32)     # (N,)

np.save(os.path.join(OUT_DIR, "X.npy"), X)
np.save(os.path.join(OUT_DIR, "y.npy"), y)

print(f"\n✅ Extraction complete!")
print(f"   Samples : {len(X)}")
print(f"   Shape   : X={X.shape}  y={y.shape}")
print(f"   Skipped : {len(skipped)} videos")
print(f"   Saved   → {OUT_DIR}/X.npy  y.npy  label_map.json")

# Per-class counts
for name, idx in label_map.items():
    count = (y == idx).sum()
    print(f"   [{idx}] {name}: {count} samples")
