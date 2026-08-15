"""
generate_gallery.py
Extracts a middle-frame preview from each training video,
draws the MediaPipe skeleton on it, runs the LSTM model on the
full 30-frame sequence, and saves per-image metadata (joint
weights + model confidence) as a sidecar JSON file.

Run once from inside venv:
    python generate_gallery.py
"""
import os
import json
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from tqdm import tqdm

BASE_DIR   = os.path.abspath(os.path.dirname(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "Blurred")
OUT_DIR    = os.path.join(BASE_DIR, "static", "gallery")
MODEL_PATH = os.path.join(BASE_DIR, "models", "pose_landmarker.task")
IMG_SIZE   = (256, 256)
SEQ_LEN    = 30
FEATURE_DIM = 33 * 4  # x, y, z, visibility per landmark

# Named landmarks for readability
LANDMARK_NAMES = [
    "nose","left_eye_inner","left_eye","left_eye_outer",
    "right_eye_inner","right_eye","right_eye_outer",
    "left_ear","right_ear","mouth_left","mouth_right",
    "left_shoulder","right_shoulder","left_elbow","right_elbow",
    "left_wrist","right_wrist","left_pinky","right_pinky",
    "left_index","right_index","left_thumb","right_thumb",
    "left_hip","right_hip","left_knee","right_knee",
    "left_ankle","right_ankle","left_heel","right_heel",
    "left_foot_index","right_foot_index",
]

# ── MediaPipe pose setup ─────────────────────────────────────────────────────
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False)
pose_proc = vision.PoseLandmarker.create_from_options(options)
mp_drawing = vision.drawing_utils
mp_styles  = vision.drawing_styles
POSE_CONNECTIONS = vision.PoseLandmarksConnections.POSE_LANDMARKS

# ── LSTM model ───────────────────────────────────────────────────────────────
import tensorflow as tf

KERAS_PATH = os.path.join(BASE_DIR, "models", "posture_model.keras")
H5_PATH    = os.path.join(BASE_DIR, "models", "posture_model.h5")
model = None
try:
    model = tf.keras.models.load_model(KERAS_PATH if os.path.exists(KERAS_PATH) else H5_PATH)
    print("LSTM model loaded.")
except Exception as e:
    print(f"Warning: could not load model ({e}). Confidence scores will be skipped.")

with open(os.path.join(BASE_DIR, "data", "label_map.json")) as f:
    label_map = json.load(f)
CLASS_NAMES = [k for k, _ in sorted(label_map.items(), key=lambda x: x[1])]


def detect_landmarks(frame_bgr):
    """Run MediaPipe on a single BGR frame.
    Returns (landmark_vec [132,], detected bool, raw_landmarks list|None)."""
    img_rgb  = cv2.cvtColor(cv2.resize(frame_bgr, IMG_SIZE), cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    results  = pose_proc.detect(mp_image)
    if results.pose_landmarks:
        lm  = results.pose_landmarks[0]
        vec = np.array([[l.x, l.y, l.z, l.visibility] for l in lm],
                       dtype=np.float32).flatten()
        return vec, True, lm
    return np.zeros(FEATURE_DIM, dtype=np.float32), False, None


def draw_skeleton(frame_bgr, landmarks):
    """Draw skeleton + colour-coded joint circles onto frame_bgr in-place."""
    orig_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_drawing.draw_landmarks(
        orig_rgb,
        landmarks,
        POSE_CONNECTIONS,
        landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
    )
    return cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)


def process_video(video_path, out_img_path, out_json_path):
    """Process one video: save annotated middle frame + metadata JSON."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 5:
        cap.release()
        return False

    # Read ALL frames (need SEQ_LEN for model)
    frames = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(f)
    cap.release()

    if len(frames) < 5:
        return False

    # Sample SEQ_LEN frames uniformly
    indices  = np.linspace(0, len(frames) - 1, SEQ_LEN, dtype=int)
    selected = [frames[i] for i in indices]

    # Run MediaPipe on each sampled frame
    sequence     = []
    middle_lm    = None
    middle_frame = None
    mid_idx      = SEQ_LEN // 2

    for i, frame in enumerate(selected):
        vec, detected, lm = detect_landmarks(frame)
        sequence.append(vec)
        if i == mid_idx:
            middle_lm    = lm
            middle_frame = cv2.resize(frame.copy(), IMG_SIZE)

    # Draw skeleton on middle frame
    if middle_frame is None:
        middle_frame = cv2.resize(frames[len(frames) // 2], IMG_SIZE)

    if middle_lm:
        annotated = draw_skeleton(middle_frame, middle_lm)
        # Extract per-joint visibility weights for the middle frame
        joint_weights = [
            {"name": LANDMARK_NAMES[j], "visibility": float(lm_pt.visibility)}
            for j, lm_pt in enumerate(middle_lm)
        ]
    else:
        annotated     = middle_frame
        joint_weights = [
            {"name": LANDMARK_NAMES[j], "visibility": 0.0}
            for j in range(33)
        ]

    # Save annotated image
    cv2.imwrite(out_img_path, annotated)

    # Run LSTM model
    model_result = {}
    if model is not None:
        seq = np.array(sequence, dtype=np.float32)[np.newaxis, ...]  # (1,30,132)
        probs    = model.predict(seq, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        model_result = {
            "predicted_label": CLASS_NAMES[pred_idx],
            "confidence":      float(probs[pred_idx]),
            "is_correct":      "Correct" in CLASS_NAMES[pred_idx],
            "all_probs":       {name: float(p) for name, p in zip(CLASS_NAMES, probs)},
        }

    # Save sidecar JSON
    meta = {
        "joint_weights": joint_weights,
        "model":         model_result,
    }
    with open(out_json_path, "w") as f:
        json.dump(meta, f)

    return True


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    classes = sorted(
        d for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
    )

    total_processed = 0
    for cls in classes:
        class_in_dir  = os.path.join(DATA_DIR, cls)
        class_out_dir = os.path.join(OUT_DIR, cls)
        os.makedirs(class_out_dir, exist_ok=True)

        videos = [
            f for f in os.listdir(class_in_dir)
            if f.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))
        ]

        print(f"\n── {cls} ({len(videos)} videos) ──")
        for video in tqdm(videos, desc=cls[:24]):
            base_name     = os.path.splitext(video)[0]
            out_img_path  = os.path.join(class_out_dir, f"{base_name}.jpg")
            out_json_path = os.path.join(class_out_dir, f"{base_name}.json")

            if os.path.exists(out_img_path) and os.path.exists(out_json_path):
                continue  # already done — skip

            in_path = os.path.join(class_in_dir, video)
            if process_video(in_path, out_img_path, out_json_path):
                total_processed += 1

    print(f"\n✅  Gallery generation complete! {total_processed} samples processed.")


if __name__ == "__main__":
    main()
