"""
Phase 3: Flask Web App for Real-time Posture Detection
Serves the web UI and provides inference endpoints.
Integrates with SQLite backend.
"""

import os
import json
import base64
import threading
from datetime import datetime, timezone
import numpy as np
import cv2
import mediapipe as mp
import tensorflow as tf
from flask import Flask, render_template, request, jsonify, send_from_directory

from database import db, Patient, Session, PredictionResult, TrainingRun, TrainingSample

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.abspath(os.path.dirname(__file__))

def ensure_setup():
    import sys
    import subprocess
    import shutil
    import urllib.request

    print("==========================================")
    print("         PostureAI Startup Setup          ")
    print("==========================================")

    # 1. Ensure required directories exist
    os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "data"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "static", "gallery"), exist_ok=True)

    # 2. Copy label map if data/label_map.json exists but models/label_map.json is missing
    src_label = os.path.join(BASE_DIR, "data", "label_map.json")
    dst_label = os.path.join(BASE_DIR, "models", "label_map.json")
    if os.path.exists(src_label) and not os.path.exists(dst_label):
        print("📋 Copying label map to models directory...")
        shutil.copy(src_label, dst_label)

    # 3. Download MediaPipe pose landmarker model if missing
    task_path = os.path.join(BASE_DIR, "models", "pose_landmarker.task")
    if not os.path.exists(task_path):
        print("🌐 Downloading MediaPipe pose landmarker model...")
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        try:
            urllib.request.urlretrieve(url, task_path)
            print("✅ MediaPipe model downloaded.")
        except Exception as e:
            print(f"❌ Error downloading MediaPipe model: {e}")
            sys.exit(1)

    # 4. Check landmarks dataset / raw video extraction
    x_path = os.path.join(BASE_DIR, "data", "X.npy")
    blurred_dir = os.path.join(BASE_DIR, "Blurred")
    if not os.path.exists(x_path):
        if os.path.exists(blurred_dir) and os.path.isdir(blurred_dir):
            print("📊 Extracting MediaPipe landmarks from Blurred video dataset...")
            try:
                subprocess.run([sys.executable, os.path.join(BASE_DIR, "extract_landmarks.py")], check=True)
                print("✅ Landmark extraction complete.")
            except Exception as e:
                print(f"❌ Error during landmark extraction: {e}")
                sys.exit(1)
        else:
            print("⚠️ Warning: data/X.npy and Blurred/ folder not found. Cannot extract landmarks.")

    # 5. Train initial model if missing
    model_path_keras = os.path.join(BASE_DIR, "models", "posture_model.keras")
    model_path_h5 = os.path.join(BASE_DIR, "models", "posture_model.h5")
    if not os.path.exists(model_path_keras) and not os.path.exists(model_path_h5):
        if os.path.exists(x_path):
            print("🧠 Training initial posture classification model...")
            try:
                subprocess.run([sys.executable, os.path.join(BASE_DIR, "train_model.py")], check=True)
                print("✅ Initial model training complete.")
            except Exception as e:
                print(f"❌ Error during model training: {e}")
                sys.exit(1)
        else:
            print("⚠️ Cannot train initial model without data/X.npy.")

    print("==========================================")

# Run the setup checks
ensure_setup()

MODEL_PATH = os.path.join(BASE_DIR, "models", "posture_model.keras")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, "models", "posture_model.h5")
LABEL_MAP_PATH = os.path.join(BASE_DIR, "models", "label_map.json")
if not os.path.exists(LABEL_MAP_PATH):
    LABEL_MAP_PATH = os.path.join(BASE_DIR, "data", "label_map.json") # fallback

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB max upload
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{os.path.join(BASE_DIR, 'posture_rehab.db')}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)

with app.app_context():
    db.create_all()

# ── Load model & label map ────────────────────────────────────────────────────
print("Loading model...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded.")
except Exception as e:
    print(f"Warning: Could not load model: {e}")
    model = None

try:
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    CLASS_NAMES = [k for k, _ in sorted(label_map.items(), key=lambda x: x[1])]
    NUM_CLASSES  = len(CLASS_NAMES)
except Exception as e:
    print(f"Warning: Could not load label map: {e}")
    CLASS_NAMES = []
    NUM_CLASSES = 0

# ── MediaPipe setup ───────────────────────────────────────────────────────────
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

mp_drawing = vision.drawing_utils
mp_styles  = vision.drawing_styles
POSE_CONNECTIONS = vision.PoseLandmarksConnections.POSE_LANDMARKS

base_options = mp_python.BaseOptions(model_asset_path=os.path.join(BASE_DIR, "models", "pose_landmarker.task"))
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False)

_pose_lock = threading.Lock()
_pose_proc = vision.PoseLandmarker.create_from_options(options)

SEQ_LEN     = 30
FEATURE_DIM = 33 * 4
IMG_SIZE    = (256, 256)

# A softmax classifier always selects one of its trained classes.  These
# thresholds avoid presenting a weak or ambiguous match as a valid exercise.
MIN_CLASS_CONFIDENCE = 0.55
MIN_EXERCISE_CONFIDENCE = 0.70
MIN_CLASS_MARGIN = 0.12


def movement_matches_exercise(sequence: np.ndarray, exercise: str) -> tuple[bool, str]:
    """Validate that the landmark motion resembles the detected exercise.

    The classifier is closed-set, so this independent motion check prevents a
    confident class label from validating an unrelated/static movement.
    """
    landmarks = sequence.reshape(-1, 33, 4)
    visible = landmarks[:, :, 3] >= 0.35

    def mean_joint(indices: tuple[int, ...]) -> np.ndarray | None:
        values = []
        for frame, frame_visible in zip(landmarks, visible):
            available = [frame[index, :2] for index in indices if frame_visible[index]]
            if available:
                values.append(np.mean(available, axis=0))
        return np.array(values) if len(values) >= SEQ_LEN // 2 else None

    shoulders = mean_joint((11, 12))
    hips = mean_joint((23, 24))
    knees = mean_joint((25, 26))
    ankles = mean_joint((27, 28))
    wrists = mean_joint((15, 16))

    if exercise == "Arm Raise":
        if shoulders is None or wrists is None:
            return False, "Arms and shoulders are not visible enough to validate an arm raise."
        raised_above_shoulders = np.min(wrists[:, 1]) < np.mean(shoulders[:, 1]) - 0.05
        wrist_travel = np.ptp(wrists[:, 1]) >= 0.08
        if raised_above_shoulders and wrist_travel:
            return True, "Arm-raise motion pattern detected."
        return False, "No clear arm-raise motion was detected; raise the arms above shoulder level."

    if exercise == "Knee Extension":
        if knees is None or ankles is None:
            return False, "Knees and ankles are not visible enough to validate a knee extension."
        ankle_travel = np.max(np.linalg.norm(ankles - ankles[0], axis=1)) >= 0.06
        if ankle_travel:
            return True, "Knee-extension leg motion detected."
        return False, "No clear knee-extension motion was detected; keep the knees and ankles visible."

    if exercise == "Sit To Stand":
        if hips is None or knees is None:
            return False, "Hips and knees are not visible enough to validate sit-to-stand."
        hip_vertical_travel = np.ptp(hips[:, 1]) >= 0.07
        if hip_vertical_travel:
            return True, "Sit-to-stand hip movement detected."
        return False, "No clear sit-to-stand motion was detected; complete a full standing movement."

    return False, "The detected movement is not one of the supported exercises."

# ── Sliding window buffer for live webcam ────────────────────────────────────
frame_buffer: list[np.ndarray] = []

def extract_landmarks_from_frame(frame_bgr: np.ndarray):
    """Run MediaPipe on a single BGR frame. Returns (landmark_vec, annotated_frame)."""
    img_rgb = cv2.cvtColor(cv2.resize(frame_bgr, IMG_SIZE), cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    with _pose_lock:
        results = _pose_proc.detect(mp_image)

    # Draw skeleton on original frame
    annotated = frame_bgr.copy()
    detected  = False
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)

    if results.pose_landmarks:
        detected = True
        lm  = results.pose_landmarks[0]
        vec = np.array([[l.x, l.y, l.z, l.visibility] for l in lm],
                       dtype=np.float32).flatten()
        # Draw on original-size frame
        orig_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        
        
        mp_drawing.draw_landmarks(
            orig_rgb,
            lm,
            POSE_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
        )
        annotated = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)

    return vec, annotated, detected

def get_coaching_feedback(exercise: str, is_correct: bool) -> str:
    """Generate dynamic exercise coaching advice based on exercise and form quality."""
    ex_lower = exercise.lower()
    if "arm raise" in ex_lower:
        return ("Great arm raise execution! Shoulders and posture remain well-aligned."
                if is_correct else
                "Check arm elevation height and maintain a steady shoulder position without shrugging.")
    elif "knee extension" in ex_lower:
        return ("Great knee extension stability! Full leg extension achieved smoothly."
                if is_correct else
                "Focus on controlled leg movement — ensure knee extends fully without jerking hips.")
    elif "sit to stand" in ex_lower:
        return ("Good sit-to-stand posture! Balanced weight distribution and straight back."
                if is_correct else
                "Ensure core remains engaged and keep knees tracking over toes when standing up.")
    return ("Good movement posture and alignment."
            if is_correct else
            "Form deviation detected. Maintain controlled motion and steady posture.")

def run_inference(sequence: np.ndarray):
    """Run the LSTM model on a (SEQ_LEN, FEATURE_DIM) sequence with two-stage exercise detection & form gauging."""
    if model is None:
        return {
            "label": "Model Not Loaded",
            "label_idx": 0,
            "confidence": 0.0,
            "is_correct": False,
            "probs": [],
            "class_names": CLASS_NAMES,
            "detected_exercise": "Unknown",
            "exercise_confidence": 0.0,
            "posture_score": 0.0,
            "posture_status": "Unknown",
            "feedback": "Model is not loaded.",
            "exercise_breakdown": [],
            "is_valid_exercise": False,
            "validity_status": "Not valid / unavailable",
            "validity_reason": "The posture model is not loaded.",
        }
        
    inp = sequence[np.newaxis, ...]  # (1, 30, 132)
    probs = model.predict(inp, verbose=0)[0]
    pred_idx  = int(np.argmax(probs))
    pred_name = CLASS_NAMES[pred_idx] if CLASS_NAMES else "Unknown"
    confidence = float(probs[pred_idx])
    sorted_probs = np.sort(probs)
    class_margin = float(sorted_probs[-1] - sorted_probs[-2]) if len(sorted_probs) > 1 else confidence

    # ── Stage 1: Exercise Detection Aggregation ─────────────────────────────
    exercise_groups = {}
    for idx, name in enumerate(CLASS_NAMES):
        p = float(probs[idx])
        base_name = name.replace(" Correct", "").replace(" Incorrect", "").strip()
        exercise_groups[base_name] = exercise_groups.get(base_name, 0.0) + p

    # Identify top detected exercise
    detected_exercise = max(exercise_groups.keys(), key=lambda k: exercise_groups[k]) if exercise_groups else "Unknown"
    exercise_confidence = float(exercise_groups.get(detected_exercise, 0.0))

    has_confident_match = (
        confidence >= MIN_CLASS_CONFIDENCE
        and exercise_confidence >= MIN_EXERCISE_CONFIDENCE
        and class_margin >= MIN_CLASS_MARGIN
    )
    motion_matches, motion_reason = movement_matches_exercise(sequence, detected_exercise)
    is_valid_exercise = has_confident_match and motion_matches
    if is_valid_exercise:
        validity_status = "Valid exercise match"
        validity_reason = "Movement matches a supported exercise with sufficient confidence."
    elif not motion_matches:
        validity_status = "Not valid / unsupported"
        validity_reason = motion_reason
    else:
        validity_status = "Uncertain"
        validity_reason = (
            "The movement resembles a supported exercise, but the model cannot reliably judge its form. "
            "Try again with your full body visible and complete one clear repetition."
        )

    # ── Stage 2: Posture Quality Gauge ──────────────────────────────────────
    correct_idx = CLASS_NAMES.index(f"{detected_exercise} Correct") if f"{detected_exercise} Correct" in CLASS_NAMES else -1
    incorrect_idx = CLASS_NAMES.index(f"{detected_exercise} Incorrect") if f"{detected_exercise} Incorrect" in CLASS_NAMES else -1

    prob_correct = float(probs[correct_idx]) if correct_idx != -1 else 0.0
    prob_incorrect = float(probs[incorrect_idx]) if incorrect_idx != -1 else 0.0

    total_ex_prob = prob_correct + prob_incorrect
    if total_ex_prob > 0:
        posture_score = prob_correct / total_ex_prob
    else:
        posture_score = 0.5

    is_correct = is_valid_exercise and prob_correct >= prob_incorrect
    posture_status = "Correct" if is_correct else "Incorrect"
    if not is_valid_exercise:
        posture_status = "Uncertain" if motion_matches else "Not valid"

    # Feedback guidance
    feedback = validity_reason if not is_valid_exercise else get_coaching_feedback(detected_exercise, is_correct)

    # Exercise Breakdown
    exercise_breakdown = [
        {"name": k, "confidence": float(v)}
        for k, v in sorted(exercise_groups.items(), key=lambda x: x[1], reverse=True)
    ]

    return {
        "label":               pred_name,
        "label_idx":           pred_idx,
        "confidence":          confidence,
        "is_correct":          is_correct,
        "probs":               [float(p) for p in probs],
        "class_names":         CLASS_NAMES,
        "detected_exercise":   detected_exercise,
        "exercise_confidence": exercise_confidence,
        "posture_score":       float(posture_score),
        "posture_status":      posture_status,
        "feedback":            feedback,
        "exercise_breakdown":  exercise_breakdown,
        "is_valid_exercise":   is_valid_exercise,
        "is_uncertain":        motion_matches and not is_valid_exercise,
        "validity_status":     validity_status,
        "validity_reason":     validity_reason,
    }

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", class_names=CLASS_NAMES)

@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(os.path.join(BASE_DIR, "static"), filename)

@app.route("/models/<path:filename>")
def model_files(filename):
    return send_from_directory(os.path.join(BASE_DIR, "models"), filename)

@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    global frame_buffer

    data = request.get_json(force=True)
    img_b64 = data.get("frame", "")
    if not img_b64:
        return jsonify({"error": "No frame data"}), 400

    img_bytes = base64.b64decode(img_b64.split(",")[-1])
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Invalid frame"}), 400

    vec, annotated, detected = extract_landmarks_from_frame(frame)

    frame_buffer.append(vec)
    if len(frame_buffer) > SEQ_LEN:
        frame_buffer.pop(0)

    result = {"detected": detected, "buffer_size": len(frame_buffer)}

    if len(frame_buffer) == SEQ_LEN:
        seq = np.array(frame_buffer, dtype=np.float32)
        result.update(run_inference(seq))

    _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    result["annotated_frame"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

    return jsonify(result)

@app.route("/predict_video", methods=["POST"])
def predict_video():
    if "video" not in request.files:
        return jsonify({"error": "No video file"}), 400

    video_file = request.files["video"]
    tmp_path   = f"/tmp/posture_upload_{os.getpid()}.mp4"
    video_file.save(tmp_path)

    try:
        cap = cv2.VideoCapture(tmp_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        if len(frames) < 10:
            return jsonify({"error": "Video too short (< 10 frames)"}), 400

        indices  = np.linspace(0, len(frames) - 1, SEQ_LEN, dtype=int)
        selected = [frames[i] for i in indices]

        sequence       = []
        annotated_b64s = []
        detected_flags = []

        for frame in selected:
            vec, annotated, detected = extract_landmarks_from_frame(frame)
            sequence.append(vec)
            detected_flags.append(detected)
            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
            annotated_b64s.append("data:image/jpeg;base64," + base64.b64encode(buf).decode())

        seq    = np.array(sequence, dtype=np.float32)
        result = run_inference(seq)
        result["frame_count"]   = len(frames)
        result["detected_rate"] = sum(detected_flags) / len(detected_flags)
        result["frames"]        = annotated_b64s

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return jsonify(result)

@app.route("/reset_buffer", methods=["POST"])
def reset_buffer():
    global frame_buffer
    frame_buffer = []
    return jsonify({"status": "buffer reset"})

# ── API Routes (Database) ────────────────────────────────────────────────────
@app.route("/api/gallery", methods=["GET"])
def api_gallery():
    gallery_dir = os.path.join(BASE_DIR, "static", "gallery")
    if not os.path.exists(gallery_dir):
        return jsonify({"classes": []})

    gallery = []
    for cls in sorted(os.listdir(gallery_dir)):
        cls_dir = os.path.join(gallery_dir, cls)
        if not os.path.isdir(cls_dir):
            continue

        images = []
        for f in sorted(os.listdir(cls_dir)):
            if not f.endswith(".jpg"):
                continue
            base     = os.path.splitext(f)[0]
            img_url  = f"/static/gallery/{cls}/{f}"
            meta_url = f"/api/gallery/meta/{cls}/{base}"

            # Try to inline basic model confidence so the UI can render badges immediately
            json_path = os.path.join(cls_dir, f"{base}.json")
            inline = {}
            if os.path.exists(json_path):
                try:
                    with open(json_path) as jf:
                        d = json.load(jf)
                    inline = d.get("model", {})
                except Exception:
                    pass

            images.append({
                "img_url":  img_url,
                "meta_url": meta_url,
                "name":     base,
                "model":    inline,
            })

        gallery.append({"class_name": cls, "images": images})

    return jsonify({"classes": gallery})


@app.route("/api/gallery/meta/<path:class_name>/<base_name>", methods=["GET"])
def api_gallery_meta(class_name, base_name):
    json_path = os.path.join(BASE_DIR, "static", "gallery", class_name, f"{base_name}.json")
    if not os.path.exists(json_path):
        return jsonify({"error": "Metadata not found"}), 404
    with open(json_path) as f:
        return jsonify(json.load(f))


@app.route("/api/patients", methods=["GET", "POST"])
def api_patients():
    if request.method == "POST":
        data = request.json
        p = Patient(name=data.get("name", "Anonymous"))
        db.session.add(p)
        db.session.commit()
        return jsonify({"patient": p.to_dict()})
    else:
        patients = Patient.query.order_by(Patient.name).all()
        return jsonify({"patients": [p.to_dict() for p in patients]})

@app.route("/api/sessions", methods=["POST"])
def start_session():
    data = request.json
    s = Session(
        patient_id=data.get("patient_id"),
        mode=data.get("mode", "webcam"),
        exercise_type=data.get("exercise_type", "Unknown")
    )
    db.session.add(s)
    db.session.commit()
    return jsonify({"session": s.to_dict()})

@app.route("/api/sessions/<int:session_id>", methods=["PUT"])
def end_session(session_id):
    s = Session.query.get_or_404(session_id)
    data = request.json
    s.ended_at = datetime.now(timezone.utc)
    s.overall_label = data.get("overall_label")
    s.overall_confidence = data.get("overall_confidence")
    s.overall_is_correct = data.get("overall_is_correct")
    db.session.commit()
    return jsonify({"session": s.to_dict()})

@app.route("/api/results", methods=["POST"])
def save_result():
    data = request.json
    r = PredictionResult(
        session_id=data["session_id"],
        predicted_label=data.get("predicted_label") or data.get("label", "Unknown"),
        confidence=data["confidence"],
        is_correct=data["is_correct"],
        probabilities_json=data.get("probabilities_json", "{}")
    )
    db.session.add(r)
    
    s = Session.query.get(data["session_id"])
    if s and s.exercise_type == "Unknown":
        if data.get("detected_exercise"):
            s.exercise_type = data["detected_exercise"]
        elif data.get("predicted_label"):
            s.exercise_type = data["predicted_label"].replace(" Correct", "").replace(" Incorrect", "")
    
    db.session.commit()
    return jsonify({"status": "ok"})

@app.route("/api/history", methods=["GET"])
def get_history():
    limit = request.args.get("limit", 20, type=int)
    sessions = Session.query.order_by(Session.started_at.desc()).limit(limit).all()
    return jsonify({"sessions": [s.to_dict() for s in sessions]})

@app.route("/api/stats", methods=["GET"])
def get_stats():
    total_sessions = Session.query.count()
    correct_sessions = Session.query.filter_by(overall_is_correct=True).count()
    total_predictions = PredictionResult.query.count()
    live_samples = TrainingSample.query.filter_by(source="live").count()
    
    correct_rate = 0.0
    completed_sessions = Session.query.filter(Session.overall_is_correct != None).count()
    if completed_sessions > 0:
        correct_rate = correct_sessions / completed_sessions
        
    return jsonify({
        "total_sessions": total_sessions,
        "correct_rate": correct_rate,
        "total_predictions": total_predictions,
        "live_samples": live_samples
    })

# ── Retraining API ───────────────────────────────────────────────────────────
retrain_thread = None

@app.route("/api/collect_sample", methods=["POST"])
def collect_sample():
    global frame_buffer
    if len(frame_buffer) < SEQ_LEN:
        return jsonify({"error": "Buffer not full enough to collect sample."}), 400
        
    data = request.json
    label = data.get("label") # 'Correct' or 'Incorrect'
    
    if not label:
        return jsonify({"error": "Label must be provided."}), 400
        
    # Infer the exercise type from the last prediction if possible
    exercise_type = "Unknown"
    # Try to guess based on current prediction, or just let user define it later
    # For now, we take the last predicted label's exercise part if available
    
    seq = np.array(frame_buffer, dtype=np.float32)
    pred_res = run_inference(seq)
    predicted_full_label = pred_res.get("label", "")
    
    if "Unknown" not in predicted_full_label and "Model Not Loaded" not in predicted_full_label:
        exercise_type = predicted_full_label.replace(" Correct", "").replace(" Incorrect", "")
    else:
        # Fallback if model doesn't exist
        return jsonify({"error": "Model needs to predict an exercise class first to know what this is."}), 400
    
    full_label = f"{exercise_type} {label}"
    label_idx = CLASS_NAMES.index(full_label) if full_label in CLASS_NAMES else -1
    
    if label_idx == -1:
        return jsonify({"error": f"Invalid label combination: {full_label}"}), 400

    # Save to disk
    samples_dir = os.path.join(BASE_DIR, "data", "live_samples")
    os.makedirs(samples_dir, exist_ok=True)
    filename = f"sample_{datetime.now().strftime('%Y%md_%H%M%S')}.npy"
    filepath = os.path.join(samples_dir, filename)
    np.save(filepath, seq)
    
    # Save to DB
    ts = TrainingSample(
        exercise_type=exercise_type,
        label=full_label,
        label_idx=label_idx,
        landmarks_path=filepath,
        source="live"
    )
    db.session.add(ts)
    db.session.commit()
    
    total = TrainingSample.query.filter_by(source="live").count()
    return jsonify({"status": "saved", "label": full_label, "total_live_samples": total})

@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    global retrain_thread
    if retrain_thread and retrain_thread.is_alive():
        return jsonify({"error": "Retraining is already in progress."}), 400
        
    def _run_retraining(app_ctx):
        with app_ctx:
            import train_model
            run_id = train_model.start_retraining()
            # Reload model globally
            global model
            try:
                model = tf.keras.models.load_model(MODEL_PATH)
                print("Reloaded retrained model.")
            except Exception as e:
                print(f"Error reloading model: {e}")
                
    ctx = app.app_context()
    retrain_thread = threading.Thread(target=_run_retraining, args=(ctx,))
    retrain_thread.start()
    
    return jsonify({"status": "started"})

@app.route("/api/retrain/status", methods=["GET"])
def api_retrain_status():
    global retrain_thread
    is_training = retrain_thread and retrain_thread.is_alive()
    
    last_run = TrainingRun.query.order_by(TrainingRun.started_at.desc()).first()
    live_samples = TrainingSample.query.filter_by(source="live").count()
    
    # Check original dataset (X.npy length)
    original_samples = 0
    x_path = os.path.join(BASE_DIR, "data", "X.npy")
    if os.path.exists(x_path):
        try:
            # We don't want to load it entirely into memory just to check length,
            # but for a small dataset it's fine, or we can use np.load(..., mmap_mode='r')
            X = np.load(x_path, mmap_mode='r')
            original_samples = len(X)
        except:
            pass
            
    return jsonify({
        "is_training": bool(is_training),
        "live_samples": live_samples,
        "original_samples": original_samples,
        "last_run": last_run.to_dict() if last_run else None
    })

if __name__ == "__main__":
    print(f"\n🚀 Posture Detection App running at http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
