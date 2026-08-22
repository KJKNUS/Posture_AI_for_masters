"""
Phase 2: Train TensorFlow LSTM Model for Posture Classification
Outputs: models/posture_model.keras
         models/training_history.png
         models/confusion_matrix.png
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from datetime import datetime, timezone

# ── Config ───────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.abspath(os.path.dirname(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
SEQ_LEN    = 30
EPOCHS     = 100
BATCH_SIZE = 32
SEED       = 42
os.makedirs(MODEL_DIR, exist_ok=True)

tf.random.set_seed(SEED)
np.random.seed(SEED)


# ── Augmentation helpers ─────────────────────────────────────────────────────
# ── Augmentation helpers ─────────────────────────────────────────────────────
def augment_sequence(seq: np.ndarray) -> np.ndarray:
    """Add noise and apply a valid temporal shift without wrapping."""
    # 1. Small Gaussian noise
    seq = seq + np.random.normal(0, 0.005, seq.shape).astype(np.float32)
    
    # 2. Temporal shift (Pad edges instead of rolling)
    shift = np.random.randint(-3, 4)
    if shift > 0:
        # Shift forward: pad start, slice end
        seq = np.pad(seq, ((shift, 0), (0, 0)), mode='edge')[:-shift]
    elif shift < 0:
        # Shift backward: pad end, slice start
        seq = np.pad(seq, ((0, -shift), (0, 0)), mode='edge')[-shift:]
        
    return seq

def build_augmented_dataset(X, y, factor=2):
    """Duplicate dataset with augmented copies."""
    Xa, ya = [X], [y]
    for _ in range(factor - 1):
        X_aug = np.array([augment_sequence(x) for x in X], dtype=np.float32)
        Xa.append(X_aug)
        ya.append(y)
    return np.concatenate(Xa), np.concatenate(ya)


# ── Model architecture ───────────────────────────────────────────────────────
def build_model(seq_len: int, feature_dim: int, num_classes: int):
    inputs = keras.Input(shape=(seq_len, feature_dim), name="pose_sequence")

    x = keras.layers.Bidirectional(keras.layers.LSTM(128, return_sequences=True, kernel_regularizer=keras.regularizers.l2(0.01)), name="lstm_1")(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dropout(0.35)(x)

    x = keras.layers.Bidirectional(keras.layers.LSTM(64, return_sequences=True, kernel_regularizer=keras.regularizers.l2(0.01)), name="lstm_2")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dropout(0.35)(x)

    x = keras.layers.Bidirectional(keras.layers.LSTM(32, kernel_regularizer=keras.regularizers.l2(0.01)), name="lstm_3")(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Dropout(0.3)(x)

    x = keras.layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.l2(0.01), name="dense_1")(x)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs, outputs)
    return model


def train(is_retrain=False, training_run_id=None):
    from database import db, TrainingRun, TrainingSample
    import shutil
    
    print(f"Loading data (Retrain mode: {is_retrain})...")
    
    # Load base dataset
    X_base_path = os.path.join(DATA_DIR, "X.npy")
    y_base_path = os.path.join(DATA_DIR, "y.npy")
    
    if not os.path.exists(X_base_path):
        print(f"Base data {X_base_path} not found. Ensure extraction has run.")
        return False
        
    X = np.load(X_base_path)
    y = np.load(y_base_path)
    
    with open(os.path.join(DATA_DIR, "label_map.json")) as f:
        label_map = json.load(f)
    CLASS_NAMES = [k for k, _ in sorted(label_map.items(), key=lambda x: x[1])]
    NUM_CLASSES = len(CLASS_NAMES)
    
    new_samples_count = 0
    
    # Mix in live samples if retraining
    if is_retrain:
        live_samples = TrainingSample.query.filter_by(source="live").all()
        new_samples_count = len(live_samples)
        if new_samples_count > 0:
            X_live = []
            y_live = []
            for s in live_samples:
                if os.path.exists(s.landmarks_path):
                    try:
                        seq = np.load(s.landmarks_path)
                        X_live.append(seq)
                        y_live.append(s.label_idx)
                    except:
                        pass
                        
            if X_live:
                X_live = np.array(X_live)
                y_live = np.array(y_live)
                
                # Heavily duplicate live samples to balance against the larger base dataset (optional, but helps fast adaptation)
                duplicate_factor = max(1, len(X) // (len(X_live) * 5)) if len(X_live) > 0 else 1
                for _ in range(duplicate_factor):
                    X = np.concatenate([X, X_live])
                    y = np.concatenate([y, y_live])

    total_samples = len(X)
    print(f"Total samples after mixing: {total_samples}")
    
    if training_run_id:
        tr = db.session.get(TrainingRun, training_run_id)
        if tr:
            tr.total_samples = total_samples
            tr.new_samples = new_samples_count
            db.session.commit()

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=SEED, stratify=y_temp
    ) 

    X_train, y_train = build_augmented_dataset(X_train, y_train, factor=3)
    cw = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y_train)
    class_weight = dict(enumerate(cw))

    FEATURE_DIM = X.shape[2]
    
    # If retraining, try loading existing model weights
    existing_model_path = os.path.join(MODEL_DIR, "posture_model.keras")
    if is_retrain and os.path.exists(existing_model_path):
        print("Loading existing model for fine-tuning...")
        model = keras.models.load_model(existing_model_path)
    else:
        model = build_model(SEQ_LEN, FEATURE_DIM, NUM_CLASSES)
        
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3 if not is_retrain else 1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    class DBUpdateCallback(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if training_run_id:
                try:
                    tr = db.session.get(TrainingRun, training_run_id)
                    if tr:
                        tr.epochs_completed = epoch + 1
                        tr.best_accuracy = float(logs.get("val_accuracy", 0))
                        tr.best_loss = float(logs.get("val_loss", 0))
                        db.session.commit()
                except Exception as e:
                    print(f"DB update failed: {e}")

    callbacks = [
        keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=7, min_lr=1e-6, verbose=1),
        keras.callbacks.ModelCheckpoint(os.path.join(MODEL_DIR, "best_model.keras"), save_best_only=True, verbose=0),
        DBUpdateCallback()
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS if not is_retrain else EPOCHS // 2,  # Faster retraining
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f}, Test Acc: {acc:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    model_path = os.path.join(MODEL_DIR, "posture_model.keras")
    model.save(model_path)
    model.save(os.path.join(MODEL_DIR, "posture_model.h5"))

    shutil.copy(os.path.join(DATA_DIR, "label_map.json"),
                os.path.join(MODEL_DIR, "label_map.json"))

    # Update DB
    if training_run_id:
        tr = db.session.get(TrainingRun, training_run_id)
        if tr:
            tr.status = "completed"
            tr.completed_at = datetime.now(timezone.utc)
            db.session.commit()

    return True

def start_retraining():
    """Triggered by the Flask API."""
    from database import db, TrainingRun
    tr = TrainingRun(status="running")
    db.session.add(tr)
    db.session.commit()
    
    try:
        train(is_retrain=True, training_run_id=tr.id)
    except Exception as e:
        tr.status = "failed"
        tr.notes = str(e)
        tr.completed_at = datetime.now(timezone.utc)
        db.session.commit()
        print(f"Retraining failed: {e}")
        
    return tr.id

if __name__ == "__main__":
    train(is_retrain=False)
