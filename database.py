"""
Database models for the Rehab Posture Detection system.
Uses Flask-SQLAlchemy with SQLite backend.
"""

from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class Patient(db.Model):
    """A patient/user undergoing rehabilitation."""
    __tablename__ = "patients"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    notes = db.Column(db.Text, default="")
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    sessions = db.relationship("Session", back_populates="patient", lazy="dynamic")

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "notes": self.notes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "session_count": self.sessions.count(),
        }


class Session(db.Model):
    """A single exercise session (webcam or video upload)."""
    __tablename__ = "sessions"

    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patients.id"), nullable=True)
    exercise_type = db.Column(db.String(80), default="Unknown")
    mode = db.Column(db.String(20), default="webcam")  # 'webcam' or 'upload'
    started_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    ended_at = db.Column(db.DateTime, nullable=True)
    overall_label = db.Column(db.String(80), nullable=True)
    overall_confidence = db.Column(db.Float, nullable=True)
    overall_is_correct = db.Column(db.Boolean, nullable=True)
    notes = db.Column(db.Text, default="")

    patient = db.relationship("Patient", back_populates="sessions")
    results = db.relationship("PredictionResult", back_populates="session",
                              lazy="dynamic", order_by="PredictionResult.timestamp")

    def to_dict(self, include_results=False):
        d = {
            "id": self.id,
            "patient_id": self.patient_id,
            "patient_name": self.patient.name if self.patient else "Anonymous",
            "exercise_type": self.exercise_type,
            "mode": self.mode,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "overall_label": self.overall_label,
            "overall_confidence": self.overall_confidence,
            "overall_is_correct": self.overall_is_correct,
            "result_count": self.results.count(),
        }
        if include_results:
            d["results"] = [r.to_dict() for r in self.results.all()]
        return d


class PredictionResult(db.Model):
    """A single prediction result (one frame sequence inference)."""
    __tablename__ = "prediction_results"

    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey("sessions.id"), nullable=False)
    timestamp = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    predicted_label = db.Column(db.String(80), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    is_correct = db.Column(db.Boolean, nullable=False)
    probabilities_json = db.Column(db.Text, default="{}")
    landmarks_json = db.Column(db.Text, nullable=True)  # for retraining

    session = db.relationship("Session", back_populates="results")

    def to_dict(self):
        return {
            "id": self.id,
            "session_id": self.session_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "predicted_label": self.predicted_label,
            "confidence": self.confidence,
            "is_correct": self.is_correct,
        }


class TrainingRun(db.Model):
    """Record of a model training/retraining run."""
    __tablename__ = "training_runs"

    id = db.Column(db.Integer, primary_key=True)
    started_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    completed_at = db.Column(db.DateTime, nullable=True)
    status = db.Column(db.String(20), default="running")  # running, completed, failed
    epochs_completed = db.Column(db.Integer, default=0)
    best_accuracy = db.Column(db.Float, nullable=True)
    best_loss = db.Column(db.Float, nullable=True)
    total_samples = db.Column(db.Integer, default=0)
    new_samples = db.Column(db.Integer, default=0)
    notes = db.Column(db.Text, default="")

    def to_dict(self):
        return {
            "id": self.id,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "status": self.status,
            "epochs_completed": self.epochs_completed,
            "best_accuracy": self.best_accuracy,
            "best_loss": self.best_loss,
            "total_samples": self.total_samples,
            "new_samples": self.new_samples,
            "notes": self.notes,
        }


class TrainingSample(db.Model):
    """A collected training sample (from live data or original dataset)."""
    __tablename__ = "training_samples"

    id = db.Column(db.Integer, primary_key=True)
    exercise_type = db.Column(db.String(80), nullable=False)
    label = db.Column(db.String(80), nullable=False)
    label_idx = db.Column(db.Integer, nullable=False)
    landmarks_path = db.Column(db.String(256), nullable=True)  # path to .npy file
    source = db.Column(db.String(20), default="live")  # 'original' or 'live'
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self):
        return {
            "id": self.id,
            "exercise_type": self.exercise_type,
            "label": self.label,
            "label_idx": self.label_idx,
            "source": self.source,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
