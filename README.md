# Posture_AI (Stroke Rehab Posture Detection)

This project uses MediaPipe and a TensorFlow LSTM model for real-time posture classification during stroke rehabilitation.

## Getting Started

To get the application up and running instantly, follow these steps:

### 1. Install Dependencies

Ensure you have Python 3.10+ installed. It is recommended to use a virtual environment:

```bash
# Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install the required packages
pip install -r requirements.txt
```

### 2. Run the Application

Start the Flask application directly:

```bash
python app.py
```

On first run, the application will automatically:
1. Create all necessary directory structures.
2. Copy configuration/label map files.
3. Download the MediaPipe pose landmarker model (`models/pose_landmarker.task`).
4. Train the initial LSTM model if `posture_model.keras` is not found (using the provided `data/X.npy` and `data/y.npy` dataset).

Once complete, open your web browser and navigate to:
[http://localhost:5000](http://localhost:5000)
