#!/bin/bash
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

echo "=========================================="
echo "         PostureAI Startup Script         "
echo "=========================================="

# 1. Ensure required directories exist
mkdir -p models data static/gallery

# 2. Check Python installation
PYTHON_BIN=""
if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "❌ Error: Python 3 is not installed or not in PATH."
    exit 1
fi

# 3. Create and activate virtual environment
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    $PYTHON_BIN -m venv venv || {
        echo "❌ Failed to create virtualenv. If on Ubuntu/Debian, install python3-venv:"
        echo "   sudo apt install python3-venv"
        exit 1
    }
fi

source venv/bin/activate

# 4. Install / verify dependencies
echo "📥 Checking and installing dependencies..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

# 5. Download MediaPipe pose landmarker model if missing
TASK_FILE="models/pose_landmarker.task"
TASK_URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"

if [ ! -f "$TASK_FILE" ]; then
    echo "🌐 Downloading MediaPipe pose landmarker model..."
    if command -v curl >/dev/null 2>&1; then
        curl -L -o "$TASK_FILE" "$TASK_URL"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "$TASK_FILE" "$TASK_URL"
    else
        echo "❌ Error: Neither curl nor wget is available to download pose_landmarker.task."
        exit 1
    fi
    echo "✅ MediaPipe model downloaded."
fi

# 6. Ensure label map is present in models directory
if [ -f "data/label_map.json" ] && [ ! -f "models/label_map.json" ]; then
    cp data/label_map.json models/label_map.json
fi

# 7. Check landmarks dataset / raw video extraction
if [ ! -f "data/X.npy" ]; then
    if [ -d "Blurred" ]; then
        echo "📊 Extracting MediaPipe landmarks from Blurred video dataset..."
        python extract_landmarks.py
    else
        echo "⚠️ Warning: data/X.npy and Blurred/ folder not found."
    fi
fi

# 8. Train initial model if missing
if [ ! -f "models/posture_model.keras" ] && [ ! -f "models/posture_model.h5" ]; then
    if [ -f "data/X.npy" ]; then
        echo "🧠 Training initial posture classification model..."
        python train_model.py
    else
        echo "⚠️ Cannot train initial model without data/X.npy."
    fi
fi

# 9. Start the Flask application
echo "🚀 Starting PostureAI Flask App..."
echo "📍 Access web interface at: http://localhost:5000"
echo "=========================================="
python app.py

