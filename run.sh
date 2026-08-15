#!/bin/bash
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

echo "=== PostureAI Startup ==="

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate
pip install -r requirements.txt -q

if [ ! -f "data/X.npy" ]; then
    echo "Running data extraction..."
    python extract_landmarks.py
fi

if [ ! -f "models/posture_model.keras" ] && [ ! -f "models/posture_model.h5" ]; then
    echo "Training initial model..."
    python train_model.py
fi

echo "Starting Flask App..."
python app.py
