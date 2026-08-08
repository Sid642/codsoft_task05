# Face Detection and Recognition

This project provides a simple Python application for face detection and basic face recognition using OpenCV Haar cascades.

## Features
- Detect faces in images and webcam streams
- Draw bounding boxes around detected faces
- Build a small reference gallery from labeled folders
- Recognize a detected face against the reference gallery
- Run a live face-labeling demo from the webcam

## Setup
1. Install Python 3.10 (recommended).
   - macOS with Homebrew:
     ```bash
     brew install python@3.10
     ```
2. Create and activate a virtual environment with Python 3.10:
   ```bash
   python3.10 -m venv .venv
   source .venv/bin/activate
   ```
3. Upgrade pip and build tools:
   ```bash
   python -m pip install --upgrade pip setuptools wheel
   ```
4. Install project requirements:
   ```bash
   pip install -r requirements.txt
   ```
5. (Optional) Install face recognition support only if you want it and have a compatible Python version:
   ```bash
   pip install -r requirements-optional.txt
   ```
   If `dlib` fails to build, skip this step and continue using the Haar-only mode.
6. Run the Flask app:
   ```bash
   python app.py
   ```
7. Open the browser at `http://127.0.0.1:5000`

## Notes
- `face_recognition` requires `dlib`; Python 3.10 is the safest supported interpreter for this build.
- If you are on macOS, install Xcode command line tools first:
  ```bash
  xcode-select --install
  ```
- The existing demo app still works independently of Flask.
- Processed media is saved to the `processed/` folder.

## How to add reference faces
1. Start the webcam or upload an image.
2. Click `Add Reference`.
3. Enter a name label such as `me` or `friend`.
4. The app saves the frame under `reference_faces/<label>/sample_<n>.jpg`.
5. The recognition logic will then label future detections with the saved reference.

## Project Files
- `face_app.py`: core detection and recognition logic
- `demo.py`: example usage on an image
- `tests/test_face_pipeline.py`: basic regression tests
