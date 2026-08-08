import base64
import io
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "tiff"}
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}


def get_file_extension(filename: str) -> str:
    """Return the lowercase extension for a given filename."""
    return filename.rsplit(".", 1)[-1].lower()


def allowed_file(filename: str, allowed_extensions: set[str]) -> bool:
    """Check whether a filename is allowed by extension."""
    return "." in filename and get_file_extension(filename) in allowed_extensions


def save_uploaded_file(upload_file: Any, destination: Path) -> Path:
    """Save an uploaded file to the specified destination folder."""
    destination.mkdir(parents=True, exist_ok=True)
    extension = get_file_extension(upload_file.filename)
    safe_name = f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex}.{extension}"
    save_path = destination / safe_name
    upload_file.save(str(save_path))
    return save_path


def save_base64_image(base64_str: str, destination: Path) -> Path:
    """Decode a base64 image string and save it to destination folder as JPG."""
    destination.mkdir(parents=True, exist_ok=True)
    if "," in base64_str:
        base64_str = base64_str.split(",", 1)[1]
    image_bytes = base64.b64decode(base64_str)
    safe_name = f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex}.jpg"
    save_path = destination / safe_name
    with open(save_path, "wb") as f:
        f.write(image_bytes)
    return save_path


def serialize_image(image_path: Path) -> np.ndarray:
    """Load an image from disk as a BGR NumPy array."""
    return cv2.imread(str(image_path), cv2.IMREAD_COLOR)


def annotate_image(image: np.ndarray, recognition_results: List[Tuple[int, int, int, int, str]]) -> np.ndarray:
    """Draw bounding boxes and labels on an image."""
    annotated = image.copy()
    for top, right, bottom, left, name in recognition_results:
        cv2.rectangle(annotated, (left, top), (right, bottom), (18, 255, 0), 2)
        label = f"{name}"
        cv2.putText(
            annotated,
            label,
            (left, max(top - 12, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (18, 255, 0),
            2,
        )
    return annotated


def process_video_file(video_path: str, output_path: str, known_faces: List[Dict[str, Any]]) -> None:
    """Process a video file and annotate faces frame by frame."""
    import cv2
    from models.recognizer import recognize_faces

    video_capture = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = max(video_capture.get(cv2.CAP_PROP_FPS), 15.0)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while video_capture.isOpened():
        success, frame = video_capture.read()
        if not success:
            break
        results = recognize_faces(frame, known_faces)
        output_frame = annotate_image(frame, results)
        writer.write(output_frame)

    video_capture.release()
    writer.release()
