from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Union

import cv2
import numpy as np


CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
if not hasattr(cv2, "CascadeClassifier"):
    raise AttributeError(
        "This OpenCV build does not expose cv2.CascadeClassifier. Reinstall with opencv-python for Haar cascade support."
    )
FACE_CASCADE = cv2.CascadeClassifier(CASCADE_PATH)


def detect_faces(image: np.ndarray) -> List[Tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]


def draw_faces(image: np.ndarray, faces: List[Tuple[int, int, int, int]]) -> np.ndarray:
    output = image.copy()
    for x, y, w, h in faces:
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return output


def label_face_regions(face_crops: List[np.ndarray], reference_faces: Dict[str, List[np.ndarray]]) -> List[str]:
    labels: List[str] = []
    if not reference_faces:
        return ["Unknown" for _ in face_crops]

    face_size = (100, 100)
    for crop in face_crops:
        gray_crop = crop if len(crop.shape) == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        resized_face = cv2.resize(gray_crop, face_size)
        flat_face = resized_face.reshape(-1)

        best_label = "Unknown"
        best_distance = float("inf")
        for label, samples in reference_faces.items():
            for sample in samples:
                sample_gray = sample if len(sample.shape) == 2 else cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
                sample_resized = cv2.resize(sample_gray, face_size)
                sample_flat = sample_resized.reshape(-1)
                distance = float(np.linalg.norm(flat_face - sample_flat))
                if distance < best_distance:
                    best_distance = distance
                    best_label = label

        labels.append(best_label if best_distance < 10000 else "Unknown")
    return labels


def summarize_reference_faces(reference_faces: Dict[str, List[np.ndarray]]) -> str:
    if not reference_faces:
        return "No reference faces loaded"

    summary = [f"{label} ({len(samples)})" for label, samples in sorted(reference_faces.items())]
    return "References: " + ", ".join(summary)


def collect_reference_faces(reference_dir: Union[str, Path]) -> Dict[str, List[np.ndarray]]:
    reference_path = Path(reference_dir)
    faces_by_label: Dict[str, List[np.ndarray]] = {}

    for person_dir in sorted(reference_path.iterdir()):
        if not person_dir.is_dir():
            continue
        samples: List[np.ndarray] = []
        for image_path in sorted(person_dir.glob("*")):
            if not image_path.is_file():
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            samples.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if samples:
            faces_by_label[person_dir.name] = samples

    return faces_by_label


def recognize_face(image: np.ndarray, reference_faces: Dict[str, List[np.ndarray]]) -> str:
    if not reference_faces:
        return "Unknown"

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(image)
    if not faces:
        return "Unknown"

    face_crops = []
    for x, y, w, h in faces:
        face_crop = gray[y : y + h, x : x + w]
        if face_crop.size != 0:
            face_crops.append(face_crop)

    if not face_crops:
        return "Unknown"

    labels = label_face_regions(face_crops, reference_faces)
    return labels[0] if labels else "Unknown"


def run_webcam(reference_faces: Dict[str, List[np.ndarray]], camera_index: int = 0) -> None:
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError("Unable to access the webcam")

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            faces = detect_faces(frame)
            output = frame.copy()
            face_crops = []
            for x, y, w, h in faces:
                cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
                face_crop = frame[y : y + h, x : x + w]
                if face_crop.size != 0:
                    face_crops.append(face_crop)

            labels = label_face_regions(face_crops, reference_faces)
            for (x, y, w, h), label in zip(faces, labels):
                cv2.putText(output, label, (x, max(0, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("Face Detection", output)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
