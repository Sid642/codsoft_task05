import cv2
from pathlib import Path
from typing import List, Tuple

try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:  # pragma: no cover
    face_recognition = None
    FACE_RECOGNITION_AVAILABLE = False

CASCADE_FILE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
CASCADE = cv2.CascadeClassifier(CASCADE_FILE)


def detect_faces_cv(image: "np.ndarray") -> List[Tuple[int, int, int, int]]:
    """Detect face locations using Haar cascade and return top/right/bottom/left coordinates."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detections = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    faces = []
    for x, y, w, h in detections:
        top = y
        right = x + w
        bottom = y + h
        left = x
        faces.append((top, right, bottom, left))
    return faces


def detect_faces_deep(image: "np.ndarray") -> List[Tuple[int, int, int, int]]:
    """Detect faces using the dlib-based face_recognition detector."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return face_recognition.face_locations(rgb, model="hog")
