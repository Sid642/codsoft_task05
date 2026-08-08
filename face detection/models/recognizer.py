from typing import Dict, List, Tuple

import cv2
import numpy as np

from models.detector import detect_faces_cv

try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:  # pragma: no cover
    face_recognition = None
    FACE_RECOGNITION_AVAILABLE = False


def get_face_encodings(image: np.ndarray) -> List[np.ndarray]:
    """Compute face encodings for every face found in an image."""
    if not FACE_RECOGNITION_AVAILABLE:
        raise ImportError("face_recognition is not installed")

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return face_recognition.face_encodings(rgb_image)


def recognize_faces(
    image: np.ndarray,
    known_faces: List[Dict[str, object]],
    tolerance: float = 0.55,
) -> List[Tuple[int, int, int, int, str]]:
    """Recognize faces in an image by comparing to known encodings."""
    if FACE_RECOGNITION_AVAILABLE:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_image, model="hog")
        encodings = face_recognition.face_encodings(rgb_image, face_locations)

        results = []
        for face_location, encoding in zip(face_locations, encodings):
            name = "Unknown"
            if known_faces:
                known_encodings = [face["encoding"] for face in known_faces]
                matches = face_recognition.compare_faces(known_encodings, encoding, tolerance=tolerance)
                distances = face_recognition.face_distance(known_encodings, encoding)
                best_match_index = int(np.argmin(distances)) if len(distances) else None
                if best_match_index is not None and matches[best_match_index]:
                    name = known_faces[best_match_index]["name"]
            top, right, bottom, left = face_location
            results.append((top, right, bottom, left, name))
        return results

    # Fallback to Haar cascade face detection when recognition backend is unavailable.
    face_locations = detect_faces_cv(image)
    return [(top, right, bottom, left, "Unknown") for top, right, bottom, left in face_locations]
