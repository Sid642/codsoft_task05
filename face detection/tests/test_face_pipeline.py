from pathlib import Path

import cv2
import numpy as np

from face_app import collect_reference_faces, label_face_regions


def test_collect_reference_faces_reads_images_and_labels(tmp_path: Path) -> None:
    alice_dir = tmp_path / "alice"
    alice_dir.mkdir()
    cv2.imwrite(str(alice_dir / "frame1.jpg"), np.zeros((40, 40, 3), dtype=np.uint8))
    cv2.imwrite(str(alice_dir / "frame2.jpg"), np.zeros((40, 40, 3), dtype=np.uint8))

    bob_dir = tmp_path / "bob"
    bob_dir.mkdir()
    cv2.imwrite(str(bob_dir / "frame1.jpg"), np.zeros((40, 40, 3), dtype=np.uint8))

    faces = collect_reference_faces(tmp_path)

    assert set(faces.keys()) == {"alice", "bob"}
    assert len(faces["alice"]) == 2
    assert len(faces["bob"]) == 1


def test_label_face_regions_assigns_reference_labels() -> None:
    reference_faces = {"alice": [np.zeros((40, 40), dtype=np.uint8)]}
    face_crop = np.zeros((40, 40), dtype=np.uint8)

    labels = label_face_regions([face_crop], reference_faces)

    assert labels == ["alice"]


def test_save_base64_image(tmp_path: Path) -> None:
    import base64
    from utils.helpers import save_base64_image

    dummy_data = b"fake-jpg-content"
    b64_str = "data:image/jpeg;base64," + base64.b64encode(dummy_data).decode("utf-8")
    saved_path = save_base64_image(b64_str, tmp_path / "user_test")

    assert saved_path.exists()
    assert saved_path.read_bytes() == dummy_data

