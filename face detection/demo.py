from pathlib import Path

import cv2

from face_app import detect_faces, draw_faces, recognize_face, collect_reference_faces


def main() -> None:
    image_path = Path("sample_faces.jpg")
    if not image_path.exists():
        print("No sample image found. Add a file named sample_faces.jpg to the workspace root to test detection.")
        return

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    faces = detect_faces(image)
    output = draw_faces(image, faces)
    cv2.imwrite("output_faces.jpg", output)

    reference_dir = Path("reference_faces")
    if reference_dir.exists():
        references = collect_reference_faces(reference_dir)
        label = recognize_face(image, references)
        print(f"Recognized label: {label}")
    else:
        print("Reference faces folder not found. Create reference_faces/<person_name>/ images to enable recognition.")

    print(f"Detected {len(faces)} face(s). Output saved to output_faces.jpg")


if __name__ == "__main__":
    main()
