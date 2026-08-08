from pathlib import Path

from face_app import collect_reference_faces, run_webcam


def main() -> None:
    reference_dir = Path("reference_faces")
    if not reference_dir.exists():
        print("Reference faces folder not found. Create reference_faces/<person_name>/ images to enable recognition.")
        return

    references = collect_reference_faces(reference_dir)
    run_webcam(references)


if __name__ == "__main__":
    main()
