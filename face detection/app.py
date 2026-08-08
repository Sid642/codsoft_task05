import os
import uuid
from datetime import datetime
from pathlib import Path

import cv2
from flask import (
    Flask,
    flash,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)

from models.detector import detect_faces_cv, detect_faces_deep
from models.recognizer import recognize_faces, get_face_encodings
from utils.database import (
    add_user,
    delete_user,
    get_all_users,
    get_daily_summary,
    get_recognition_stats,
    initialize_database,
    load_all_encodings,
)
from utils.helpers import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    annotate_image,
    get_file_extension,
    save_base64_image,
    save_uploaded_file,
    serialize_image,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "uploads"
PROCESSED_DIR = BASE_DIR / "processed"
DATASET_DIR = BASE_DIR / "dataset"
ENCODINGS_DIR = BASE_DIR / "encodings"

for path in [DATA_DIR, PROCESSED_DIR, DATASET_DIR, ENCODINGS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", "face_recognition_secret")
app.config["UPLOAD_FOLDER"] = str(DATA_DIR)
app.config["PROCESSED_FOLDER"] = str(PROCESSED_DIR)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

# Ensure the SQLite database is initialized before the first request.
initialize_database()


@app.route("/")
def index():
    """Render the landing page with project overview."""
    summary = get_daily_summary()
    stats = get_recognition_stats()
    return render_template(
        "index.html",
        summary=summary,
        stats=stats,
    )


@app.route("/dashboard")
def dashboard():
    """Render the dashboard with registration and recognition statistics."""
    summary = get_daily_summary()
    stats = get_recognition_stats()
    return render_template("dashboard.html", summary=summary, stats=stats)


@app.route("/register", methods=["GET", "POST"])
def register():
    """Register a new user with a face image (upload or webcam capture) and save encodings."""
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        captured_image = request.form.get("captured_image", "").strip()
        file = request.files.get("image")

        if not name:
            flash("Name is required.", "error")
            return redirect(url_for("register"))

        if captured_image:
            save_path = save_base64_image(captured_image, DATASET_DIR / name)
        elif file and file.filename:
            extension = get_file_extension(file.filename)
            if extension not in ALLOWED_IMAGE_EXTENSIONS:
                flash("Unsupported image format.", "error")
                return redirect(url_for("register"))
            save_path = save_uploaded_file(file, DATASET_DIR / name)
        else:
            flash("Please upload an image file or capture a photo using your camera.", "error")
            return redirect(url_for("register"))

        image_data = serialize_image(save_path)
        try:
            encodings = get_face_encodings(image_data)
        except ImportError:
            flash(
                "face_recognition is not installed. Install dependencies with Python 3.10 and rerun.",
                "error",
            )
            return redirect(url_for("register"))

        if not encodings:
            flash("Could not detect a face in that image. Please try another shot.", "error")
            return redirect(url_for("register"))

        add_user(name=name, image_path=str(save_path), encoding=encodings[0])
        flash(f"Registered {name} successfully.", "success")
        return redirect(url_for("users"))

    return render_template("register.html")



@app.route("/users")
def users():
    """List all registered users."""
    users = get_all_users()
    return render_template("users.html", users=users)


@app.route("/delete_user/<int:user_id>", methods=["POST"])
def delete_user_route(user_id: int):
    """Delete a registered user and their stored files."""
    delete_user(user_id)
    flash("User deleted successfully.", "success")
    return redirect(url_for("users"))


@app.route("/upload_image", methods=["GET", "POST"])
def upload_image():
    """Process an image upload and run face detection + recognition."""
    result_image = None
    detected = 0
    recognized = 0
    if request.method == "POST":
        file = request.files.get("image")
        if not file or not file.filename:
            flash("Please upload an image file.", "error")
            return redirect(url_for("upload_image"))

        extension = get_file_extension(file.filename)
        if extension not in ALLOWED_IMAGE_EXTENSIONS:
            flash("Unsupported image format.", "error")
            return redirect(url_for("upload_image"))

        file_path = save_uploaded_file(file, DATA_DIR)
        image_data = serialize_image(file_path)

        known_faces = load_all_encodings()
        faces = detect_faces_cv(image_data)
        recognized_results = recognize_faces(image_data, known_faces)
        annotated = annotate_image(image_data, recognized_results)

        detected = len(recognized_results)
        recognized = sum(1 for result in recognized_results if result[4] != "Unknown")
        processed_name = f"processed_{uuid.uuid4().hex}.{extension}"
        processed_path = PROCESSED_DIR / processed_name
        cv2 = __import__("cv2")
        cv2.imwrite(str(processed_path), annotated)

        result_image = processed_name
        flash("Image processed successfully.", "success")

    return render_template("upload.html", result_image=result_image, detected=detected, recognized=recognized)


@app.route("/upload_video", methods=["GET", "POST"])
def upload_video():
    """Process a video upload and generate a processed video with face labels."""
    processed_video = None
    if request.method == "POST":
        file = request.files.get("video")
        if not file or not file.filename:
            flash("Please upload a video file.", "error")
            return redirect(url_for("upload_video"))

        extension = get_file_extension(file.filename)
        if extension not in ALLOWED_VIDEO_EXTENSIONS:
            flash("Unsupported video format.", "error")
            return redirect(url_for("upload_video"))

        upload_path = save_uploaded_file(file, DATA_DIR)
        video_name = f"processed_{uuid.uuid4().hex}.{extension}"
        output_path = PROCESSED_DIR / video_name

        known_faces = load_all_encodings()
        from utils.helpers import process_video_file

        process_video_file(str(upload_path), str(output_path), known_faces)
        processed_video = video_name
        flash("Video processed successfully.", "success")

    return render_template("upload.html", processed_video=processed_video)


@app.route("/webcam")
def webcam():
    """Render the webcam recognition interface."""
    return render_template("webcam.html")


@app.route("/video_feed")
def video_feed():
    """Provide a streaming MJPEG video feed from the webcam."""
    from flask import Response

    known_faces = load_all_encodings()
    return Response(
        generate_camera_stream(known_faces),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def generate_camera_stream(known_faces):
    import cv2

    capture = cv2.VideoCapture(0)
    while True:
        success, frame = capture.read()
        if not success:
            break

        results = recognize_faces(frame, known_faces)
        annotated = annotate_image(frame, results)
        _, buffer = cv2.imencode(".jpg", annotated)
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

    capture.release()


@app.route("/processed/<path:filename>")
def processed_file(filename):
    """Serve processed media files for download."""
    return send_from_directory(app.config["PROCESSED_FOLDER"], filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "1").lower() in {"1", "true", "yes"}
    app.run(debug=debug, host="0.0.0.0", port=port)
