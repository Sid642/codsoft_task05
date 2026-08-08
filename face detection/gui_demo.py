import tkinter as tk
from pathlib import Path
from typing import Optional
from tkinter import filedialog, messagebox, simpledialog

import cv2
from PIL import Image, ImageTk

from face_app import collect_reference_faces, detect_faces, label_face_regions, summarize_reference_faces


class FaceGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Face Detection GUI")
        self.root.geometry("800x600")

        self.video_label = tk.Label(root)
        self.video_label.pack(fill=tk.BOTH, expand=True)

        self.status_var = tk.StringVar(value="Ready")
        tk.Label(root, textvariable=self.status_var, anchor="w", padx=10, pady=5).pack(fill=tk.X)

        self.reference_summary_var = tk.StringVar(value="No reference faces loaded")
        tk.Label(root, textvariable=self.reference_summary_var, anchor="w", padx=10, pady=2).pack(fill=tk.X)

        button_frame = tk.Frame(root)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        tk.Button(button_frame, text="Start Webcam", command=self.start_webcam).pack(side=tk.LEFT)
        tk.Button(button_frame, text="Stop", command=self.stop_webcam).pack(side=tk.LEFT, padx=10)
        tk.Button(button_frame, text="Upload Image", command=self.upload_image).pack(side=tk.LEFT, padx=10)
        tk.Button(button_frame, text="Add Reference", command=self.add_reference_face).pack(side=tk.LEFT, padx=10)
        tk.Button(button_frame, text="Reload References", command=self.reload_references).pack(side=tk.LEFT, padx=10)
        tk.Button(button_frame, text="Clear References", command=self.clear_references).pack(side=tk.LEFT, padx=10)
        tk.Button(button_frame, text="Capture Snapshot", command=self.capture_snapshot).pack(side=tk.LEFT, padx=10)

        self.cap: Optional[cv2.VideoCapture] = None
        self.running = False
        self.cam_index: Optional[int] = None
        self.last_error: Optional[str] = None
        self.reference_faces = {}
        self.reference_dir = Path("reference_faces")
        self.latest_frame = None
        self.latest_raw_frame = None

        if self.reference_dir.exists():
            self.reference_faces = collect_reference_faces(self.reference_dir)
        else:
            self.reference_dir.mkdir(exist_ok=True)

        self.update_reference_summary()

    def start_webcam(self) -> None:
        if self.running:
            return

        self.running = True
        self.status_var.set("Starting webcam (probing indices 0-3)...")

        opened = False
        for idx in range(4):
            cap = cv2.VideoCapture(idx)
            ok = cap.isOpened()
            if ok:
                ret, _ = cap.read()
                if ret:
                    self.cap = cap
                    self.cam_index = idx
                    opened = True
                    break
                else:
                    self.last_error = f"index {idx} opened but read failed"
            else:
                self.last_error = f"index {idx} open failed"
            cap.release()

        if not opened:
            self.status_var.set(
                "Unable to access webcam." +
                (f" Last error: {self.last_error}." if self.last_error else "") +
                " Close other apps, run `tccutil reset Camera`, and grant access to /Users/sidhant/Desktop/face detection/.venv/bin/python."
            )
            self.running = False
            return

        self.status_var.set(f"Webcam opened on index {self.cam_index}")
        self.root.after(10, self.update_frame)

    def stop_webcam(self) -> None:
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self.cam_index = None
        self.status_var.set("Stopped")

    def update_frame(self) -> None:
        if not self.running or self.cap is None:
            return

        success, frame = self.cap.read()
        if not success:
            self.status_var.set("Webcam frame failed")
            self.stop_webcam()
            return

        self.latest_raw_frame = frame.copy()
        faces = detect_faces(frame)
        output = frame.copy()
        face_crops = []
        for x, y, w, h in faces:
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
            face_crop = frame[y : y + h, x : x + w]
            if face_crop.size != 0:
                face_crops.append(face_crop)

        labels = label_face_regions(face_crops, self.reference_faces)
        for (x, y, w, h), label in zip(faces, labels):
            cv2.putText(output, label, (x, max(0, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        self.latest_frame = output
        rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(image=image)
        self.video_label.configure(image=photo)
        self.video_label.image = photo

        self.root.after(10, self.update_frame)

    def upload_image(self) -> None:
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if not file_path:
            return

        image = cv2.imread(file_path, cv2.IMREAD_COLOR)
        if image is None:
            self.status_var.set("Could not read the selected image")
            return

        self.latest_raw_frame = image.copy()
        self.display_processed_frame(image)
        self.status_var.set(f"Loaded image: {Path(file_path).name}")

    def display_processed_frame(self, frame: cv2.Mat) -> None:
        faces = detect_faces(frame)
        output = frame.copy()
        face_crops = []
        for x, y, w, h in faces:
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
            face_crop = frame[y : y + h, x : x + w]
            if face_crop.size != 0:
                face_crops.append(face_crop)

        labels = label_face_regions(face_crops, self.reference_faces)
        for (x, y, w, h), label in zip(faces, labels):
            cv2.putText(output, label, (x, max(0, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        self.latest_frame = output
        rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(image=image)
        self.video_label.configure(image=photo)
        self.video_label.image = photo
        self.root.update_idletasks()

    def add_reference_face(self) -> None:
        if self.latest_raw_frame is None:
            self.status_var.set("Start the webcam or upload an image first")
            return

        label = simpledialog.askstring("Add Reference", "Enter reference label:")
        if not label:
            self.status_var.set("Reference creation canceled")
            return

        source_frame = self.latest_raw_frame
        faces = detect_faces(source_frame)
        if not faces:
            self.status_var.set("No face detected in the current frame")
            return

        label_dir = self.reference_dir / label
        label_dir.mkdir(parents=True, exist_ok=True)
        existing_files = list(label_dir.glob("*.jpg"))
        snapshot_path = label_dir / f"sample_{len(existing_files) + 1}.jpg"

        x, y, w, h = faces[0]
        face_crop = source_frame[y : y + h, x : x + w]
        if face_crop.size == 0:
            self.status_var.set("Detected face crop was empty")
            return

        cv2.imwrite(str(snapshot_path), face_crop)
        self.reference_faces = collect_reference_faces(self.reference_dir)
        self.update_reference_summary()
        self.status_var.set(f"Saved reference face for '{label}' to {snapshot_path}")

    def capture_snapshot(self) -> None:
        if self.latest_raw_frame is None:
            self.status_var.set("No frame available yet")
            return

        output_dir = Path("captured_faces")
        output_dir.mkdir(exist_ok=True)
        index = 1
        while (output_dir / f"snapshot_{index}.jpg").exists():
            index += 1
        snapshot_path = output_dir / f"snapshot_{index}.jpg"
        cv2.imwrite(str(snapshot_path), self.latest_raw_frame)
        self.status_var.set(f"Saved snapshot to {snapshot_path}")

    def reload_references(self) -> None:
        self.reference_faces = collect_reference_faces(self.reference_dir)
        self.update_reference_summary()
        self.status_var.set("Reference gallery reloaded")

    def clear_references(self) -> None:
        if not messagebox.askyesno("Clear References", "Delete all saved reference face samples?"):
            self.status_var.set("Clear references canceled")
            return

        for item in self.reference_dir.iterdir():
            if item.is_dir():
                for child in item.iterdir():
                    child.unlink()
                item.rmdir()
            else:
                item.unlink()

        self.reference_faces = {}
        self.update_reference_summary()
        self.status_var.set("Cleared all reference faces")

    def update_reference_summary(self) -> None:
        self.reference_summary_var.set(summarize_reference_faces(self.reference_faces))


def main() -> None:
    root = tk.Tk()
    app = FaceGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
