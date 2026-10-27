import os
import json
import cv2
import numpy as np
import tkinter as tk

from tkinter import messagebox
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
from collections import deque

# -------------------- SETTINGS --------------------
MODEL_PATH = "Model/face_mask_cnn.keras"
CLASS_PATH = "Model/class_names.json"

IMG_SIZE = (128, 128)
CONFIDENCE_THRESHOLD = 0.70
MIN_FACE_SIZE = (70, 70)

# -------------------- LOAD MODEL --------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Run python train.py first."
    )

model = load_model(MODEL_PATH)

if os.path.exists(CLASS_PATH):
    with open(CLASS_PATH, "r") as file:
        CLASS_NAMES = json.load(file)
else:
    CLASS_NAMES = ["with_mask", "without_mask"]

print("Loaded classes:", CLASS_NAMES)

# -------------------- FACE DETECTORS --------------------
cascade_path = cv2.data.haarcascades

face_cascade_1 = cv2.CascadeClassifier(
    cascade_path + "haarcascade_frontalface_default.xml"
)

face_cascade_2 = cv2.CascadeClassifier(
    cascade_path + "haarcascade_frontalface_alt2.xml"
)

if face_cascade_1.empty() or face_cascade_2.empty():
    raise RuntimeError("Could not load Haar face cascades.")

# -------------------- REMOVE DUPLICATE BOXES --------------------
def overlap_ratio(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    left = max(x1, x2)
    top = max(y1, y2)
    right = min(x1 + w1, x2 + w2)
    bottom = min(y1 + h1, y2 + h2)

    if right <= left or bottom <= top:
        return 0.0

    intersection = (right - left) * (bottom - top)
    area1 = w1 * h1
    area2 = w2 * h2

    return intersection / min(area1, area2)


def remove_duplicate_faces(boxes):
    # Keep larger, stronger-looking boxes first.
    boxes = sorted(
        boxes,
        key=lambda b: b[2] * b[3],
        reverse=True
    )

    kept = []

    for box in boxes:
        duplicate = False

        for existing in kept:
            if overlap_ratio(box, existing) > 0.55:
                duplicate = True
                break

        if not duplicate:
            kept.append(box)

    return kept


def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces1 = face_cascade_1.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=7,
        minSize=MIN_FACE_SIZE
    )

    faces2 = face_cascade_2.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=7,
        minSize=MIN_FACE_SIZE
    )

    boxes = list(faces1) + list(faces2)
    return remove_duplicate_faces(boxes)


# -------------------- MASK PREDICTION --------------------
def predict_mask(face_image):
    face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, IMG_SIZE)

    image_array = np.asarray(
        face_resized,
        dtype=np.float32
    )

    image_array = np.expand_dims(image_array, axis=0)

    # The model already includes Rescaling(1/255).
    predictions = model.predict(image_array, verbose=0)[0]

    return predictions


def get_result(probabilities):
    class_index = int(np.argmax(probabilities))
    confidence = float(probabilities[class_index])

    if confidence < CONFIDENCE_THRESHOLD:
        return "UNCERTAIN", confidence

    class_name = CLASS_NAMES[class_index]

    if class_name == "with_mask":
        return "WEARING MASK", confidence

    return "NOT WEARING MASK", confidence


# -------------------- TRACK FACE PREDICTIONS --------------------
# Keeps predictions steady when a face is detected in nearby frames.
tracks = []
frame_number = 0
next_track_id = 0


def get_smoothed_result(center, probabilities):
    global tracks, next_track_id

    best_track = None
    best_distance = 90

    for track in tracks:
        if track["seen"] == frame_number:
            continue

        old_x, old_y = track["center"]
        distance = np.sqrt(
            (center[0] - old_x) ** 2 +
            (center[1] - old_y) ** 2
        )

        if distance < best_distance:
            best_distance = distance
            best_track = track

    if best_track is None:
        best_track = {
            "id": next_track_id,
            "center": center,
            "probabilities": deque(maxlen=8),
            "seen": frame_number
        }
        next_track_id += 1
        tracks.append(best_track)

    best_track["center"] = center
    best_track["seen"] = frame_number
    best_track["probabilities"].append(probabilities)

    average_probabilities = np.mean(
        best_track["probabilities"],
        axis=0
    )

    result, confidence = get_result(average_probabilities)
    return result, confidence


# -------------------- GUI --------------------
root = tk.Tk()
root.title("Face Mask Detection - CNN")
root.geometry("1050x850")
root.configure(bg="white")
root.resizable(True, True)

camera = None
camera_running = False
video_label = None

title_label = tk.Label(
    root,
    text="FACE MASK DETECTION",
    font=("Arial", 30, "bold"),
    bg="white",
    fg="black"
)
title_label.pack(pady=(15, 0))

subtitle_label = tk.Label(
    root,
    text="CNN Based Real-Time Detection",
    font=("Arial", 18),
    bg="white",
    fg="black"
)
subtitle_label.pack(pady=(0, 15))

video_frame = tk.Frame(root, bg="black")
video_frame.pack(padx=20, pady=5, fill="both", expand=True)

video_label = tk.Label(
    video_frame,
    bg="black",
    fg="white",
    text="Camera is stopped",
    font=("Arial", 18)
)
video_label.pack(fill="both", expand=True)

status_label = tk.Label(
    root,
    text="● CAMERA STOPPED",
    font=("Arial", 16, "bold"),
    bg="white",
    fg="red"
)
status_label.pack(pady=(12, 5))

result_label = tk.Label(
    root,
    text="Detection Result: Waiting",
    font=("Arial", 18, "bold"),
    bg="white",
    fg="black"
)
result_label.pack(pady=5)

count_label = tk.Label(
    root,
    text="Faces Detected: 0",
    font=("Arial", 14),
    bg="white",
    fg="black"
)
count_label.pack(pady=3)

mask_count_label = tk.Label(
    root,
    text="Mask: 0    |    No Mask: 0    |    Uncertain: 0",
    font=("Arial", 14),
    bg="white",
    fg="black"
)
mask_count_label.pack(pady=3)


# -------------------- START CAMERA --------------------
def start_camera():
    global camera, camera_running, tracks, frame_number

    if camera_running:
        return

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        messagebox.showerror(
            "Camera Error",
            "Unable to open webcam. Check whether another app is using it."
        )
        camera = None
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    tracks = []
    frame_number = 0
    camera_running = True

    status_label.config(
        text="● CAMERA RUNNING",
        fg="green"
    )

    start_button.config(state="disabled")
    update_camera()


# -------------------- STOP CAMERA --------------------
def stop_camera():
    global camera, camera_running, tracks

    camera_running = False

    if camera is not None:
        camera.release()
        camera = None

    tracks = []

    video_label.config(
        image="",
        text="Camera is stopped"
    )
    video_label.image = None

    status_label.config(
        text="● CAMERA STOPPED",
        fg="red"
    )

    result_label.config(
        text="Detection Result: Waiting",
        fg="black"
    )

    count_label.config("text", "Faces Detected: 0")
    mask_count_label.config(
        text="Mask: 0    |    No Mask: 0    |    Uncertain: 0"
    )

    start_button.config(state="normal")


# -------------------- PROCESS CAMERA FRAME --------------------
def update_camera():
    global frame_number

    if not camera_running or camera is None:
        return

    success, frame = camera.read()

    if not success:
        status_label.config(
            text="● CAMERA FRAME ERROR",
            fg="red"
        )
        stop_camera()
        return

    frame_number += 1

    # Mirror the camera image for a natural webcam preview.
    frame = cv2.flip(frame, 1)

    faces = detect_faces(frame)

    mask_count = 0
    no_mask_count = 0
    uncertain_count = 0
    face_results = []

    for (x, y, w, h) in faces:
        # Keep coordinates inside the frame.
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)

        if w <= 0 or h <= 0:
            continue

        face_roi = frame[y:y + h, x:x + w]

        if face_roi.size == 0:
            continue

        probabilities = predict_mask(face_roi)

        center = (x + w // 2, y + h // 2)
        result, confidence = get_smoothed_result(
            center,
            probabilities
        )

        if result == "WEARING MASK":
            color = (0, 200, 0)
            mask_count += 1
        elif result == "NOT WEARING MASK":
            color = (0, 0, 255)
            no_mask_count += 1
        else:
            color = (0, 165, 255)
            uncertain_count += 1

        label = f"{result} {confidence * 100:.1f}%"

        # Draw one box for each filtered face.
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        label_y = max(y - 10, 25)

        cv2.rectangle(
            frame,
            (x, label_y - 25),
            (x + min(w, 280), label_y + 3),
            color,
            -1
        )

        cv2.putText(
            frame,
            label,
            (x + 5, label_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        face_results.append(result)

    # Remove old tracks that have not been seen recently.
    tracks[:] = [
        track for track in tracks
        if frame_number - track["seen"] <= 12
    ]

    total_faces = len(faces)

    # Header inside the video.
    cv2.rectangle(
        frame,
        (0, 0),
        (frame.shape[1], 35),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"Faces Detected: {total_faces}",
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Update the GUI labels.
    count_label.config(
        text=f"Faces Detected: {total_faces}"
    )

    mask_count_label.config(
        text=(
            f"Mask: {mask_count}    |    "
            f"No Mask: {no_mask_count}    |    "
            f"Uncertain: {uncertain_count}"
        )
    )

    if total_faces == 0:
        result_label.config(
            text="Detection Result: No Face Detected",
            fg="black"
        )
    elif total_faces == 1:
        result_label.config(
            text=f"Detection Result: {face_results[0]}",
            fg=(
                "green" if face_results[0] == "WEARING MASK"
                else "red" if face_results[0] == "NOT WEARING MASK"
                else "#d98200"
            )
        )
    else:
        result_label.config(
            text=f"Detection Result: {total_faces} Faces Detected",
            fg="black"
        )

    # Convert OpenCV frame to Tkinter image.
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)

    image = image.resize((900, 500), Image.Resampling.LANCZOS)
    photo = ImageTk.PhotoImage(image=image)

    video_label.config(image=photo, text="")
    video_label.image = photo

    root.after(30, update_camera)


# -------------------- BUTTONS --------------------
button_frame = tk.Frame(root, bg="white")
button_frame.pack(pady=12)

start_button = tk.Button(
    button_frame,
    text="START CAMERA",
    font=("Arial", 13, "bold"),
    bg="green",
    fg="white",
    width=16,
    height=2,
    command=start_camera
)
start_button.grid(row=0, column=0, padx=10)

stop_button = tk.Button(
    button_frame,
    text="STOP CAMERA",
    font=("Arial", 13, "bold"),
    bg="red",
    fg="white",
    width=16,
    height=2,
    command=stop_camera
)
stop_button.grid(row=0, column=1, padx=10)

exit_button = tk.Button(
    root,
    text="EXIT",
    font=("Arial", 12, "bold"),
    bg="gray",
    fg="white",
    width=12,
    command=root.destroy
)
exit_button.pack(pady=(0, 15))


# -------------------- CLOSE WINDOW SAFELY --------------------
def on_close():
    stop_camera()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", on_close)
root.mainloop()