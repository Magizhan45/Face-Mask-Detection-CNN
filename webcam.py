import cv2
import numpy as np
import tensorflow as tf

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "Model/face_mask_cnn.keras"

# ============================================================
# LOAD CNN MODEL
# ============================================================

model = tf.keras.models.load_model(MODEL_PATH)

print("CNN model loaded successfully!")

# Model input size
IMG_HEIGHT = model.input_shape[1]
IMG_WIDTH = model.input_shape[2]

print("Model input size:", IMG_WIDTH, "x", IMG_HEIGHT)

# ============================================================
# LOAD FACE DETECTOR
# ============================================================

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_detector.empty():
    print("ERROR: Face detector could not be loaded.")
    exit()

print("Face detector loaded successfully!")

# ============================================================
# CLASS NAMES
# ============================================================

# IMPORTANT:
# image_dataset_from_directory sorts folders alphabetically.
#
# with_mask    -> class 0
# without_mask -> class 1

CLASS_NAMES = {
    0: "MASK",
    1: "NO MASK"
}

# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_mask(face):

    if face is None or face.size == 0:
        return "UNKNOWN", 0.0, (255, 255, 255)

    # --------------------------------------------------------
    # Convert BGR -> RGB
    # --------------------------------------------------------

    face_rgb = cv2.cvtColor(
        face,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # Resize to CNN input size
    # --------------------------------------------------------

    face_resized = cv2.resize(
        face_rgb,
        (IMG_WIDTH, IMG_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    # --------------------------------------------------------
    # Convert to float32
    #
    # DO NOT divide by 255.
    #
    # The trained CNN already contains:
    # layers.Rescaling(1.0 / 255)
    # --------------------------------------------------------

    face_array = np.asarray(
        face_resized,
        dtype=np.float32
    )

    face_array = np.expand_dims(
        face_array,
        axis=0
    )

    # --------------------------------------------------------
    # CNN prediction
    # --------------------------------------------------------

    prediction = model.predict(
        face_array,
        verbose=0
    )[0]

    # Class with highest probability
    class_id = int(np.argmax(prediction))

    confidence = float(
        prediction[class_id] * 100
    )

    # --------------------------------------------------------
    # CLASS MAPPING
    # --------------------------------------------------------

    if class_id == 0:

        label = "MASK"
        color = (0, 255, 0)

    else:

        label = "NO MASK"
        color = (0, 0, 255)

    return label, confidence, color


# ============================================================
# START CAMERA
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("ERROR: Could not open camera.")
    exit()

# Camera resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera started!")
print("Press Q to exit.")

# ============================================================
# MAIN LOOP
# ============================================================


while True:

    success, frame = camera.read()

    if not success:

        print("ERROR: Could not read camera frame.")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # --------------------------------------------------------
    # GRAYSCALE FOR FACE DETECTION
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Improve contrast
    gray = cv2.equalizeHist(gray)

    # --------------------------------------------------------
    # DETECT ALL FACES
    # --------------------------------------------------------

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.03,
        minNeighbors=3,
        minSize=(50, 80)
    )

    # --------------------------------------------------------
    # PROCESS EVERY FACE
    # --------------------------------------------------------

    for (x, y, w, h) in faces:

        # ----------------------------------------------------
        # Add a small padding around face
        # ----------------------------------------------------

        padding = int(0.10 * w)

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)

        x2 = min(
            frame.shape[1],
            x + w + padding
        )

        y2 = min(
            frame.shape[0],
            y + h + padding
        )

        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            continue

        # ----------------------------------------------------
        # PREDICT MASK
        # ----------------------------------------------------

        label, confidence, color = predict_mask(face)

        # ----------------------------------------------------
        # DRAW FACE BOX
        # ----------------------------------------------------

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        # ----------------------------------------------------
        # LABEL
        # ----------------------------------------------------

        text = f"{label}: {confidence:.1f}%"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2

        (
            text_width,
            text_height
        ), baseline = cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness
        )

        # Put label above face
        label_top = max(
            0,
            y1 - text_height - 15
        )

        # Background rectangle
        cv2.rectangle(
            frame,
            (
                x1,
                label_top
            ),
            (
                x1 + text_width + 12,
                label_top + text_height + 12
            ),
            color,
            -1
        )

        # White text
        cv2.putText(
            frame,
            text,
            (
                x1 + 6,
                label_top + text_height + 3
            ),
            font,
            font_scale,
            (255, 255, 255),
            thickness
        )

    # ========================================================
    # FACE COUNT
    # ========================================================

    cv2.putText(
        frame,
        f"Faces Detected: {len(faces)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "Face Mask Detection - CNN",
        frame
    )

    # ========================================================
    # EXIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

camera.release()

cv2.destroyAllWindows()

print("Camera stopped.")