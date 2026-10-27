import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np

# ============================================================
# 1. SETTINGS
# ============================================================

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

model = load_model("Model/face_mask_cnn.keras")

print("\nTrained CNN model loaded successfully!")

# ============================================================
# 3. LOAD VALIDATION DATA
# ============================================================

test_dataset = tf.keras.utils.image_dataset_from_directory(
    "Dataset",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = test_dataset.class_names

print("Classes:", class_names)

# ============================================================
# 4. TEST MODEL
# ============================================================

loss, accuracy = model.evaluate(
    test_dataset,
    verbose=1
)

print("\n================================")
print("MODEL TEST RESULTS")
print("================================")

print(f"Test Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy * 100:.2f}%")

print("================================")

# ============================================================
# 5. SAMPLE PREDICTIONS
# ============================================================

print("\nSample Predictions:")

for images, labels in test_dataset.take(1):

    predictions = model.predict(
        images,
        verbose=0
    )

    for i in range(min(10, len(images))):

        predicted_class = np.argmax(predictions[i])

        confidence = (
            predictions[i][predicted_class] * 100
        )

        actual_class = labels[i].numpy()

        print(
            f"Image {i + 1}: "
            f"Actual = {class_names[actual_class]}, "
            f"Predicted = {class_names[predicted_class]}, "
            f"Confidence = {confidence:.2f}%"
        )