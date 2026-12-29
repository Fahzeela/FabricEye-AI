
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from skimage.feature import hog

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# STEP 1: Locate project files

PROJECT_DIR = Path(__file__).resolve().parents[2]

TEST_DIR = PROJECT_DIR / "data" / "processed" / "test"

MODEL_PATH = PROJECT_DIR / "models" / "fabriceye_hog_svm.joblib"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# STEP 2: Load the saved model

print("Loading trained FabricEye model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# STEP 3: Extract HOG features

def extract_hog_features(image_path):

    with Image.open(image_path) as image:

        image = image.convert("L")
        image_array = np.array(image)

        features = hog(
            image_array,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

    return features


# STEP 4: Load untouched test dataset

if not TEST_DIR.exists():
    raise FileNotFoundError(f"Test dataset not found: {TEST_DIR}")

X_test = []
y_test = []

class_folders = sorted(
    path for path in TEST_DIR.iterdir()
    if path.is_dir()
)

for class_folder in class_folders:

    print("Processing:", class_folder.name)

    images = sorted(
        file for file in class_folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image_path in images:

        features = extract_hog_features(image_path)

        X_test.append(features)
        y_test.append(class_folder.name)


if not X_test:
    raise ValueError("No test images found!")


X_test = np.array(X_test)
y_test = np.array(y_test)


# STEP 5: Predict test images

print("\nPredicting test images...")

predictions = model.predict(X_test)


# STEP 6: Calculate final performance

accuracy = accuracy_score(y_test, predictions)

report = classification_report(
    y_test,
    predictions,
    labels=model.classes_,
    zero_division=0
)

print("\n================================")
print("FABRICEYE FINAL TEST RESULTS")
print("================================")

print("Total test images:", len(y_test))
print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(report)


# STEP 7: Save classification report

report_path = PROJECT_DIR / "final_test_report.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("FABRICEYE FINAL TEST RESULTS\n")
    file.write("============================\n")
    file.write(f"Total test images: {len(y_test)}\n")
    file.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write(report)

print("Report saved:", report_path)


# STEP 8: Create confusion matrix

cm = confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

fig, ax = plt.subplots(figsize=(12, 9))

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    colorbar=False
)

plt.title("FabricEye - Final Test Confusion Matrix")
plt.tight_layout()

matrix_path = PROJECT_DIR / "final_test_confusion_matrix.png"

plt.savefig(matrix_path, dpi=150)

plt.close(fig)

print("Confusion matrix saved:", matrix_path)

print("\nFinal evaluation completed!")
