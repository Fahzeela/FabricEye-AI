
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from skimage.feature import hog

from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# STEP 1: Locate the project and dataset

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "processed"

TRAIN_DIR = DATA_DIR / "train"
VALIDATION_DIR = DATA_DIR / "validation"

# Folder and file to save the trained model
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "fabriceye_hog_svm.joblib"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# STEP 2: Define the HOG feature extractor

def extract_hog_features(image_path):

    with Image.open(image_path) as image:

        # Convert image to grayscale
        image = image.convert("L")

        # Convert image into a NumPy array
        image_array = np.array(image)

        # Extract HOG features
        features = hog(
            image_array,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

    return features


# STEP 3: Load images and extract features

def load_dataset(folder):

    features_list = []
    labels_list = []

    class_folders = sorted(
        path for path in folder.iterdir()
        if path.is_dir()
    )

    for class_folder in class_folders:

        print("Extracting:", class_folder.name)

        images = sorted(
            file for file in class_folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in images:

            features = extract_hog_features(image_path)

            features_list.append(features)
            labels_list.append(class_folder.name)

    return np.array(features_list), np.array(labels_list)


# STEP 4: Extract training features

print("\nExtracting training features...")

X_train, y_train = load_dataset(TRAIN_DIR)

print("Training feature shape:", X_train.shape)
print("Training labels:", len(y_train))


# STEP 5: Extract validation features

print("\nExtracting validation features...")

X_validation, y_validation = load_dataset(VALIDATION_DIR)

print("Validation feature shape:", X_validation.shape)
print("Validation labels:", len(y_validation))


# STEP 6: Create the SVM model

print("\nCreating SVM model...")

model = make_pipeline(
    StandardScaler(),
    LinearSVC(
        class_weight="balanced",
        random_state=42,
        max_iter=30000,
        dual="auto",
        tol=1e-3
    )
)


# STEP 7: Train the model

print("\nTraining the SVM model...")

model.fit(X_train, y_train)

print(
    "Training iterations:",
    model.named_steps["linearsvc"].n_iter_
)

print("Training completed!")


# STEP 8: Save the trained model using Joblib

print("\nSaving the trained model...")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

print(f"Trained model saved successfully at: {MODEL_PATH}")


# STEP 9: Predict validation images

print("\nPredicting validation images...")

predictions = model.predict(X_validation)


# STEP 10: Evaluate model performance

accuracy = accuracy_score(y_validation, predictions)

print("\n==============================")
print("FABRICEYE HOG + SVM RESULTS")
print("==============================")

print(f"Validation Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_validation,
        predictions,
        zero_division=0
    )
)


# STEP 11: Create confusion matrix

class_names = sorted(set(y_validation))

cm = confusion_matrix(
    y_validation,
    predictions,
    labels=class_names
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(11, 9))

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45,
    colorbar=False
)

plt.title("FabricEye AI - HOG + SVM Confusion Matrix")
plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "svm_confusion_matrix.png",
    dpi=150
)

plt.show()

print("Confusion matrix saved successfully!")
print("\nBaseline experiment completed!")
