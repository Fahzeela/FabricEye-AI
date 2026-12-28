
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog

from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# STEP 1: Locate the processed dataset

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "processed"

TRAIN_DIR = DATA_DIR / "train"
VALIDATION_DIR = DATA_DIR / "validation"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# STEP 2: Convert original classes into two classes

def get_binary_label(class_name):

    if class_name.lower() == "defect free":
        return "no_defect"

    return "defect"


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


# STEP 4: Load dataset with binary labels

def load_dataset(folder):

    features_list = []
    labels_list = []

    class_folders = sorted(
        path for path in folder.iterdir()
        if path.is_dir()
    )

    for class_folder in class_folders:

        binary_label = get_binary_label(class_folder.name)

        print(
            f"Extracting: {class_folder.name} "
            f"-> {binary_label}"
        )

        images = sorted(
            file for file in class_folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in images:

            features = extract_hog_features(image_path)

            features_list.append(features)
            labels_list.append(binary_label)

    return np.array(features_list), np.array(labels_list)


# STEP 5: Load training data

print("\nLoading training data...")

X_train, y_train = load_dataset(TRAIN_DIR)

print("Training images:", len(y_train))


# STEP 6: Load validation data

print("\nLoading validation data...")

X_validation, y_validation = load_dataset(VALIDATION_DIR)

print("Validation images:", len(y_validation))


# STEP 7: Create binary SVM model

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


# STEP 8: Train model

print("\nTraining binary SVM model...")

model.fit(X_train, y_train)

print("Training completed!")


# STEP 9: Predict validation images

print("\nPredicting validation images...")

predictions = model.predict(X_validation)


# STEP 10: Evaluate model

accuracy = accuracy_score(y_validation, predictions)

print("\n==============================")
print("FABRICEYE BINARY MODEL RESULTS")
print("==============================")

print(f"Validation Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_validation,
        predictions,
        labels=["defect", "no_defect"],
        zero_division=0
    )
)


# STEP 11: Count missed defects

cm = confusion_matrix(
    y_validation,
    predictions,
    labels=["defect", "no_defect"]
)

false_negatives = cm[0, 1]
actual_defects = cm[0].sum()

print("\nConfusion Matrix:")
print(cm)

print("\nActual defective images:", actual_defects)
print("Missed defects (false negatives):", false_negatives)

if actual_defects > 0:
    missed_percentage = (
        false_negatives / actual_defects
    ) * 100

    print(
        f"Percentage of defects missed: "
        f"{missed_percentage:.2f}%"
    )
