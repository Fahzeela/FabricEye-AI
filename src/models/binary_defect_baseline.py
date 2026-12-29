
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from skimage.feature import hog

from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# STEP 1: Locate the processed dataset

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "processed"

TRAIN_DIR = DATA_DIR / "train"
VALIDATION_DIR = DATA_DIR / "validation"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# STEP 2: Convert 9 original classes into 2 classes

def get_binary_label(class_name):

    if class_name.lower() == "defect free":
        return "no_defect"

    return "defect"


# STEP 3: Extract HOG features from an image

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


# STEP 4: Load images, labels and original class names

def load_dataset(folder):

    features_list = []
    labels_list = []
    image_paths = []
    original_classes = []

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {folder}"
        )

    class_folders = sorted(
        path for path in folder.iterdir()
        if path.is_dir()
    )

    if not class_folders:
        raise ValueError(
            f"No class folders found in: {folder}"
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
            image_paths.append(image_path)
            original_classes.append(class_folder.name)

    if not features_list:
        raise ValueError(
            f"No supported images found in: {folder}"
        )

    return (
        np.array(features_list),
        np.array(labels_list),
        image_paths,
        original_classes
    )


# STEP 5: Load training data

print("\n==============================")
print("LOADING TRAINING DATA")
print("==============================")

X_train, y_train, train_paths, train_classes = load_dataset(
    TRAIN_DIR
)

print("\nTraining feature shape:", X_train.shape)
print("Training images:", len(y_train))


# STEP 6: Load validation data

print("\n==============================")
print("LOADING VALIDATION DATA")
print("==============================")

X_validation, y_validation, validation_paths, validation_classes = load_dataset(
    VALIDATION_DIR
)

print("\nValidation feature shape:", X_validation.shape)
print("Validation images:", len(y_validation))


# STEP 7: Create the binary SVM model

print("\nCreating binary SVM model...")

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


# STEP 8: Train the model

print("\nTraining binary SVM model...")

model.fit(X_train, y_train)
# Check training accuracy
train_predictions = model.predict(X_train)

train_accuracy = accuracy_score(
    y_train,
    train_predictions
)

print(f"Training Accuracy: {train_accuracy * 100:.2f}%")
print("Training iterations:",
      model.named_steps["linearsvc"].n_iter_)

print("Training completed!")


# STEP 9: Predict validation images

print("\nPredicting validation images...")

predictions = model.predict(X_validation)


# STEP 10: Evaluate model performance

accuracy = accuracy_score(
    y_validation,
    predictions
)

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


# STEP 11: Generate confusion matrix

class_names = ["defect", "no_defect"]

cm = confusion_matrix(
    y_validation,
    predictions,
    labels=class_names
)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(7, 6))

display.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

plt.title("FabricEye AI - Binary HOG + SVM")
plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "binary_confusion_matrix.png",
    dpi=150
)

plt.show()

print("\nBinary confusion matrix saved successfully!")


# STEP 12: Identify missed defective images

# Actual defect predicted as no_defect = False Negative

false_negative_indices = np.where(
    (y_validation == "defect") &
    (predictions == "no_defect")
)[0]

actual_defects = np.sum(y_validation == "defect")

false_negatives = len(false_negative_indices)

print("\n==============================")
print("MISSED DEFECT IMAGES")
print("==============================")

for index in false_negative_indices:

    print("\nImage path:", validation_paths[index])

    print(
        "Original defect type:",
        validation_classes[index]
    )

print("\n==============================")
print("MISSED DEFECT SUMMARY")
print("==============================")

print("Actual defective images:", actual_defects)

print("Missed defects:", false_negatives)

if actual_defects > 0:

    missed_percentage = (
        false_negatives / actual_defects
    ) * 100

    print(
        f"Percentage of defects missed: "
        f"{missed_percentage:.2f}%"
    )

    detected_defects = actual_defects - false_negatives

    print(
        "Correctly detected defects:",
        detected_defects
    )

print("\nBinary experiment completed!")
