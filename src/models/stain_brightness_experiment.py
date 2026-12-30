
from pathlib import Path

import numpy as np
from PIL import Image

from skimage.feature import hog

from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report


# STEP 1: Locate project and datasets

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data" / "processed"

TRAIN_DIR = DATA_DIR / "train"
VALIDATION_DIR = DATA_DIR / "validation"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# STEP 2: Extract original HOG and additional brightness features

def extract_features(image_path):

    with Image.open(image_path) as image:

        # Convert image to grayscale
        image = image.convert("L")

        # Convert image into NumPy array
        image_array = np.array(image)

        # Original HOG features
        hog_features = hog(
            image_array,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        # Brightness mean
        brightness_mean = image_array.mean() / 255.0

        # Brightness standard deviation
        brightness_std = image_array.std() / 255.0

        # Brightness histogram with 16 bins
        histogram, _ = np.histogram(
            image_array,
            bins=16,
            range=(0, 256)
        )

        # Normalize histogram
        histogram = histogram / histogram.sum()

        # Combine brightness features
        brightness_features = np.concatenate([
            [brightness_mean, brightness_std],
            histogram
        ])

        # Combine HOG and brightness features
        enhanced_features = np.concatenate([
            hog_features,
            brightness_features
        ])

    return hog_features, enhanced_features


# STEP 3: Load dataset

def load_dataset(folder):

    hog_features_list = []
    enhanced_features_list = []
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

            hog_features, enhanced_features = extract_features(
                image_path
            )

            hog_features_list.append(hog_features)
            enhanced_features_list.append(enhanced_features)
            labels_list.append(class_folder.name)

    return (
        np.array(hog_features_list),
        np.array(enhanced_features_list),
        np.array(labels_list)
    )


# STEP 4: Extract training features

print("\nExtracting training features...")

X_train_hog, X_train_enhanced, y_train = load_dataset(TRAIN_DIR)

print("Training images:", len(y_train))
print("HOG feature shape:", X_train_hog.shape)
print("Enhanced feature shape:", X_train_enhanced.shape)


# STEP 5: Extract validation features

print("\nExtracting validation features...")

X_val_hog, X_val_enhanced, y_validation = load_dataset(VALIDATION_DIR)

print("Validation images:", len(y_validation))


# STEP 6: Create two identical SVM models

def create_model():

    return make_pipeline(
        StandardScaler(),
        LinearSVC(
            class_weight="balanced",
            random_state=42,
            max_iter=30000,
            dual="auto",
            tol=1e-3
        )
    )


# STEP 7: Train baseline HOG model

print("\nTraining baseline HOG model...")

baseline_model = create_model()

baseline_model.fit(X_train_hog, y_train)

baseline_predictions = baseline_model.predict(X_val_hog)

print("Baseline training completed!")


# STEP 8: Train enhanced HOG + brightness model

print("\nTraining enhanced HOG + brightness model...")

enhanced_model = create_model()

enhanced_model.fit(X_train_enhanced, y_train)

enhanced_predictions = enhanced_model.predict(X_val_enhanced)

print("Enhanced training completed!")


# STEP 9: Compare model results

def show_results(model_name, y_true, predictions):

    accuracy = accuracy_score(y_true, predictions)

    report = classification_report(
        y_true,
        predictions,
        output_dict=True,
        zero_division=0
    )

    print("\n================================")
    print(model_name)
    print("================================")

    print(f"Validation Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            predictions,
            zero_division=0
        )
    )

    if "stain" in report:

        print("STAIN RESULTS:")

        print(
            f"Stain Precision: "
            f"{report['stain']['precision'] * 100:.2f}%"
        )

        print(
            f"Stain Recall: "
            f"{report['stain']['recall'] * 100:.2f}%"
        )


# STEP 10: Display comparison

show_results(
    "BASELINE MODEL: HOG",
    y_validation,
    baseline_predictions
)

show_results(
    "ENHANCED MODEL: HOG + BRIGHTNESS",
    y_validation,
    enhanced_predictions
)


# STEP 11: Final comparison

baseline_report = classification_report(
    y_validation,
    baseline_predictions,
    output_dict=True,
    zero_division=0
)

enhanced_report = classification_report(
    y_validation,
    enhanced_predictions,
    output_dict=True,
    zero_division=0
)

print("\n================================")
print("STAIN DETECTION COMPARISON")
print("================================")

print(
    f"Baseline stain precision: "
    f"{baseline_report['stain']['precision'] * 100:.2f}%"
)

print(
    f"Enhanced stain precision: "
    f"{enhanced_report['stain']['precision'] * 100:.2f}%"
)

print(
    f"Baseline stain recall: "
    f"{baseline_report['stain']['recall'] * 100:.2f}%"
)

print(
    f"Enhanced stain recall: "
    f"{enhanced_report['stain']['recall'] * 100:.2f}%"
)

print("\nExperiment completed!")
