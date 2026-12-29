
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog


# STEP 1: Locate project and saved model

PROJECT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_DIR / "models" / "fabriceye_hog_svm.joblib"

# Change this to the image you want to inspect
IMAGE_PATH = PROJECT_DIR / "data" / "processed" / "validation" / "stain" / "image_00004.jpg"


# STEP 2: Extract HOG features from one image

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

    return features.reshape(1, -1)


# STEP 3: Load the saved model

print("\nLoading trained FabricEye model...")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# STEP 4: Check image

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")


# STEP 5: Predict image

print("\nExtracting image features...")

features = extract_hog_features(IMAGE_PATH)

print("Predicting fabric defect...")

prediction = model.predict(features)[0]


# STEP 6: Display result

print("\n==============================")
print("FABRICEYE INSPECTION RESULT")
print("==============================")

print("Image:", IMAGE_PATH.name)
print("Predicted class:", prediction)

if prediction == "defect free":
    print("Inspection status: NO DEFECT")
else:
    print("Inspection status: DEFECT DETECTED")

print("==============================")
