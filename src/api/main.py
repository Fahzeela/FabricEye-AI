
from pathlib import Path
from io import BytesIO

import joblib
import numpy as np

from PIL import Image, UnidentifiedImageError
from skimage.feature import hog

from fastapi import FastAPI, UploadFile, File, HTTPException


# STEP 1: Locate the project and trained model

PROJECT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_DIR / "models" / "fabriceye_hog_svm.joblib"


# STEP 2: Create FastAPI application

app = FastAPI(
    title="FabricEye API",
    description="Fabric defect detection using a trained HOG + SVM model",
    version="1.0"
)


# STEP 3: Load the trained model

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("FabricEye model loaded successfully!")


# STEP 4: Extract HOG features from uploaded image

def extract_hog_features(image):

    # Convert to grayscale and resize to training dimensions
    image = image.convert("L")
    image = image.resize((224, 224))

    image_array = np.array(image)

    features = hog(
        image_array,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features.reshape(1, -1)


# STEP 5: Health check endpoint

@app.get("/")
def home():

    return {
        "message": "Welcome to FabricEye API",
        "status": "running"
    }


@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": model is not None
    }


# STEP 6: Image upload and prediction endpoint

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):

    # Check file extension
    allowed_extensions = {".jpg", ".jpeg", ".png"}

    file_extension = Path(file.filename or "").suffix.lower()

    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are allowed"
        )

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty"
            )

        # Open uploaded image
        image = Image.open(BytesIO(image_bytes))

        # Extract features
        features = extract_hog_features(image)

        # Predict defect class
        prediction = model.predict(features)[0]

        # Determine inspection status
        if prediction == "defect free":
            status = "NO DEFECT"
        else:
            status = "DEFECT DETECTED"

        return {
            "filename": file.filename,
            "predicted_class": str(prediction),
            "inspection_status": status
        }

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image"
        )

    finally:
        await file.close()
