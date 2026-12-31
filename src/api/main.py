
from pathlib import Path
from io import BytesIO

import joblib
import numpy as np

from PIL import Image, ImageOps
from skimage.feature import hog

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


# STEP 1: Project and model settings

PROJECT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_DIR / "models" / "fabriceye_hog_svm.joblib"

FRONTEND_DIR = PROJECT_DIR / "frontend"

MAX_UPLOAD_SIZE = 5 * 1024 * 1024  # 5 MB

IMAGE_SIZE = (224, 224)


# STEP 2: Create FastAPI application

app = FastAPI(
    title="FabricEye API",
    description="Fabric defect detection and inspection reporting",
    version="1.0"
)


# STEP 3: Load trained model

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("FabricEye model loaded successfully!")


# STEP 4: Extract HOG features

def extract_hog_features(image):

    image = image.convert("RGB")

    image = ImageOps.pad(
        image,
        IMAGE_SIZE,
        method=Image.Resampling.LANCZOS,
        color=(128, 128, 128)
    )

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


# STEP 5: Serve frontend files

app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR),
    name="static"
)


# STEP 6: Home endpoint - display FabricEye webpage

@app.get("/")
def home():

    return FileResponse(FRONTEND_DIR / "index.html")


# STEP 7: Health endpoint

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": model is not None
    }


# STEP 8: Image prediction and inspection report

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):

    try:

        # Check allowed file extensions
        allowed_extensions = {".jpg", ".jpeg", ".png"}

        file_extension = Path(file.filename or "").suffix.lower()

        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail="Only JPG, JPEG and PNG images are allowed"
            )

        # Read maximum 5 MB plus one byte
        image_bytes = await file.read(MAX_UPLOAD_SIZE + 1)

        # Check file size
        if len(image_bytes) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image size must not exceed 5 MB"
            )

        # Check empty file
        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty"
            )

        # Only image-processing steps are inside this try
        try:

            # Open image
            image = Image.open(BytesIO(image_bytes))

            # Fully load image data
            image.load()

            # Extract HOG features
            features = extract_hog_features(image)

        except Exception as exc:

            raise HTTPException(
                status_code=400,
                detail="Unable to process the uploaded image"
            ) from exc

        # Model prediction is outside image-processing try
        prediction = str(model.predict(features)[0])

        # Generate inspection report
        if prediction == "defect free":

            status = "NO DEFECT"

            inspection_report = {
                "result": "PASS",
                "defect_type": "none",
                "explanation": (
                    "The model predicted that no fabric defect is present."
                ),
                "recommendation": (
                    "No defect was predicted. Continue with normal quality checks."
                )
            }

        else:

            status = "DEFECT DETECTED"

            inspection_report = {
                "result": "FAIL",
                "defect_type": prediction,
                "explanation": (
                    f"The model detected a possible {prediction} defect."
                ),
                "recommendation": (
                    "Review the fabric image and inspect the suspected defect."
                )
            }

        return {
            "filename": file.filename,
            "predicted_class": prediction,
            "inspection_status": status,
            "inspection_report": inspection_report
        }

    finally:

        await file.close()
