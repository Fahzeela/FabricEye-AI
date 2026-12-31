
from fastapi.testclient import TestClient
from io import BytesIO
from PIL import Image

from src.api.main import app

client = TestClient(app)


# Test 1: Home endpoint - webpage opens
def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "FabricEye" in response.text


# Test 2: Health endpoint
def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


# Test 3: Valid image upload
def test_predict_valid_image():
    image = Image.new("RGB", (224, 224), color="white")

    image_bytes = BytesIO()
    image.save(image_bytes, format="JPEG")
    image_bytes.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", image_bytes, "image/jpeg")}
    )

    assert response.status_code == 200
    assert "predicted_class" in response.json()
    assert "inspection_status" in response.json()


# Test 4: Reject invalid file
def test_predict_invalid_file():
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"Hello World", "text/plain")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Only JPG, JPEG and PNG images are allowed"
    )


# Test 5: Reject empty image
def test_predict_empty_file():
    response = client.post(
        "/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded image is empty"


# Test 6: Inspection report is generated
def test_inspection_report():
    image = Image.new("RGB", (224, 224), color="white")

    image_bytes = BytesIO()
    image.save(image_bytes, format="JPEG")
    image_bytes.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", image_bytes, "image/jpeg")}
    )

    assert response.status_code == 200

    data = response.json()

    assert "inspection_report" in data
    assert data["inspection_report"]["result"] in ["PASS", "FAIL"]
    assert "defect_type" in data["inspection_report"]
    assert "explanation" in data["inspection_report"]
    assert "recommendation" in data["inspection_report"]


# Test 7: Reject damaged image
def test_predict_damaged_image():
    image = Image.new("RGB", (224, 224), color="white")

    image_bytes = BytesIO()
    image.save(image_bytes, format="JPEG")

    damaged_bytes = image_bytes.getvalue()
    damaged_bytes = damaged_bytes[:len(damaged_bytes) // 2]

    response = client.post(
        "/predict",
        files={
            "file": (
                "damaged.jpg",
                damaged_bytes,
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 400


# Test 8: Reject image larger than 5 MB
def test_predict_large_image():
    large_image = b"A" * (5 * 1024 * 1024 + 1)

    response = client.post(
        "/predict",
        files={
            "file": (
                "large.jpg",
                large_image,
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "Image size must not exceed 5 MB"
    )
