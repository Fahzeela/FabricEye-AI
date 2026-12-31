
const imageInput = document.getElementById("imageInput");
const imagePreview = document.getElementById("imagePreview");
const previewContainer = document.getElementById("previewContainer");
const inspectButton = document.getElementById("inspectButton");
const message = document.getElementById("message");

const resultCard = document.getElementById("resultCard");
const resultStatus = document.getElementById("resultStatus");
const defectType = document.getElementById("defectType");
const explanation = document.getElementById("explanation");
const recommendation = document.getElementById("recommendation");

let selectedFile = null;
let previewUrl = null;


// STEP 1: Handle image selection

imageInput.addEventListener("change", () => {
    const file = imageInput.files[0];

    selectedFile = null;
    inspectButton.disabled = true;
    resultCard.hidden = true;

    message.textContent = "";
    message.style.color = "#b3261e";

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = null;
    }

    previewContainer.hidden = true;

    if (!file) {
        return;
    }

    const allowedTypes = ["image/jpeg", "image/png"];
    const allowedExtensions = [".jpg", ".jpeg", ".png"];

    const extension = file.name
        .toLowerCase()
        .slice(file.name.lastIndexOf("."));

    if (
        !allowedTypes.includes(file.type) ||
        !allowedExtensions.includes(extension)
    ) {
        message.textContent =
            "Please upload a JPG, JPEG or PNG image.";
        return;
    }

    if (file.size > 5 * 1024 * 1024) {
        message.textContent =
            "Image size must not exceed 5 MB.";
        return;
    }

    if (file.size === 0) {
        message.textContent =
            "The selected image is empty.";
        return;
    }

    selectedFile = file;

    previewUrl = URL.createObjectURL(file);

    imagePreview.src = previewUrl;

    previewContainer.hidden = false;
    inspectButton.disabled = false;
});


// STEP 2: Send image to FastAPI for inspection

inspectButton.addEventListener("click", async () => {

    if (!selectedFile) {
        message.style.color = "#b3261e";
        message.textContent =
            "Please select an image first.";
        return;
    }

    const formData = new FormData();

    formData.append("file", selectedFile);

    // Disable both controls while inspection is running
    imageInput.disabled = true;
    inspectButton.disabled = true;

    message.style.color = "#333333";
    message.textContent = "Inspecting fabric image...";

    resultCard.hidden = true;

    try {

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Image inspection failed."
            );
        }

        const report = data.inspection_report;

        // Display PASS or FAIL
        resultStatus.textContent = report.result;

        resultStatus.className =
            report.result === "PASS" ? "pass" : "fail";

        // Display prediction and inspection report
        defectType.textContent = data.predicted_class;

        explanation.textContent = report.explanation;

        recommendation.textContent =
            report.recommendation;

        resultCard.hidden = false;

        // Display success message in green
        message.style.color = "#16803c";

        message.textContent =
            "Inspection completed successfully.";

    } catch (error) {

        message.style.color = "#b3261e";

        if (
            error instanceof TypeError ||
            error.message === "Failed to fetch"
        ) {
            message.textContent =
                "Unable to connect to the FabricEye API";
        } else {
            message.textContent =
                error.message || "Image inspection failed.";
        }

    } finally {

        // Re-enable controls after inspection finishes
        imageInput.disabled = false;
        inspectButton.disabled = false;
    }
});
