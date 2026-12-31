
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

imageInput.addEventListener("change", () => {
    const file = imageInput.files[0];

    selectedFile = null;
    inspectButton.disabled = true;
    resultCard.hidden = true;
    message.textContent = "";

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
    const extension = file.name.toLowerCase().slice(file.name.lastIndexOf("."));

    if (!allowedTypes.includes(file.type) ||
        !allowedExtensions.includes(extension)) {
        message.textContent = "Please upload a JPG, JPEG or PNG image.";
        return;
    }

    if (file.size > 5 * 1024 * 1024) {
        message.textContent = "Image size must not exceed 5 MB.";
        return;
    }

    if (file.size === 0) {
        message.textContent = "The selected image is empty.";
        return;
    }

    selectedFile = file;
    previewUrl = URL.createObjectURL(file);

    imagePreview.src = previewUrl;
    previewContainer.hidden = false;
    inspectButton.disabled = false;
});

inspectButton.addEventListener("click", async () => {
    if (!selectedFile) {
        message.textContent = "Please select an image first.";
        return;
    }

    const formData = new FormData();
    formData.append("file", selectedFile);

    inspectButton.disabled = true;
    message.textContent = "Inspecting fabric image...";
    resultCard.hidden = true;

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Image inspection failed.");
        }

        const report = data.inspection_report;

        resultStatus.textContent = report.result;
        resultStatus.className =
            report.result === "PASS" ? "pass" : "fail";

        defectType.textContent = data.predicted_class;
        explanation.textContent = report.explanation;
        recommendation.textContent = report.recommendation;

        resultCard.hidden = false;
        message.textContent = "Inspection completed successfully.";

    } catch (error) {
        message.textContent =
            error.message || "Unable to connect to the FabricEye API.";
    } finally {
        inspectButton.disabled = false;
    }
});
