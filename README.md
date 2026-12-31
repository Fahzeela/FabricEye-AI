FabricEye AI – Fabric Defect Detection System

FabricEye is an AI-powered fabric inspection application that uses a Histogram of Oriented Gradients (HOG) feature extractor and a Linear Support Vector Machine (SVM) to classify fabric images into defect categories.

The application provides a web interface where users can upload an image and receive an inspection result, including a PASS or FAIL status, predicted defect type, explanation, and recommendation.

1. Project Features

Multi-class fabric defect classification.

HOG feature extraction.

Linear SVM machine-learning model.

Image upload through a web interface.

Automated inspection report.

Image validation and upload size restrictions.

FastAPI backend.

Automated API tests using pytest.

2. Technologies Used

Python 3.12

NumPy

Pillow

scikit-image

scikit-learn

Joblib

FastAPI

Uvicorn

HTML, CSS and JavaScript

Pytest

3. Project Structure

FabricEye-AI/
│
├── data/
│   ├── raw/
│   │   ├── Dataset/
│   │   │   ├── Broken stitch/
│   │   │   ├── Needle mark/
│   │   │   ├── Pinched fabric/
│   │   │   └── ... other class folders
│   │   └── README.md
│   │
│   └── processed/
│       ├── train/
│       ├── validation/
│       └── test/
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── models/
│   └── fabriceye_hog_svm.joblib
│
├── src/
│   ├── api/
│   │   └── main.py
│   ├── data/
│   │   ├── dataset_exploration.py
│   │   ├── dataset_visualization.py
│   │   ├── prepare_dataset.py
│   │   └── verify_processed_dataset.py
│   ├── models/
│   │   ├── binary_defect_baseline.py
│   │   ├── evaluate_model.py
│   │   ├── hog_svm_baseline.py
│   │   ├── predict_image.py
│   │   └── stain_brightness_experiment.py
│   └── tests/
│       └── test_api.py
│
├── requirements.txt
└── README.md

The data/processed/ and trained model files are generated during setup and training.

4. Installation and Setup

Step 1: Clone the repository

git clone https://github.com/Fahzeela/FabricEye-AI.git
cd FabricEye-AI

Step 2: Install Python

Install Python 3.12.

Check the installed version:

python --version

Step 3: Create a virtual environment

Windows PowerShell:

python -m venv .venv

Activate it:

.\.venv\Scripts\Activate.ps1

Step 4: Install required packages

Upgrade pip:

python -m pip install --upgrade pip

Install the project dependencies:

pip install -r requirements.txt

5. Dataset Download and Preparation

Dataset information

Dataset: Multi-Class Fabric Defect Detection Dataset

Source: Kaggle

Download Fabric Defect Detection Dataset

The dataset description states that it contains 3,067 images.

Download instructions

Open the Kaggle dataset link.

Download the dataset archive.

Extract the downloaded archive.

Locate the individual defect-class folders.

Place those class folders directly inside:

data/raw/Dataset/

The expected structure is:

data/
└── raw/
    └── Dataset/
        ├── Broken stitch/
        ├── Needle mark/
        ├── Pinched fabric/
        ├── defect free/
        ├── hole/
        ├── horizontal/
        ├── lines/
        ├── stain/
        └── Vertical/

Make sure the class folders are directly inside Dataset, rather than nested inside another extracted folder.

Important: Keep the original dataset images unchanged.

Dataset preprocessing

Run:

python -m src.data.prepare_dataset

This script:

Reads images from data/raw/Dataset.

Converts images to RGB.

Resizes images to 224 × 224 pixels.

Splits the images into training, validation and testing sets.

Saves the processed images under data/processed/.

The split is:

Dataset

Percentage

Training

70%

Validation

15%

Testing

15%

6. Model Training

After preprocessing, train the HOG + SVM model.

Run:

python -m src.models.hog_svm_baseline

The training script performs these steps:

Loads the processed training and validation images.

Converts images to grayscale.

Extracts HOG features.

Scales the features using StandardScaler.

Creates a Linear SVM classifier.

Trains the classifier using training images.

Predicts validation images.

Calculates validation accuracy and classification metrics.

Saves the trained model using Joblib.

The trained model is saved at:

models/fabriceye_hog_svm.joblib

7. Model Evaluation

To evaluate the trained model using the separate test dataset, run:

python -m src.models.evaluate_model

This script:

Loads the saved model.

Processes the test images.

Predicts the defect classes.

Calculates test accuracy.

Generates a classification report.

Creates a confusion matrix.

Generated evaluation files:

final_test_report.txt
final_test_confusion_matrix.png

8. Run the FabricEye Application

Make sure the trained model exists before starting the application.

Start the FastAPI server:

python -m uvicorn src.api.main:app --reload

Open the application in your browser:

http://127.0.0.1:8000

FastAPI documentation is available at:

http://127.0.0.1:8000/docs

Health check:

http://127.0.0.1:8000/health

How to inspect fabric

Open the FabricEye web application.

Select a fabric image.

Click the Inspect button.

Wait for the prediction.

View the inspection report.

The report displays:

PASS or FAIL result.

Predicted defect category.

Explanation of the prediction.

Recommended action.

Supported upload formats: JPG, JPEG and PNG.

Maximum upload size: 5 MB.

9. Run Automated Tests

Make sure the trained model has been generated.

Run the test suite:

python -m pytest -v

The tests cover:

Home page availability.

Health endpoint.

Valid image upload.

Invalid file rejection.

Empty image rejection.

Inspection report generation.

Damaged image rejection.

Oversized image rejection.

Expected result:

======================== 8 passed ========================

10. Model Results

The reported final test evaluation:

Metric

Result

Model

HOG + Linear SVM

Test images

469

Test accuracy

92.75%

Classes

9

The model classifies these fabric categories:

Broken stitch

Needle mark

Pinched fabric

Vertical

defect free

hole

horizontal

lines

stain

The test accuracy represents performance on the project's separate test dataset. Individual class precision, recall and F1-score are available in final_test_report.txt.

11. Known Limitations

The system uses a traditional HOG + Linear SVM model rather than a deep-learning CNN.

Predictions depend on the quality and characteristics of the training dataset.

Similar-looking fabric defects may be confused.

The model has only been evaluated on the project's dataset; performance on different fabric types and real production environments may vary.

The inspection report is generated from the predicted class. It does not independently verify whether a defect exists.

The API accepts JPG, JPEG and PNG images up to 5 MB.

A PASS result means the model predicted the defect free class; it is not a guarantee that the fabric is defect-free.

12. Application Screenshot

The following screenshot demonstrates the FabricEye inspection result page.



13. Future Improvements

Improve classification of visually similar defects.

Explore CNN-based image classification.

Improve performance on different fabric types and lighting conditions.

Expand evaluation using additional real-world images.

Improve inspection reporting and defect localization.

14. Author and Project

Project: FabricEye AI

Repository: https://github.com/Fahzeela/FabricEye-AI

Purpose: AI-powered fabric defect detection and inspection reporting.
