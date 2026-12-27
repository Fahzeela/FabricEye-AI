
# ============================================
# FabricEye AI
# Stage 1: Dataset Exploration
# ============================================

# Import Path to work with folders and files
from pathlib import Path

# Import Counter to count images
from collections import Counter


# STEP 1: Find the project folder
# This file is inside src/data/
# parents[2] takes us back to the main project folder

PROJECT_DIR = Path(__file__).resolve().parents[2]


# STEP 2: Define the dataset location

DATASET_DIR = PROJECT_DIR / "data" / "raw" / "Dataset"


# STEP 3: Check whether the dataset exists

print("=" * 50)
print("FABRICEYE AI - DATASET EXPLORATION")
print("=" * 50)

if not DATASET_DIR.exists():
    print("ERROR: Dataset folder not found!")
    print("Expected location:", DATASET_DIR)
    raise SystemExit(1)


# STEP 4: Identify the class folders

class_folders = sorted(
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
)

print("\nNumber of classes:", len(class_folders))


# STEP 5: Define supported image formats

image_extensions = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# STEP 6: Count images in each class

total_images = 0
extension_counts = Counter()

print("\nIMAGE COUNT PER CLASS")
print("-" * 50)

for class_folder in class_folders:

    # Find image files inside this class folder
    images = [
        file for file in class_folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in image_extensions
    ]

    # Count images
    image_count = len(images)

    total_images += image_count

    # Count image formats
    for image in images:
        extension_counts[image.suffix.lower()] += 1

    # Display class name and image count
    print(f"{class_folder.name}: {image_count} images")


# STEP 7: Display total images

print("\n" + "=" * 50)
print("DATASET SUMMARY")
print("=" * 50)

print("Total classes:", len(class_folders))
print("Total images:", total_images)

print("\nIMAGE FORMATS")

for extension, count in extension_counts.items():
    print(f"{extension}: {count} images")


# STEP 8: Check for empty class folders

empty_classes = [
    folder.name
    for folder in class_folders
    if not any(
        file.is_file() and file.suffix.lower() in image_extensions
        for file in folder.rglob("*")
    )
]

print("\nEMPTY CLASS FOLDERS:")

if empty_classes:
    for name in empty_classes:
        print(name)
else:
    print("No empty class folders found.")

print("\nDataset exploration completed!")
