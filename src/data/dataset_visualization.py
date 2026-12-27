
from pathlib import Path
import random
import matplotlib.pyplot as plt
from PIL import Image
from collections import Counter

# 1. Locate the project and dataset folders
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_DIR / "data" / "raw" / "Dataset"

# 2. Check whether the dataset folder exists
if not DATASET_DIR.exists():
    raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")

# 3. Find all class folders
class_folders = sorted(
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
)

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(42)

sample_images = []
dimension_counts = Counter()
mode_counts = Counter()
corrupted_images = set()

# 4. Examine every class
for class_folder in class_folders:

    images = sorted(
        file for file in class_folder.rglob("*")
        if file.is_file() and file.suffix.lower() in image_extensions
    )

    if images:
        selected_image = random.choice(images)

        try:
            with Image.open(selected_image) as image:
                image.load()
                sample_images.append(
                    (class_folder.name, image.convert("RGB").copy())
                )
        except Exception as error:
            corrupted_images.add(str(selected_image))
            print("Sample image error:", selected_image, error)

    # 5. Check image quality and properties
    for image_path in images:
        try:
            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:
                dimension_counts[image.size] += 1
                mode_counts[image.mode] += 1

        except Exception as error:
            corrupted_images.add(str(image_path))
            print("Unreadable image:", image_path, error)

# 6. Display one sample image from each class
if not sample_images:
    raise RuntimeError("No readable sample images found.")

fig, axes = plt.subplots(3, 3, figsize=(12, 10))

for axis, (class_name, image) in zip(axes.flat, sample_images):
    axis.imshow(image)
    axis.set_title(class_name)
    axis.axis("off")

for axis in axes.flat[len(sample_images):]:
    axis.axis("off")

plt.suptitle("FabricEye AI - Fabric Defect Samples")
plt.tight_layout()
plt.show()

# 7. Print image dimensions
print("\nIMAGE DIMENSIONS")

for dimensions, count in dimension_counts.most_common(10):
    print(f"{dimensions}: {count} images")

# 8. Print image colour modes
print("\nIMAGE COLOUR MODES")

for mode, count in mode_counts.items():
    print(f"{mode}: {count} images")

# 9. Print corrupted image report
print("\nCORRUPTED IMAGE REPORT")
print("Total unreadable images:", len(corrupted_images))

# 10. Final message
print("\nDataset visualization completed!")
