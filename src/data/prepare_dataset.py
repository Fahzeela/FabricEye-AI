
from pathlib import Path
from PIL import Image, ImageOps
import random

# 1. Project paths
PROJECT_DIR = Path(__file__).resolve().parents[2]

SOURCE_DIR = PROJECT_DIR / "data" / "raw" / "Dataset"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

# 2. Settings
IMAGE_SIZE = (224, 224)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random_generator = random.Random(42)

# 3. Check source dataset
if not SOURCE_DIR.exists():
    raise FileNotFoundError(f"Dataset not found: {SOURCE_DIR}")

# 4. Find class folders
class_folders = sorted(
    folder for folder in SOURCE_DIR.iterdir()
    if folder.is_dir()
)

total_images = 0

# 5. Process each defect category
for class_folder in class_folders:

    images = sorted(
        file for file in class_folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    )

    # Shuffle images before splitting
    random_generator.shuffle(images)

    total = len(images)

    # 6. Split into training, validation and testing
    train_end = int(total * 0.70)
    validation_end = train_end + int(total * 0.15)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:validation_end],
        "test": images[validation_end:]
    }

    print(f"\nProcessing class: {class_folder.name}")
    print("Original images:", total)

    # 7. Process each split
    for split_name, split_images in splits.items():

        output_folder = (
            OUTPUT_DIR / split_name / class_folder.name
        )

        output_folder.mkdir(parents=True, exist_ok=True)

        for index, image_path in enumerate(split_images):

            try:
                with Image.open(image_path) as image:

                    # Convert grayscale and other modes to RGB
                    image = image.convert("RGB")

                    # Resize while preserving original proportions
                    image = ImageOps.pad(
                        image,
                        IMAGE_SIZE,
                        method=Image.Resampling.LANCZOS,
                        color=(128, 128, 128)
                    )

                    # Save as JPEG
                    output_path = (
                        output_folder / f"image_{index:05d}.jpg"
                    )

                    image.save(
                        output_path,
                        format="JPEG",
                        quality=95
                    )

            except Exception as error:
                print("ERROR:", image_path, error)

        print(f"{split_name}: {len(split_images)} images")

    total_images += total

print("\n------------------------------")
print("DATASET PREPROCESSING FINISHED")
print("Total source images:", total_images)
print("Image size:", IMAGE_SIZE)
print("Colour mode: RGB")
print("Output folder:", OUTPUT_DIR)
print("------------------------------")
