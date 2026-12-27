
from pathlib import Path
from collections import Counter
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "processed"

SPLITS = ["train", "validation", "test"]
EXPECTED_SIZE = (224, 224)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

total_images = 0
total_errors = 0

for split in SPLITS:

    split_folder = DATA_DIR / split

    print(f"\n{'=' * 40}")
    print(f"CHECKING: {split.upper()}")
    print(f"{'=' * 40}")

    if not split_folder.exists():
        print("ERROR: Folder missing:", split_folder)
        total_errors += 1
        continue

    class_folders = sorted(
        folder for folder in split_folder.iterdir()
        if folder.is_dir()
    )

    split_count = 0

    for class_folder in class_folders:

        images = [
            file for file in class_folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ]

        class_count = 0

        for image_path in images:

            try:
                with Image.open(image_path) as image:

                    if image.size != EXPECTED_SIZE:
                        print("WRONG SIZE:", image_path)
                        total_errors += 1

                    if image.mode != "RGB":
                        print("WRONG MODE:", image_path)
                        total_errors += 1

                    image.verify()

                class_count += 1

            except Exception as error:
                print("INVALID IMAGE:", image_path, error)
                total_errors += 1

        print(f"{class_folder.name}: {class_count} images")

        split_count += class_count

    print("Split total:", split_count)

    total_images += split_count

print("\n" + "=" * 40)
print("FINAL DATASET VERIFICATION")
print("=" * 40)

print("Total images:", total_images)
print("Expected images: 3067")
print("Verification errors:", total_errors)

if total_images == 3067 and total_errors == 0:
    print("\nSUCCESS: Processed dataset is ready!")
else:
    print("\nWARNING: Please investigate the verification results.")
