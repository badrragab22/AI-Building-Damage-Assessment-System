import shutil
from sklearn.model_selection import train_test_split
from common import CLEANED_DIR, SPLIT_DIR, SEED, IMAGE_EXTENSIONS

def main():
    if not CLEANED_DIR.is_dir():
        raise FileNotFoundError(f"Missing cleaned dataset: {CLEANED_DIR}. Run clean_dataset first.")
    if SPLIT_DIR.exists():
        raise FileExistsError(
            f"{SPLIT_DIR} already exists. Rename/delete it after backing it up, then rerun."
        )

    classes = sorted(p for p in CLEANED_DIR.iterdir() if p.is_dir())
    if not classes:
        raise ValueError(f"No class folders found in {CLEANED_DIR}")

    try:
        for class_dir in classes:
            images = sorted(
                p for p in class_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if len(images) < 3:
                raise ValueError(f"Class {class_dir.name} has fewer than 3 images; cannot create 3 splits.")

            train_images, remaining = train_test_split(
                images, test_size=0.30, random_state=SEED
            )
            val_images, test_images = train_test_split(
                remaining, test_size=0.50, random_state=SEED
            )
            for split_name, split_images in (
                ("Train", train_images), ("Validation", val_images), ("Test", test_images)
            ):
                for image in split_images:
                    destination = SPLIT_DIR / split_name / class_dir.name / image.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(image, destination)
    except Exception:
        if SPLIT_DIR.exists():
            shutil.rmtree(SPLIT_DIR)
        raise

    print("Dataset splitting completed:", SPLIT_DIR)
    print("Train: 70% | Validation: 15% | Test: 15% | Seed:", SEED)

if __name__ == "__main__":
    main()
