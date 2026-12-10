from pathlib import Path
from PIL import Image
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RAW_DIR, IMAGE_EXTENSIONS, REPORTS_DIR

def main():
    if not RAW_DIR.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {RAW_DIR}")

    records, corrupted = [], []
    for class_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        for img_path in sorted(class_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
                    image_format, mode = img.format, img.mode
                    img.verify()
                records.append({
                    "class": class_dir.name, "filename": img_path.name,
                    "width": width, "height": height, "format": image_format,
                    "mode": mode, "path": str(img_path)
                })
            except Exception as exc:
                corrupted.append({"path": str(img_path), "error": str(exc)})

    df = pd.DataFrame(records)
    corrupted_df = pd.DataFrame(corrupted)
    df.to_csv(REPORTS_DIR / "audit_report.csv", index=False)
    corrupted_df.to_csv(REPORTS_DIR / "corrupted_images.csv", index=False)

    print("=" * 55)
    print("DATASET AUDIT")
    print("=" * 55)
    print("Valid images:", len(df))
    print("Corrupted images:", len(corrupted_df))
    if not df.empty:
        print("\nClass counts:\n", df["class"].value_counts())
        print("\nDimensions by class:\n", df.groupby("class")[["width", "height"]].describe())
        print("\nImage modes:\n", df["mode"].value_counts())
        print("\nImage formats:\n", df["format"].value_counts())
    else:
        print("No valid images found.")
    print("\nReports:", REPORTS_DIR)

if __name__ == "__main__":
    main()
