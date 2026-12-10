import hashlib
from pathlib import Path
import imagehash
import pandas as pd
from PIL import Image
from common import RAW_DIR, IMAGE_EXTENSIONS, PHASH_THRESHOLD, REPORTS_DIR

def main():
    if not RAW_DIR.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {RAW_DIR}")

    records = []
    for class_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        for img_path in sorted(class_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                md5 = hashlib.md5(img_path.read_bytes()).hexdigest()
                with Image.open(img_path) as img:
                    phash = str(imagehash.phash(img.convert("RGB")))
                records.append({
                    "class": class_dir.name, "path": str(img_path),
                    "filename": img_path.name, "md5": md5, "phash": phash
                })
            except Exception as exc:
                print(f"Skipping unreadable image {img_path}: {exc}")

    df = pd.DataFrame(records)
    exact_pairs, near_pairs = [], []

    if not df.empty:
        for md5, group in df.groupby("md5"):
            rows = group.to_dict("records")
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    exact_pairs.append({
                        "path1": rows[i]["path"], "path2": rows[j]["path"],
                        "class1": rows[i]["class"], "class2": rows[j]["class"],
                        "md5": md5
                    })

        hashes = [imagehash.hex_to_hash(value) for value in df["phash"]]
        for i in range(len(df)):
            for j in range(i + 1, len(df)):
                distance = hashes[i] - hashes[j]
                if distance <= PHASH_THRESHOLD:
                    near_pairs.append({
                        "path1": df.iloc[i]["path"], "path2": df.iloc[j]["path"],
                        "class1": df.iloc[i]["class"], "class2": df.iloc[j]["class"],
                        "distance": distance
                    })

    exact_df = pd.DataFrame(exact_pairs, columns=["path1","path2","class1","class2","md5"])
    near_df = pd.DataFrame(near_pairs, columns=["path1","path2","class1","class2","distance"])
    exact_df.to_csv(REPORTS_DIR / "exact_duplicates.csv", index=False)
    near_df.to_csv(REPORTS_DIR / "near_duplicates.csv", index=False)

    print("Images analyzed:", len(df))
    print("Exact duplicate pairs:", len(exact_df))
    print("Near duplicate pairs:", len(near_df))
    if not near_df.empty:
        near_df["class_pair"] = near_df.apply(
            lambda r: " | ".join(sorted([r["class1"], r["class2"]])), axis=1
        )
        print("\nNear duplicates by class combination:\n", near_df["class_pair"].value_counts())
    print("Reports saved in:", REPORTS_DIR)

if __name__ == "__main__":
    main()
