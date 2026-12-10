import shutil
import pandas as pd
from common import RAW_DIR, CLEANED_DIR, REPORTS_DIR

def normalize(path):
    return str(path).replace("\\", "/")

def main():
    groups_file = REPORTS_DIR / "duplicate_groups.csv"
    if not RAW_DIR.is_dir():
        raise FileNotFoundError(f"Missing raw dataset: {RAW_DIR}")
    if not groups_file.exists():
        raise FileNotFoundError(f"Missing {groups_file}. Run duplicate grouping first.")
    if CLEANED_DIR.exists():
        raise FileExistsError(
            f"{CLEANED_DIR} already exists. Rename/delete it after backing it up, then rerun."
        )

    df = pd.read_csv(groups_file)
    keep_paths = set()
    for group_id, group in df.groupby("group_id", sort=True):
        paths = [normalize(p) for p in group["path"].tolist()]
        # Preserve the original manual exceptions from the supplied script.
        if group_id == "G0055":
            keep_paths.update(paths)
        elif group_id == "G0046":
            preferred = normalize(RAW_DIR / "MINOR" / "normal_image0820.jpg")
            if preferred not in paths:
                raise ValueError(f"Manual exception image is not in {group_id}: {preferred}")
            keep_paths.add(preferred)
        elif paths:
            keep_paths.add(paths[0])

    grouped_paths = {normalize(p) for p in df["path"].tolist()}
    removed_paths = grouped_paths - keep_paths

    try:
        for class_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
            for image_path in class_dir.rglob("*"):
                if not image_path.is_file():
                    continue
                rel = normalize(image_path)
                # Ignore non-image files and preserve all images not listed as duplicates.
                if rel not in grouped_paths or rel in keep_paths:
                    destination = CLEANED_DIR / class_dir.name / image_path.relative_to(class_dir)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(image_path, destination)
        pd.DataFrame({"removed_path": sorted(removed_paths)}).to_csv(
            REPORTS_DIR / "removed_duplicates_v2.csv", index=False
        )
    except Exception:
        if CLEANED_DIR.exists():
            shutil.rmtree(CLEANED_DIR)
        raise

    print("Cleaned dataset created:", CLEANED_DIR)
    print("Removed duplicate candidates:", len(removed_paths))
    print("Original raw folder was not modified.")

if __name__ == "__main__":
    main()
