from pathlib import Path
import pandas as pd
from common import CLEANED_DIR, REPORTS_DIR, RAW_DIR

def norm(value):
    return str(value).replace("\\", "/")

def main():
    removed_file = REPORTS_DIR / "removed_duplicates_v2.csv"
    groups_file = REPORTS_DIR / "duplicate_groups.csv"
    for file in (removed_file, groups_file):
        if not file.exists():
            raise FileNotFoundError(f"Missing required report: {file}")

    removed = pd.read_csv(removed_file)
    groups = pd.read_csv(groups_file)
    removed_paths = set(removed["removed_path"].map(norm))
    grouped_paths = set(groups["path"].map(norm))
    kept_paths = set()

    for group_id, group in groups.groupby("group_id", sort=True):
        paths = [norm(p) for p in group["path"].tolist()]
        if group_id == "G0055":
            kept_paths.update(paths)
        elif group_id == "G0046":
            kept_paths.add(norm(RAW_DIR / "MINOR" / "normal_image0820.jpg"))
        elif paths:
            kept_paths.add(paths[0])

    expected_removed = grouped_paths - kept_paths
    print("Removed report matches expected:", removed_paths == expected_removed)

    missing = []
    for source_string in kept_paths:
        source = Path(source_string)
        destination = CLEANED_DIR / source.parent.name / source.name
        if not destination.exists():
            missing.append(str(destination))
    print("Missing retained images:", len(missing))
    if missing:
        print("\n".join(missing))

    print("\nFinal class counts:")
    if CLEANED_DIR.exists():
        for class_dir in sorted(p for p in CLEANED_DIR.iterdir() if p.is_dir()):
            count = sum(1 for p in class_dir.rglob("*") if p.is_file())
            print(class_dir.name, count)
    else:
        print("Cleaned dataset folder does not exist:", CLEANED_DIR)

if __name__ == "__main__":
    main()
