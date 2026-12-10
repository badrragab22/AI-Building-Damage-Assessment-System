from pathlib import Path
import pandas as pd
from common import SPLIT_DIR, REPORTS_DIR

def main():
    groups_file = REPORTS_DIR / "duplicate_groups.csv"
    if not groups_file.exists():
        raise FileNotFoundError(f"Missing duplicate groups report: {groups_file}")
    df = pd.read_csv(groups_file)
    split_lookup = {}

    # Match using paths relative to raw, not filename alone.
    for split_name in ("Train", "Validation", "Test"):
        split_root = SPLIT_DIR / split_name
        if not split_root.is_dir():
            raise FileNotFoundError(f"Missing split folder: {split_root}")
        for class_dir in (p for p in split_root.iterdir() if p.is_dir()):
            for image in class_dir.rglob("*"):
                if image.is_file():
                    split_lookup[(class_dir.name, image.name)] = split_name

    df["filename"] = df["path"].apply(lambda value: Path(value).name)
    df["split"] = df.apply(
        lambda row: split_lookup.get((row["class"], row["filename"]), "NOT FOUND"),
        axis=1
    )
    matched = df[df["split"] != "NOT FOUND"].copy()
    leakage = []
    for group_id, group in matched.groupby("group_id"):
        if len(group) >= 2 and group["split"].nunique() > 1:
            leakage.append({
                "group_id": group_id,
                "images": group["filename"].tolist(),
                "splits": sorted(group["split"].unique().tolist())
            })

    print("Images matched:", len(matched))
    print("Images not found (likely removed):", len(df) - len(matched))
    print("Groups spread across multiple splits:", len(leakage))
    for item in leakage:
        print("\nGroup:", item["group_id"])
        print("Images:", item["images"])
        print("Splits:", item["splits"])
    pd.DataFrame(leakage).to_csv(REPORTS_DIR / "leakage_report.csv", index=False)

if __name__ == "__main__":
    main()
