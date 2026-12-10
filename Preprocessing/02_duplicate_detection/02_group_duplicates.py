from pathlib import Path
import pandas as pd
from common import REPORTS_DIR

def find(parent, item):
    parent.setdefault(item, item)
    if parent[item] != item:
        parent[item] = find(parent, parent[item])
    return parent[item]

def union(parent, a, b):
    ra, rb = find(parent, a), find(parent, b)
    if ra != rb:
        parent[rb] = ra

def main():
    near_file = REPORTS_DIR / "near_duplicates.csv"
    exact_file = REPORTS_DIR / "exact_duplicates.csv"
    if not near_file.exists():
        raise FileNotFoundError(f"Run duplicate analysis first: {near_file}")

    parent = {}
    # Include exact and near-duplicate edges so exact matches cannot be missed.
    for file in (near_file, exact_file):
        if not file.exists():
            continue
        df = pd.read_csv(file)
        if not df.empty:
            for row in df.itertuples(index=False):
                union(parent, str(row.path1), str(row.path2))

    components = {}
    for path in list(parent):
        components.setdefault(find(parent, path), []).append(path)

    records = []
    groups = sorted(
        (sorted(paths) for paths in components.values() if len(paths) >= 2),
        key=lambda paths: paths[0]
    )
    for number, paths in enumerate(groups, start=1):
        group_id = f"G{number:04d}"
        for path in paths:
            records.append({
                "group_id": group_id,
                "class": Path(path).parent.name,
                "path": path
            })

    result = pd.DataFrame(records, columns=["group_id", "class", "path"])
    output = REPORTS_DIR / "duplicate_groups.csv"
    result.to_csv(output, index=False)
    print("Number of groups:", result["group_id"].nunique() if not result.empty else 0)
    print("Images involved:", len(result))
    if not result.empty:
        print("\nGroup sizes:\n", result.groupby("group_id").size().describe())
        print("\nGroups by size:\n", result.groupby("group_id").size().value_counts().sort_index())
        for group_id, group in result.groupby("group_id"):
            classes = sorted(group["class"].unique())
            if len(classes) > 1:
                print("WARNING - Mixed classes:", group_id, classes)
    print("Saved:", output)

if __name__ == "__main__":
    main()
