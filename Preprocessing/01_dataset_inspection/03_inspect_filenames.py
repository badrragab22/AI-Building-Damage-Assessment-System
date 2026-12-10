from collections import Counter
from common import RAW_DIR

def main():
    if not RAW_DIR.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {RAW_DIR}")
    for class_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        filenames = [p.name for p in class_dir.rglob("*") if p.is_file()]
        prefixes = Counter(name.split("_")[0] for name in filenames)
        print("\n" + "=" * 45)
        print("CLASS:", class_dir.name)
        print("Total files:", len(filenames))
        print("\nFilename prefixes:")
        for prefix, count in prefixes.most_common():
            print(f"{prefix}: {count}")
        print("\nSample filenames:")
        for name in filenames[:15]:
            print(name)

if __name__ == "__main__":
    main()
