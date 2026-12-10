import pandas as pd
from common import REPORTS_DIR

def main():
    file_path = REPORTS_DIR / "duplicate_groups.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}. Run 02_group_duplicates.py first.")
    df = pd.read_csv(file_path)
    print("Columns:", df.columns.tolist())
    print("\nFirst 10 rows:")
    print(df.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
