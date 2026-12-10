from pathlib import Path
import random
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from common import REPORTS_DIR

def main():
    file = REPORTS_DIR / "audit_report.csv"
    if not file.exists():
        raise FileNotFoundError(f"Run dataset audit first: {file}")
    df = pd.read_csv(file)
    if df.empty:
        print("Audit report contains no valid images.")
        return
    classes = sorted(df["class"].unique())
    random.seed(42)
    fig, axes = plt.subplots(len(classes), 5, figsize=(15, max(4, 3 * len(classes))), squeeze=False)
    for row, class_name in enumerate(classes):
        sample = df[df["class"] == class_name].sample(
            n=min(5, len(df[df["class"] == class_name])), random_state=42
        )
        for col, (_, record) in enumerate(sample.iterrows()):
            with Image.open(Path(record["path"])) as source:
                axes[row, col].imshow(source.convert("RGB"))
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_ylabel(class_name, fontsize=12)
        for col in range(len(sample), 5):
            axes[row, col].axis("off")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
