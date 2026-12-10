from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from common import REPORTS_DIR, REVIEW_DIR

def main():
    file = REPORTS_DIR / "audit_report.csv"
    if not file.exists():
        raise FileNotFoundError(f"Run dataset audit first: {file}")
    df = pd.read_csv(file)
    if df.empty:
        print("Audit report contains no valid images.")
        return

    classes = sorted(df["class"].unique())
    fig, axes = plt.subplots(len(classes), 12, figsize=(24, max(5, 3.5 * len(classes))), squeeze=False)
    for row, class_name in enumerate(classes):
        class_df = df[df["class"] == class_name]
        samples = class_df.sample(n=min(12, len(class_df)), random_state=42).reset_index(drop=True)
        for col in range(12):
            ax = axes[row, col]
            if col < len(samples):
                record = samples.iloc[col]
                path = Path(record["path"])
                with Image.open(path) as source:
                    ax.imshow(source.convert("RGB"))
                ax.set_title(path.name[:18], fontsize=7)
            ax.axis("off")
        axes[row, 0].set_ylabel(class_name, fontsize=12)
    plt.tight_layout()
    output = REVIEW_DIR / "inspection_montage.png"
    plt.savefig(output, dpi=200, bbox_inches="tight")
    print("Montage saved:", output)
    plt.show()

if __name__ == "__main__":
    main()
