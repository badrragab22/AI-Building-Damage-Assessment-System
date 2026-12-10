from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw
from common import REPORTS_DIR, REVIEW_DIR

def main():
    file = REPORTS_DIR / "duplicate_groups.csv"
    if not file.exists():
        raise FileNotFoundError(f"Missing {file}. Run group_duplicates.py first.")
    df = pd.read_csv(file)
    if df.empty:
        print("No duplicate groups to review.")
        return

    output_dir = REVIEW_DIR / "group_review"
    output_dir.mkdir(parents=True, exist_ok=True)
    thumb_w, thumb_h, label_h, header_h = 180, 140, 35, 30
    groups_per_sheet = 10
    groups = list(df.groupby("group_id"))

    for start in range(0, len(groups), groups_per_sheet):
        batch = groups[start:start + groups_per_sheet]
        max_images = max(len(group) for _, group in batch)
        sheet_w = max_images * thumb_w
        sheet_h = sum(header_h + thumb_h + label_h for _, group in batch)
        sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
        draw = ImageDraw.Draw(sheet)
        y = 0
        for group_id, group in batch:
            draw.text((5, y + 5), f"{group_id} | {len(group)} images", fill="black")
            y += header_h
            for col, row in enumerate(group.itertuples(index=False)):
                path = Path(row.path)
                with Image.open(path) as source:
                    img = source.convert("RGB")
                    img.thumbnail((thumb_w, thumb_h))
                    sheet.paste(img, (col * thumb_w, y))
                draw.text((col * thumb_w + 5, y + thumb_h), path.name[:25], fill="black")
            y += thumb_h + label_h
        output = output_dir / f"groups_{start // groups_per_sheet + 1}.jpg"
        sheet.save(output, quality=95)
        print("Saved:", output)

if __name__ == "__main__":
    main()
