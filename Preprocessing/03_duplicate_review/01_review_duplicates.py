from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw
from common import REPORTS_DIR, REVIEW_DIR

def main():
    file = REPORTS_DIR / "near_duplicates.csv"
    if not file.exists():
        raise FileNotFoundError(f"Missing {file}. Run duplicate analysis first.")
    df = pd.read_csv(file)
    if df.empty:
        print("No near duplicates to review.")
        return

    output_dir = REVIEW_DIR / "duplicate_review"
    output_dir.mkdir(parents=True, exist_ok=True)
    batch_size, thumb_size, row_height = 25, (240, 180), 230

    for start in range(0, len(df), batch_size):
        batch = df.iloc[start:start + batch_size]
        sheet = Image.new("RGB", (500, len(batch) * row_height), "white")
        draw = ImageDraw.Draw(sheet)
        for local_idx, (_, row) in enumerate(batch.iterrows()):
            y = local_idx * row_height
            for col, key in enumerate(("path1", "path2")):
                path = Path(row[key])
                with Image.open(path) as source:
                    img = source.convert("RGB")
                    img.thumbnail(thumb_size)
                    sheet.paste(img, (col * 250, y + 30))
                draw.text((col * 250 + 5, y + 210), path.name[:35], fill="black")
            draw.text((5, y + 5), f"Pair {start + local_idx + 1} | Distance: {row['distance']}", fill="black")
        output = output_dir / f"batch_{start // batch_size + 1}.jpg"
        sheet.save(output, quality=95)
        print("Saved:", output)

if __name__ == "__main__":
    main()
