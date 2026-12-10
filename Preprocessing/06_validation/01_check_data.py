import sys
from pathlib import Path
import numpy as np
from common import PREPROCESSING_DIR
sys.path.insert(0, str(PREPROCESSING_DIR / '05_data_pipeline'))
from data import load_data

def main():
    train, val, test, class_names = load_data()
    print("Classes:", class_names)
    for name, dataset in (("Train", train), ("Validation", val), ("Test", test)):
        total, labels = 0, []
        pixel_min, pixel_max = float("inf"), float("-inf")
        for images, batch_labels in dataset:
            array = images.numpy()
            total += array.shape[0]
            labels.extend(batch_labels.numpy().tolist())
            pixel_min = min(pixel_min, float(np.min(array)))
            pixel_max = max(pixel_max, float(np.max(array)))
        distribution = {class_names[i]: labels.count(i) for i in range(len(class_names))}
        print(f"\n{name}")
        print("Total images:", total)
        print("Label distribution:", distribution)
        print("Pixel min:", pixel_min, "| Pixel max:", pixel_max)

if __name__ == "__main__":
    main()
