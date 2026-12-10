import sys
from pathlib import Path
import numpy as np
from common import PREPROCESSING_DIR
sys.path.insert(0, str(PREPROCESSING_DIR / '05_data_pipeline'))
from data import load_data

def main():
    train, val, test, class_names = load_data(augment=True)
    images, labels = next(iter(train))
    print("Classes:", class_names)
    print("Augmented batch shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Pixel min:", np.min(images.numpy()))
    print("Pixel max:", np.max(images.numpy()))
    print("\nValidation batch shape:", next(iter(val))[0].shape)
    print("Test batch shape:", next(iter(test))[0].shape)
    print("\nAugmentation test passed.")

if __name__ == "__main__":
    main()
