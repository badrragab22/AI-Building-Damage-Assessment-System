# Image Dataset Preprocessing

This package organizes the supplied preprocessing scripts and centralizes all project paths.

## Required project layout

Keep the `Preprocessing` folder beside `raw`:

```text
your_project/
├── raw/
│   ├── DESTROYED/
│   ├── MAJOR/
│   └── MINOR/
└── Preprocessing/
    ├── config.py
    ├── common.py
    ├── 01_dataset_inspection/
    ├── 02_duplicate_detection/
    ├── 03_duplicate_review/
    ├── 04_dataset_preparation/
    ├── 05_data_pipeline/
    ├── 06_validation/
    ├── reports/
    └── review_outputs/
```

The project root is detected automatically. You do **not** need to edit absolute paths.
The scripts read from `raw` and write generated datasets/reports beside `Preprocessing`.

## Install dependencies

```bash
pip install pillow pandas imagehash scikit-learn matplotlib tensorflow numpy
```

## Recommended run order

Run each script from its location or from an IDE:

1. `01_dataset_inspection/01_audit_dataset.py`
2. `01_dataset_inspection/03_inspect_filenames.py`
3. `02_duplicate_detection/01_duplicate_analysis.py`
4. `02_duplicate_detection/02_group_duplicates.py`
5. `02_duplicate_detection/03_inspect_groups.py`
6. Review images with `03_duplicate_review/01_review_duplicates.py` and `02_review_groups.py`
7. `04_dataset_preparation/01_clean_dataset.py`
8. `06_validation/04_validate_cleaned.py`
9. `04_dataset_preparation/02_split_dataset.py`
10. `06_validation/02_check_leakage.py`
11. `05_data_pipeline/01_show_augmentation.py`
12. `06_validation/01_check_data.py`
13. `06_validation/03_test_augmentation.py`
14. Run the visual inspection scripts when needed.

## Important notes

- `raw` is never modified.
- Existing `cleaned_v2` or `dataset_split` folders are not overwritten. Back them up and rename/delete them before rerunning the corresponding creation script.
- Duplicate grouping combines exact MD5 matches and near-duplicate pHash matches.
- The two manual exceptions from the supplied cleaning script (`G0055` and `G0046`) are retained. Group IDs are regenerated deterministically from sorted paths, so **review these exceptions against the new `duplicate_groups.csv` before cleaning**. If the intended groups changed, update the exception IDs or remove those special cases.
- `check_leakage.py` checks for duplicate groups split across Train/Validation/Test. If it reports leakage, do not train until the split is corrected.
- The data loader returns pixel values in the 0–255 range. Add a model-side `Rescaling(1./255)` layer or use the preprocessing expected by the selected pretrained model; do not normalize twice.
- The original splitting method is random per image. A leakage report is therefore important; ideally, split by duplicate group before training.
