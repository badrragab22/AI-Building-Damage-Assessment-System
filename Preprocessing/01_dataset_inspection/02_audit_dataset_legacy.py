import sys
from pathlib import Path
import runpy

PREPROCESSING_DIR = Path(__file__).resolve().parent.parent
if str(PREPROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_DIR))

script = Path(__file__).resolve().parent / "01_audit_dataset.py"
runpy.run_path(str(script), run_name="__main__")
