"""Validate the person detector on a custom YOLO-format dataset.

This is the script that produced the original June 2026 validation curves
(kept in ``assets/historical/``) on the team's private ``Human_Dataset_v2``.
The dataset is not distributed with this repository.

Usage (from the repository root)::

    python experiments/validate_custom_dataset.py path/to/data.yaml

Note: the original run reported ``mAP@0.5 = 0.293`` because the dataset's class
map did not match COCO and an empty ``bicycle`` class was averaged in. The
person-class AP50 of that run is 0.585. Pass a ``data.yaml`` whose class 0 is
``person`` and read the person row, or use ``scripts/generate_figures.py``,
which validates on the person class only.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "visao"))

from person_tracker import PersonTracker  # noqa: E402


def main() -> None:
    data_config = sys.argv[1] if len(sys.argv) > 1 else "Human_Dataset_v2/data.yaml"
    tracker = PersonTracker()
    try:
        tracker.validate(data_config=str(Path(data_config).resolve()))
    finally:
        tracker.cleanup()


if __name__ == "__main__":
    main()
