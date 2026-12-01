"""Validate the person detector on a custom YOLO-format dataset.

This is the script the team used to validate on its private
``Human_Dataset_v2``, which is not distributed with this repository.

Usage (from the repository root)::

    python experiments/validate_custom_dataset.py path/to/data.yaml

Note: the dataset's class map must match COCO's (class 0 = ``person``). With a
different map, Ultralytics averages empty classes into mAP and reports a
misleadingly low number. Read the person row, or use
``scripts/generate_figures.py``, which validates on the person class only.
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
