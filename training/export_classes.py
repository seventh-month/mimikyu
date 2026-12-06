"""Write training/dataset.yaml and classes.txt from the building catalogue.

    python training/export_classes.py

classes.txt is what Label Studio / Roboflow / CVAT need for the label list;
dataset.yaml is what `yolo train` reads.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from basebot.catalogue import CLASS_NAMES  # noqa: E402


def main() -> None:
    (ROOT / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    lines = [
        f"path: {(ROOT / 'dataset').as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
        *[f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)],
    ]
    (ROOT / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(CLASS_NAMES)} classes to training/classes.txt and training/dataset.yaml")


if __name__ == "__main__":
    main()
