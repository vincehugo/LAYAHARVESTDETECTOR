"""Export partial, per-correction YOLO drafts for human review. Run from any directory."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import yaml

ROOT = Path(__file__).resolve().parents[1]
TYPES = ("unripe", "half", "ripe", "actually_damaged", "actually_healthy", "not_a_fruit")


def yolo_box(class_id, box):
    left, top, right, bottom = box
    return f"{class_id} {(left+right)/2:.6f} {(top+bottom)/2:.6f} {right-left:.6f} {bottom-top:.6f}\n"


def export(feedback, output):
    counts = Counter()
    # Keep the published class IDs when the local dataset manifests are available.
    names = {"stage": ["tomato_unripe", "tomato_half", "tomato_ripe", "chili_unripe", "chili_half",
                       "chili_ripe", "chili_defect", "bellpepper_unripe", "bellpepper_half", "bellpepper_ripe"],
             "damage": ["defect"]}
    for task, dataset in (("stage", "merged"), ("damage", "merged_defect")):
        manifest = ROOT / "ml/data" / dataset / "data.yaml"
        if manifest.is_file():
            classes = yaml.safe_load(manifest.read_text(encoding="utf-8"))["names"]
            names[task] = classes if isinstance(classes, list) else [classes[i] for i in sorted(classes)]
    for task, classes in names.items():
        folder = output / task
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (folder / kind / split).mkdir(parents=True, exist_ok=True)
        (folder / "data.yaml").write_text(yaml.safe_dump({
            "path": str(folder.resolve()), "train": "images/train", "val": "images/val", "names": classes
        }, sort_keys=False), encoding="utf-8")

    for path in sorted(feedback.glob("*/*/correction.json")):
        correction = json.loads(path.read_text(encoding="utf-8"))
        kind = correction["correction"]
        rows = json.loads(path.with_name("detections.json").read_text(encoding="utf-8"))["detections"]
        fruit = next(row for row in rows if row["id"] == correction["fruit_id"])
        task = "damage" if kind in ("actually_damaged", "actually_healthy") else "stage"
        label = ""
        if kind in TYPES[:3]:
            label = yolo_box(names["stage"].index(f"{fruit['crop']}_{kind}"), fruit["box"])
        elif kind == "actually_damaged":
            # The user marked the fruit, not a particular lesion. Review this coarse box.
            label = yolo_box(0, fruit["box"])
        elif kind not in TYPES:
            raise ValueError(f"Unknown correction in {path}")
        key = path.parent.name
        shutil.copyfile(path.with_name("image.jpg"), output / task / "images/train" / f"{key}.jpg")
        dest = output / task / "labels/train" / f"{key}.txt"
        if not dest.exists():  # Preserve manual refinement on subsequent exports.
            dest.write_text(label, encoding="utf-8")
        counts[kind] += 1
    for kind in TYPES:
        print(f"{kind}: {counts[kind]}")
    print(f"Drafts in {output}. Each image covers one correction. Review all fruit and split images before training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback", type=Path, default=ROOT / "feedback")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/data/feedback_export")
    args = parser.parse_args()
    export(args.feedback, args.output)
