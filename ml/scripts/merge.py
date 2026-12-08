"""Build a reproducible, group-aware YOLO dataset from reviewed source mappings."""
import argparse
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import random
import shutil
from uuid import uuid4

import yaml

if __package__:
    from .yolo_data import SPLITS, class_names, dhash, group_id, label_path, normalize, read_yaml, split_images, to_box
else:
    from yolo_data import SPLITS, class_names, dhash, group_id, label_path, normalize, read_yaml, split_images, to_box

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "ml/data/raw"
OUT = ROOT / "ml/data/merged"
CONFIG = ROOT / "ml/configs"
DAMAGE = ("damage", "defect", "rot", "mold", "mould", "bruis", "spoil", "disease")


@dataclass
class Photo:
    dataset: str
    path: Path
    labels: list
    name: str


@dataclass
class Group:
    split: str
    photos: list = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    repeats: int = 1


def make_rules(config, targets):
    rules = {}
    for source, target in config.get("map", {}).items():
        key = normalize(source)
        if key in rules or normalize(target) not in targets:
            raise ValueError(f"Conflicting rule or unknown target: {source} -> {target}")
        rules[key] = targets[normalize(target)]
    for action in ("drop", "reject"):
        for source in config.get(action, []):
            key = normalize(source)
            if key in rules:
                raise ValueError(f"Conflicting rules for {source}")
            rules[key] = action
    auto = config.get("auto_damaged")
    auto_id = None
    if auto:
        target = normalize(auto) + "_damaged"
        if target not in targets:
            raise ValueError(f"Unknown auto_damaged target: {target}")
        auto_id = targets[target]
    return rules, auto_id


def read_labels(image, actions):
    label = label_path(image)
    if not label.is_file():
        return []
    rows = [line.split() for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    labels = [(actions[int(row[0])], row[1:]) for row in rows]
    if any(action == "reject" for action, _ in labels):
        return None
    result = []
    for action, coords in labels:
        if action != "drop":
            box = to_box([float(value) for value in coords])
            if box:
                result.append((action, box))
    return result


def collect(raw, configs, names):
    targets = {normalize(name): index for index, name in names.items()}
    if len(targets) != len(names):
        raise ValueError("Unified class names must be unique after normalization")
    actions, statuses, stats, warnings, groups = {}, {}, {}, [], {}
    tags = {}
    metadata = {}
    for dataset, config in configs.items():
        stats[dataset] = Counter()
        rules, auto_id = make_rules(config, targets)
        if not config.get("enabled", True):
            statuses[dataset] = "skipped: " + config.get("reason", "disabled for manual review")
            continue
        file = raw / dataset / "data.yaml"
        if not file.is_file():
            statuses[dataset] = "skipped: missing data.yaml"
            continue
        try:
            metadata[dataset] = read_yaml(file)
            sources = class_names(file, metadata[dataset])
        except (OSError, ValueError, yaml.YAMLError) as error:
            statuses[dataset] = f"skipped: invalid data.yaml ({error})"
            continue
        actual = {normalize(n) for n in sources.values()}
        for key in sorted(rules.keys() - actual):
            warnings.append(f"{dataset}: configured class {key!r} is absent from data.yaml.")
        unknown = []
        table = {}
        for index, source in sources.items():
            key = normalize(source)
            if key in rules:
                table[index] = rules[key]
            elif auto_id is not None and any(word in key for word in DAMAGE):
                table[index] = auto_id
            else:
                unknown.append(source)
        if unknown:
            statuses[dataset] = f"skipped: unmapped classes {unknown}"
            continue
        actions[dataset] = table
        statuses[dataset] = "used"
        digest = hashlib.sha256(dataset.encode()).hexdigest()
        prefix = normalize(dataset)[:12] + "_"
        length = 4
        tag = prefix + digest[:length]
        while tag in tags.values():
            length += 1
            tag = prefix + digest[:length]
        tags[dataset] = tag

    candidates = {split: [] for split in SPLITS}
    invalid_datasets = set()
    for split in SPLITS:
        for dataset, table in actions.items():
            if dataset in invalid_datasets:
                continue
            count = stats[dataset]
            paths = split_images(raw / dataset, split, metadata[dataset])
            count["input"] += len(paths)
            for path in paths:
                try:
                    labels = read_labels(path, table)
                    if labels is None:
                        count["reject"] += 1
                        continue
                    if not labels:
                        count["empty"] += 1
                        continue
                    signature = dhash(path)
                except KeyError as error:
                    statuses[dataset] = f"skipped: unmapped classes [undeclared ID {error.args[0]}]"
                    invalid_datasets.add(dataset)
                    break
                except (OSError, ValueError, OverflowError) as error:
                    count["invalid"] += 1
                    if count["invalid"] == 1:
                        warnings.append(f"{dataset}: invalid image/label skipped, e.g. {path.name} ({error}).")
                    continue
                candidates[split].append((dataset, path, labels, signature))

    seen = set()
    for split in SPLITS:
        for dataset, path, labels, signature in candidates[split]:
            if dataset in invalid_datasets:
                continue
            count = stats[dataset]
            if signature in seen:
                count["duplicates"] += 1
                continue
            seen.add(signature)
            group = groups.setdefault(group_id(path), Group(split))
            if group.split != split:
                count["regrouped"] += 1
            stem = f"{tags[dataset]}_{path.stem}"
            group.photos.append(Photo(dataset, path, labels, stem))
            group.counts.update(i for i, _ in labels)
    return groups, statuses, stats, warnings


def balance(groups, names, args, warnings):
    rng = random.Random(args.seed)
    counts = {s: Counter() for s in SPLITS}
    for g in groups.values():
        counts[g.split].update(g.counts)
    original = counts["train"].copy()
    moves = []
    for split in ("valid", "test"):
        for cls in names:
            if counts[split][cls] >= args.min_eval:
                continue
            candidates = [k for k, g in groups.items() if g.split == "train" and g.counts[cls]]
            rng.shuffle(candidates)
            for key in candidates:
                if counts[split][cls] >= args.min_eval:
                    break
                g = groups[key]
                if any((counts["train"][i]-n)*5 < original[i]*3 for i, n in g.counts.items()):
                    continue
                g.split = split
                counts["train"].subtract(g.counts)
                counts[split].update(g.counts)
                moved_boxes = ", ".join(f"{names[i]} {n}" for i, n in sorted(g.counts.items()))
                moves.append(f"{key}: train -> {split} ({moved_boxes})")

    train = counts["train"]
    order = [key for key, g in groups.items() if g.split == "train"]
    rng.shuffle(order)
    capped = 0
    for key in order:
        g = groups[key]
        if all(train[i] > args.cap for i in g.counts):
            train.subtract(g.counts)
            del groups[key]
            capped += 1
    for i in names:
        if train[i] > args.cap:
            warnings.append(f"{names[i]} remains over cap: no removable train group contains only over-cap classes.")
    factors = {i: min(args.max_repeat, math.ceil(args.target_min / n))
               for i, n in train.items() if 0 < n < args.target_min}
    for key in order:
        g = groups.get(key)
        if g is None:
            continue
        desired = max(factors.get(i, 1) for i in g.counts)
        # Replicate a mixed group once per copy, respecting the cap for every class it contains.
        extra = min([desired - 1] + [max(0, (args.cap - train[i]) // n) for i, n in g.counts.items()])
        g.repeats += extra
        train.update({i: n*extra for i, n in g.counts.items()})
    return counts, moves, capped


def report(groups, statuses, stats, names, counts, moves, capped, warnings):
    images = Counter()
    for group in groups.values():
        images[group.split] += len(group.photos)*group.repeats
        for photo in group.photos:
            stats[photo.dataset]["kept"] += 1
    lines = ["# Merge report", "", "| Dataset | Status | Input | Kept originals after cap | Rejected | Duplicate | Empty | Invalid | Regrouped |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ds, status in statuses.items():
        s = stats[ds]
        if status == "used" and not s["kept"]:
            status = "skipped: no retained images"
        numbers = [s[k] for k in ("input", "kept", "reject", "duplicates", "empty", "invalid", "regrouped")]
        lines.append(f"| {ds} | {status} | " + " | ".join(map(str, numbers)) + " |")
        if s["reject"] > s["input"] * 0.3:
            warnings.append(f"{ds}: rejected {s['reject']}/{s['input']} images (>30%).")
    lines += ["", f"Removed {sum(s['duplicates'] for s in stats.values())} duplicate images by dHash. "
              f"Removed {capped} train groups for the cap.", "",
              "| Class | Train | Valid | Test |", "|---|---:|---:|---:|"]
    for i, name in names.items():
        row = [counts[s][i] for s in SPLITS]
        lines.append(f"| {name} | " + " | ".join(map(str, row)) + " |")
        for split, n, minimum in zip(SPLITS, row, (500, 40, 40)):
            if n < minimum:
                warnings.append(f"{name}: {split} has {n} boxes (below {minimum}).")
    lines += ["| **Images** | " + " | ".join(str(images[s]) for s in SPLITS) + " |"]
    warnings.extend(f"Empty split: {s}" for s in SPLITS if not images[s])
    for title, entries in (("Group moves", moves), ("Warnings", warnings)):
        lines.extend(["", f"## {title}", ""] + [f"- {v}" for v in entries or ["None"]])
    return "\n".join(lines) + "\n"


def publish(out, groups, names, summary):
    if not groups:
        raise ValueError("No usable images; refusing to replace the existing merged dataset.")
    stage = out.with_name(".merge-" + uuid4().hex[:10])
    backup = out.with_name(".previous-" + uuid4().hex[:10])
    stage.mkdir(parents=True)
    try:
        for split in SPLITS:
            for sub in ("images", "labels"):
                (stage / split / sub).mkdir(parents=True)
        used_names = set()
        for group in groups.values():
            directory = stage / group.split
            for photo in group.photos:
                text = "".join(f"{i} " + " ".join(f"{v:.8f}" for v in box) + "\n" for i, box in photo.labels)
                base = photo.name
                serial = 1
                suffixes = [""] + [f"_dup{i}" for i in range(1, group.repeats)]
                while any((base + suffix).casefold() in used_names for suffix in suffixes):
                    serial += 1
                    base = f"{photo.name}_alt{serial}"
                stems = [base + suffix for suffix in suffixes]
                used_names.update(stem.casefold() for stem in stems)
                for repeat, stem in enumerate(stems):
                    label = directory / "labels" / (stem + ".txt")
                    label.write_text(text, encoding="utf-8")
                    dest = directory / "images" / (stem + photo.path.suffix)
                    if repeat:
                        original = directory / "images" / (base + photo.path.suffix)
                        try:
                            dest.hardlink_to(original)
                            continue
                        except OSError:
                            pass
                    shutil.copyfile(photo.path, dest)
        data = {"path": str(out.resolve()), "train": "train/images", "val": "valid/images",
                "test": "test/images", "nc": len(names), "names": names}
        (stage / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        (stage / "_merge_report.md").write_text(summary, encoding="utf-8")
        if out.exists():
            out.rename(backup)
        try:
            stage.rename(out)
        except BaseException:
            if backup.exists():
                backup.rename(out)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, default in (("--cap", 5000), ("--target-min", 1500), ("--max-repeat", 4),
                          ("--min-eval", 40), ("--seed", 42)):
        parser.add_argument(flag, type=int, default=default)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.cap, args.max_repeat) < 1 or min(args.min_eval, args.target_min) < 0:
        parser.error("cap and max-repeat must be positive; minimums must be nonnegative")
    names = class_names(CONFIG / "classes.yaml")
    configs = read_yaml(CONFIG / "class_map_v2.yaml")
    groups, statuses, stats, warnings = collect(RAW, configs, names)
    counts, moves, capped = balance(groups, names, args, warnings)
    summary = report(groups, statuses, stats, names, counts, moves, capped, warnings)
    for dataset, status in statuses.items():
        if status.startswith("skipped: "):
            print(f"SKIPPED {dataset}: {status.removeprefix('skipped: ')}")
    print(summary, flush=True)
    if not args.dry_run:
        publish(OUT, groups, names, summary)


if __name__ == "__main__":
    main()
