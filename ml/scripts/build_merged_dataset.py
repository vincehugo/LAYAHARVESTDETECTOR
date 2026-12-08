"""Build and preview YOLOv8 datasets from local Roboflow exports."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import hashlib
import math
import os
from pathlib import Path, PureWindowsPath
import random
import re
import shutil
import time

import yaml


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ml/data"
RAW = DATA / "raw"
CLASS_MAP = ROOT / "ml/configs/class_map.yaml"
CLASSES = (
    "tomato_unripe", "tomato_half", "tomato_ripe", "tomato_defect",
    "chili_unripe", "chili_half", "chili_ripe", "chili_defect",
    "bellpepper_unripe", "bellpepper_half", "bellpepper_ripe", "bellpepper_defect",
)
CLASS_IDS = {name: i for i, name in enumerate(CLASSES)}
DEFECT_TARGETS = {"defect"} | {name for name in CLASSES if name.endswith("_defect")}
SPLITS = ("train", "valid", "test")
IMAGE_TYPES = {".avif", ".bmp", ".heic", ".heif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SEED = 42
MOVE_HINT = "Close Explorer/VS Code windows pointing at ml/data, pause OneDrive sync or move the repo out of Documents, then rerun."
SPLIT_PATHS = {"train": "train/images", "val": "valid/images", "test": "test/images"}


@dataclass
class Image:
    source: Path
    digest: bytes
    labels: list[tuple[int, tuple[str, ...]]]
    counts: Counter


@dataclass
class Source:
    name: str
    output: str
    images: list[Image] = field(default_factory=list)
    splits: dict[str, list[Image]] = field(default_factory=dict)
    info: Counter = field(default_factory=Counter)
    discarded_labels: Counter = field(default_factory=Counter)


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def skipped_in_report(report):
    skipped = {}
    dataset = None
    if report.is_file():
        for line in report.read_text(encoding="utf-8-sig").splitlines():
            if line.startswith("## "):
                dataset = line[3:].strip()
            elif dataset and (match := re.match(r"-\s+Status:\s+(Disabled|Unusable)\b", line, re.I)):
                skipped[dataset] = f"{match[1].title()} in _report.md"
    return skipped


def source_names(path):
    names = read_yaml(path)["names"]
    return dict(enumerate(names)) if isinstance(names, list) else {int(i): name for i, name in names.items()}


def source_boxes(file, names, discarded):
    if not file.is_file():
        return
    for line in file.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            if len(parts) < 5 or len(parts) % 2 == 0:
                raise ValueError()
            index = int(parts[0])
            coords = tuple(float(value) for value in parts[1:])
        except ValueError:
            discarded["malformed"] += 1
            continue
        if index not in names:
            discarded["unknown class ID"] += 1
            continue
        if not all(math.isfinite(n) and 0 <= n <= 1 for n in coords):
            discarded["invalid box"] += 1
            continue
        polygon = len(coords) > 4
        if polygon:
            xs, ys = coords[::2], coords[1::2]
            left, right = min(xs), max(xs)
            top, bottom = min(ys), max(ys)
            cx, cy, w, h = (left + right) / 2, (top + bottom) / 2, right - left, bottom - top
        else:
            cx, cy, w, h = coords
        # Allow arithmetic roundoff at the edge, but reject any box extending past it.
        if (not w or not h or cx - w / 2 < -1e-12 or cy - h / 2 < -1e-12
                or cx + w / 2 > 1 + 1e-12 or cy + h / 2 > 1 + 1e-12):
            discarded["invalid box"] += 1
            continue
        if polygon:
            box = tuple(f"{number:.16g}" for number in (cx, cy, w, h))
        else:
            box = tuple(parts[1:])
        yield index, box, polygon


def remap_labels(file, names, mapping, defect_only, discarded):
    labels = []
    converted = 0
    for index, box, polygon in source_boxes(file, names, discarded):
        target = mapping.get(names[index])
        if target is None or target == "TODO":
            discarded["TODO" if target == "TODO" else "unmapped"] += 1
            continue
        converted += polygon
        labels.append((0 if defect_only else CLASS_IDS[target], box))
    return labels, converted


def mapping_for(config):
    return config["map"] | config.get("map_extra", {})


def source_files(folder):
    for split in ("train", "valid", "val", "test"):
        image_dir = folder / split / "images"
        label_dir = folder / split / "labels"
        for path in sorted(image_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_TYPES:
                label = (label_dir / path.relative_to(image_dir)).with_suffix(".txt")
                yield path, label


def collect_source(folder, config, keep_empty):
    mapping = mapping_for(config)
    defect_only = config.get("defect_only", False)
    if type(defect_only) is not bool:
        raise ValueError(f"{folder.name}: defect_only must be a boolean.")
    allowed = DEFECT_TARGETS if defect_only else CLASS_IDS.keys()
    unknown = set(mapping.values()) - allowed - {"TODO"}
    if unknown:
        raise ValueError(f"{folder.name} has unknown target classes: {', '.join(sorted(unknown))}")
    names = source_names(folder / "data.yaml")
    source = Source(folder.name, "merged_defect" if defect_only else "merged")
    for path, label in source_files(folder):
        source.info["scanned"] += 1
        try:
            labels, converted = remap_labels(label, names, mapping, defect_only, source.discarded_labels)
            if not labels and not keep_empty:
                source.info["empty"] += 1
                continue
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, lambda: hashlib.md5(usedforsecurity=False)).digest()
        except OSError:
            source.info["read error"] += 1
            continue
        counts = Counter(index for index, _ in labels)
        source.info["converted polygons"] += converted
        source.images.append(Image(path, digest, labels, counts))
    return source


def collect(raw, config, keep_empty):
    skipped = skipped_in_report(raw / "_report.md")
    sources = []
    for name, mapping in config.items():
        folder = raw / name
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid dataset folder name: {name}")
        if name in skipped:
            continue
        if name.lower().startswith(("your_workspace__", "tomatoes-dectection-riped__")):
            skipped[name] = "Fork placeholder or duplicate Fishwork export"
        elif not (folder / "data.yaml").is_file():
            skipped[name] = "No local data.yaml"
        else:
            sources.append(collect_source(folder, mapping, keep_empty))
    for folder in sorted(raw.iterdir()):
        if folder.is_dir() and not folder.name.startswith(".") and folder.name not in config:
            skipped.setdefault(folder.name, "No class mapping")
    return sources, skipped


def deduplicate(sources):
    # Prefer annotated images to empty copies when --keep-empty is enabled.
    # Within each pass the config order determines which annotation set wins.
    seen = {}
    retained = {source.name: [] for source in sources}
    for annotated in (True, False):
        for source in sources:
            for image in source.images:
                if bool(image.labels) != annotated:
                    continue
                if image.digest in seen:
                    source.info["duplicates"] += 1
                    if seen[image.digest] != source.name:
                        source.info["cross-source duplicates"] += 1
                else:
                    seen[image.digest] = source.name
                    retained[source.name].append(image)
    for source in sources:
        source.images = retained[source.name]


def cap_source(source, cap):
    rng = random.Random(f"{SEED}:{source.name}")
    rng.shuffle(source.images)
    counts = Counter()
    for image in source.images:
        counts.update(image.counts)
    capped = []
    for image in source.images:
        if any(counts[index] > cap for index in image.counts):
            counts.subtract(image.counts)
            source.info["cap"] += 1
        else:
            capped.append(image)
    source.images = capped


def group_key(path):
    return path.stem.split(".rf.", 1)[0]


def split_groups(sources):
    groups = defaultdict(list)
    targets = {}
    assigned = {source.name: Counter() for source in sources}
    for source in sources:
        source.splits = {split: [] for split in SPLITS}
        size = len(source.images)
        train_end = (8 * size + 5) // 10
        valid_end = (9 * size + 5) // 10
        targets[source.name] = dict(zip(SPLITS, (train_end, valid_end - train_end, size - valid_end)))
        source_groups = Counter(group_key(image.source) for image in source.images)
        source.info["groups"] = len(source_groups)
        source.info["largest group"] = max(source_groups.values(), default=0)
        for image in source.images:
            groups[group_key(image.source)].append((source, image))

    # Place large groups first, with seeded random tie order. Each placement
    # minimizes squared deviation from the quotas of the contributing sources.
    ordered = list(groups.values())
    random.Random(SEED).shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    for group in ordered:
        sizes = Counter(source.name for source, _ in group)

        def improvement(split):
            return sum(size * (2 * (targets[name][split] - assigned[name][split]) - size)
                       for name, size in sizes.items())

        split = max(SPLITS, key=improvement)
        for name, size in sizes.items():
            assigned[name][split] += size
        for source, image in group:
            source.splits[split].append(image)


def output_classes(sources):
    present = {index for source in sources if source.output == "merged"
               for image in source.images for index in image.counts}
    return {
        "merged": {index: name for index, name in enumerate(CLASSES) if index in present},
        "merged_defect": {0: "defect"},
    }


def make_report(sources, skipped, classes, omitted, cap, keep_empty):
    lines = ["# Merge report", "",
             f"Seed {SEED}. Cap {cap:,} boxes per class per source. Keep empty: {str(keep_empty).lower()}.",
             "Split groups toward 80/10/10 per source after global MD5 deduplication and capping.", ""]
    warnings = []
    for output, names in classes.items():
        counts = {split: Counter() for split in SPLITS}
        totals = Counter()
        for source in sources:
            if source.output != output:
                continue
            for split, images in source.splits.items():
                totals[split] += len(images)
                for image in images:
                    counts[split].update(image.counts)
        lines += [f"## {output}", "", "| Class | Train | Valid | Test |", "|---|---:|---:|---:|"]
        for i, name in names.items():
            lines.append(f"| {name} | " + " | ".join(f"{counts[split][i]:,}" for split in SPLITS) + " |")
            low_counts = [f"{split} {counts[split][i]:,}" for split in ("valid", "test") if counts[split][i] < 100]
            if low_counts:
                warnings.append(f"- {output}/{name}: {', '.join(low_counts)} (fewer than 100 boxes).")
        lines.append("| **Images** | " + " | ".join(f"{totals[split]:,}" for split in SPLITS) + " |")
        lines.append("")

    if omitted:
        lines += ["Mapped classes omitted from the main dataset (zero final boxes): " + ", ".join(omitted) + ".", ""]
    if warnings:
        lines += ["## Evaluation warnings", "", *warnings, ""]
    lines += ["## Source contributions", "",
              "| Source | Output | Scanned | Images kept | Groups | Largest group | Train images / boxes | Valid images / boxes | Test images / boxes | Empty dropped | MD5 dropped | Of which cross-source | Cap dropped | Read errors |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    dropped_images, dropped_labels = Counter(), Counter()
    for source in sources:
        cells = [f"| {source.name}", source.output, str(source.info["scanned"]), str(len(source.images)),
                 str(source.info["groups"]), str(source.info["largest group"])]
        for images in source.splits.values():
            cells.append(f"{len(images)} / {sum(len(image.labels) for image in images)}")
        for key in ("empty", "duplicates", "cap", "read error"):
            cells.append(str(source.info[key]))
            dropped_images[key] += source.info[key]
            if key == "duplicates":
                cells.append(str(source.info["cross-source duplicates"]))
        dropped_labels.update(source.discarded_labels)
        lines.append(" | ".join(cells) + " |")

    lines += ["", f"Dropped **{dropped_images.total():,} images** "
              f"({dropped_images['empty']:,} empty, {dropped_images['duplicates']:,} MD5 duplicates, "
              f"{dropped_images['cap']:,} for the cap, {dropped_images['read error']:,} read errors)."]
    if dropped_labels:
        lines += ["", "Label lines excluded during remapping: " +
                  ", ".join(f"{count:,} {reason}" for reason, count in sorted(dropped_labels.items())) + "."]
    converted = sum(source.info["converted polygons"] for source in sources)
    if converted:
        lines += ["", f"Converted {converted:,} mapped polygons to detection boxes before deduplication and capping."]
    if skipped:
        lines += ["", "## Sources skipped", ""]
        lines.extend(f"- {name}: {reason}." for name, reason in sorted(skipped.items()))
    return "\n".join(lines) + "\n"


def output_stem(image, source, images_dir, labels_dir, used):
    prefix = source + "_"
    suffix = image.source.suffix.lower()
    # Leave room for complete paths on Windows, including the temporary staging tree.
    limit = 240 - max(len(str(images_dir)) + len(suffix), len(str(labels_dir)) + 4) - 1
    limit = min(limit if os.name == "nt" else 220, 220)
    if limit < len(prefix) + 16:
        raise ValueError("Output path is too long to retain the source filename prefix.")
    stem = prefix + image.source.stem
    if len(stem) > limit:
        stem = stem[:limit - 13] + "_" + image.digest.hex()[:12]
    candidate = stem
    i = 1
    while candidate.casefold() in used:
        i += 1
        ending = f"_{i}"
        candidate = stem[:limit - len(ending)] + ending
    used.add(candidate.casefold())
    return candidate


def stage_dataset(folder, destination, sources, names):
    used = set()
    output_ids = {old_id: new_id for new_id, old_id in enumerate(names)}
    for split in SPLITS:
        images_dir = folder / split / "images"
        labels_dir = folder / split / "labels"
        images_dir.mkdir(parents=True)
        labels_dir.mkdir()
        for source in sources:
            if source.output != destination.name:
                continue
            for image in source.splits[split]:
                stem = output_stem(image, source.name, images_dir, labels_dir, used)
                shutil.copyfile(image.source, images_dir / (stem + image.source.suffix.lower()))
                labels = "".join(f"{output_ids[i]} {' '.join(box)}\n" for i, box in image.labels)
                (labels_dir / (stem + ".txt")).write_text(labels, encoding="utf-8")
    data = {
        **SPLIT_PATHS, "nc": len(names), "names": list(names.values()),
    }
    (folder / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def move_dir(src, dst):
    """Move complete trees, retrying Windows sharing violations before copying."""
    try:
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(f"Destination already exists: {dst}")
        for attempt in range(9):
            try:
                os.replace(src, dst)
                return
            except OSError as error:
                if not isinstance(error, PermissionError) and getattr(error, "winerror", None) not in (5, 32, 145):
                    raise
                if attempt < 8:
                    time.sleep(min(0.5 * 2 ** attempt, 5))
        print(f"Rename retries exhausted; copying {src} to {dst}.")
        shutil.copytree(src, dst)
        shutil.rmtree(src, ignore_errors=True)
        if src.exists():
            print(f"Warning: copy succeeded but the source could not be fully removed: {src}")
    except OSError as error:
        raise RuntimeError(f"Could not move {src} -> {dst}: {error}. {MOVE_HINT}") from error


def validate_dataset(folder):
    yaml_file = folder / "data.yaml"
    if not yaml_file.is_file():
        raise ValueError(f"Missing published dataset config: {yaml_file}")
    config = read_yaml(yaml_file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a dataset mapping in {yaml_file}.")
    fixed = []
    # With no path override, Ultralytics resolves splits alongside data.yaml.
    if "path" in config:
        del config["path"]
        fixed.append("removed path override")
    counts = {}
    for split, relative in SPLIT_PATHS.items():
        location = config.get(split)
        if not isinstance(location, str) or not location:
            raise ValueError(f"{yaml_file}: missing {split} path.")
        if Path(location).is_absolute() or PureWindowsPath(location).anchor:
            config[split] = location = relative
            fixed.append(f"{split} -> {relative}")
        images_dir = (folder / location).resolve()
        labels_dir = images_dir.with_name("labels")
        if (not images_dir.is_relative_to(folder.resolve()) or images_dir.name != "images"
                or not labels_dir.resolve().is_relative_to(folder.resolve())
                or not images_dir.is_dir() or not labels_dir.is_dir()):
            raise ValueError(f"{yaml_file}: expected {split} images and labels folders at {images_dir} and {labels_dir}.")
        counts[split] = 0
        for image in images_dir.rglob("*"):
            if image.suffix.lower() not in IMAGE_TYPES or not image.is_file():
                continue
            label = (labels_dir / image.relative_to(images_dir)).with_suffix(".txt")
            if not label.is_file():
                raise ValueError(f"Missing label for {image}: {label}")
            counts[split] += 1
    if fixed:
        yaml_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(f"Fixed {yaml_file}: {', '.join(fixed)}.")
    return counts, config["names"]


def remove_directories(paths, parent, description):
    """Remove only the named directories directly under the expected parent."""
    remaining = []
    parent = parent.resolve()
    for path in paths:
        if path.resolve() == parent / path.name and not path.is_symlink() and path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        if path.exists() or path.is_symlink():
            remaining.append(path)
    if remaining:
        print(f"Warning: {description} remain: " + ", ".join(str(path) for path in remaining))
    return remaining


def clean_stale_builds(data_dir, clean):
    stale = sorted(path for path in data_dir.iterdir()
                   if path.name.startswith((".b-", ".build-")) and (path.is_dir() or path.is_symlink()))
    if not stale:
        return
    print("Warning: previous build directories: " + ", ".join(str(path) for path in stale))
    if clean:
        if remove_directories(stale, data_dir, "previous build directories"):
            raise RuntimeError(f"Could not complete --clean-temp. {MOVE_HINT}")
    else:
        print("Use --clean-temp to remove these directories.")


def rollback_publish(stage, attempted, backups):
    for destination in reversed(attempted):
        try:
            if destination.exists():
                source_dir = stage / destination.name
                recovered = stage / ("unpublished-" + destination.name) if source_dir.exists() else source_dir
                move_dir(destination, recovered)
        except (OSError, RuntimeError) as error:
            print(f"Warning: could not move {destination} aside during rollback: {error}")
    for destination, backup in reversed(backups.items()):
        try:
            if destination.exists():
                print(f"Warning: could not restore {destination}; backup retained at {backup}. {MOVE_HINT}")
            else:
                move_dir(backup, destination)
        except (OSError, RuntimeError) as error:
            print(f"Warning: could not restore {destination} from {backup}: {error}")


def publish(data_dir, sources, classes, report):
    if not any(s.splits[split] for s in sources for split in SPLITS):
        raise ValueError("No images survived the merge; existing outputs were preserved.")
    data_dir = data_dir.resolve()
    destinations = [data_dir / output for output in classes]
    for destination in destinations:
        if (destination.resolve() != data_dir.resolve() / destination.name
                or destination.is_symlink() or destination.exists() and not destination.is_dir()):
            raise ValueError(f"Unexpected output path: {destination}")
    timestamp = datetime.now()
    while True:
        suffix = timestamp.strftime("%Y%m%d-%H%M%S")
        stage = data_dir / f".build-{suffix}"
        backup_paths = {dst: data_dir / f"{dst.name}.old-{suffix}" for dst in destinations}
        if not any(path.exists() or path.is_symlink() for path in (stage, *backup_paths.values())):
            break
        timestamp += timedelta(seconds=1)
    stage.mkdir()
    backups, attempted = {}, []
    try:
        for destination in destinations:
            source_dir = stage / destination.name
            stage_dataset(source_dir, destination, sources, classes[destination.name])
        (stage / "merged/_merge_report.md").write_text(report, encoding="utf-8")
        for destination in destinations:
            if destination.exists():
                backup = backup_paths[destination]
                move_dir(destination, backup)
                backups[destination] = backup
                if destination.exists():
                    raise RuntimeError(f"Backup saved at {backup}, but {destination} is still in use. {MOVE_HINT}")
        for destination in destinations:
            attempted.append(destination)
            move_dir(stage / destination.name, destination)
        summaries = {destination: validate_dataset(destination) for destination in destinations}
    except BaseException:
        rollback_publish(stage, attempted, backups)
        print(f"Publish failed. Build directory kept at {stage}.", flush=True)
        raise

    remove_directories(backups.values(), data_dir, "old output backups")
    remove_directories([stage], data_dir, "build directories")
    print("\nPublished datasets")
    for destination, (counts, names) in summaries.items():
        print(destination)
        print("  Images: " + ", ".join(f"{split} {count:,}" for split, count in counts.items()))
        class_items = names.items() if isinstance(names, dict) else enumerate(names)
        print("  Classes: " + ", ".join(f"{index}={name}" for index, name in class_items))


def write_previews(specs):
    try:
        from PIL import Image as PILImage, ImageDraw, ImageFont
    except ImportError:
        print("Preview skipped: Pillow is not installed.")
        return

    for spec in specs:
        dataset, _, requested = spec.partition(":")
        folder = RAW / dataset
        if not dataset or folder.resolve().parent != RAW.resolve() or not (folder / "data.yaml").is_file():
            print(f"Preview skipped: no local YOLO dataset named {dataset!r}.")
            continue
        names = source_names(folder / "data.yaml")
        selected = next((name for name in names.values() if name.casefold() == requested.strip().casefold()), None)
        if requested and selected is None:
            print(f"Preview skipped: class {requested!r} is absent from {dataset}.")
            continue

        files = list(source_files(folder))
        random.Random(f"{SEED}:{dataset}:{selected}").shuffle(files)
        width, height = 320, 320
        sheet = PILImage.new("RGB", (4 * width, 3 * height), "#202420")
        draw = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.load_default(size=15)
        except TypeError:
            font = ImageFont.load_default()
        tiles = 0
        for path, label in files:
            try:
                boxes = list(source_boxes(label, names, Counter()))
                if selected and not any(names[index] == selected for index, _, _ in boxes):
                    continue
                with PILImage.open(path) as original:
                    thumb = original.convert("RGB")
            except OSError:
                continue
            thumb.thumbnail((width - 8, height - 30), PILImage.Resampling.LANCZOS)
            cell_x, cell_y = tiles % 4 * width, tiles // 4 * height
            x, y = cell_x + (width - thumb.width) // 2, cell_y + (height - 26 - thumb.height) // 2
            sheet.paste(thumb, (x, y))
            # Draw the class being reviewed last so it stays visible in a dense frame.
            for index, box, _ in sorted(boxes, key=lambda entry: names[entry[0]] == selected):
                cx, cy, w, h = map(float, box)
                left, top = x + (cx - w / 2) * thumb.width, y + (cy - h / 2) * thumb.height
                right, bottom = x + (cx + w / 2) * thumb.width, y + (cy + h / 2) * thumb.height
                name = names[index]
                focus = name == selected
                color = "#ffdc74" if focus else "#8ae8ee"
                draw.rectangle((left, top, right, bottom), outline=color, width=3 if focus else 2)
                tag_width = draw.textlength(name, font=font) + 8
                tx = max(cell_x + 3, min(left, cell_x + width - 3 - tag_width))
                ty = max(cell_y, top - 19)
                draw.rectangle((tx, ty, tx + tag_width, ty + 19), fill="#161c17")
                draw.text((tx + 4, ty + 1), name, font=font, fill=color)
            caption = path.name
            if draw.textlength(caption, font=font) > width - 8:
                while draw.textlength(caption + "...", font=font) > width - 8:
                    caption = caption[:-1]
                caption += "..."
            draw.text((cell_x + 4, cell_y + height - 23), caption, font=font, fill="#ffffff")
            tiles += 1
            if tiles == 12:
                break

        if not tiles:
            print(f"Preview skipped: no readable images match {dataset}:{selected or 'all'}.")
            continue
        filename = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", selected or "all").rstrip(" .")
        output = DATA / "preview" / f"{dataset}__{filename}.jpg"
        output.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(output, "JPEG", quality=90)
        print(f"{output} ({tiles} images)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=int, default=3000, help="Maximum boxes per class per source (default: 3000)")
    parser.add_argument("--keep-empty", action="store_true", help="Keep images with no remaining labels")
    parser.add_argument("--clean-temp", action="store_true", help="Remove stale .b-* and .build-* directories before running")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print the report without writing files")
    mode.add_argument("--preview", action="append", metavar="DATASET[:SOURCE_CLASS]", help="Write a raw-source contact sheet; repeat for more sheets")
    args = parser.parse_args(argv)
    if args.clean_temp and args.dry_run:
        parser.error("--clean-temp and --dry-run cannot be combined")
    if DATA.is_dir():
        clean_stale_builds(DATA.resolve(), args.clean_temp)
    if args.preview:
        write_previews(args.preview)
        return
    if args.cap < 1:
        parser.error("--cap must be positive")
    config = read_yaml(CLASS_MAP)
    sources, skipped = collect(RAW, config, args.keep_empty)
    deduplicate(sources)
    for source in sources:
        cap_source(source, args.cap)
    split_groups(sources)
    classes = output_classes(sources)
    mapped = {target for entry in config.values() for target in mapping_for(entry).values()}
    omitted = [name for name in CLASSES if name in mapped and name not in classes["merged"].values()]
    report = make_report(sources, skipped, classes, omitted, args.cap, args.keep_empty)
    print(report, end="")
    if not args.dry_run:
        publish(DATA, sources, classes, report)


if __name__ == "__main__":
    main()

