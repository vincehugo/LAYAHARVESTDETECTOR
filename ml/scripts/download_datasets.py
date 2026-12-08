"""Download Roboflow YOLOv8 exports and summarize the local datasets."""

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path, PureWindowsPath
import random
import re
import shutil
import stat
import sys
import time
from urllib.parse import quote, quote_plus, urlsplit
from uuid import uuid4
import zipfile

from dotenv import dotenv_values
import requests
import yaml

if __package__:
    from .yolo_data import IMAGE_EXTENSIONS, SPLITS, class_names, read_yaml
else:
    from yolo_data import IMAGE_EXTENSIONS, SPLITS, class_names, read_yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "ml" / "data" / "raw"
CONFIG_PATH = PROJECT_ROOT / "ml" / "configs" / "datasets.yaml"
API_URL = "https://api.roboflow.com"
KEY_PLACEHOLDERS = {"...", "your_api_key", "your_api_key_here", "your_roboflow_api_key", "replace_me"}
FORK_HINT = "Fork the project on Roboflow Universe, generate a version, then add the forked workspace/project to the config."
UNAVAILABLE = {401, 403, 404, 410}
RESPLIT_SEED = 42


@dataclass(frozen=True)
class Dataset:
    workspace: str
    project: str
    version: int | None = None
    task: str | None = None
    enabled: bool = True
    reason: str = ""
    folder: str | None = None
    manually_provided: bool = False

    @property
    def slug(self):
        return f"{self.workspace}/{self.project}"

    @property
    def local_name(self):
        return self.folder or f"{self.workspace}__{self.project}"


@dataclass
class Result:
    status: str
    why: str
    details: list[str] = field(default_factory=list)


class UnusableProject(ValueError):
    pass


class ApiError(RuntimeError):
    pass


def read_api_key():
    def usable(value):
        key = (value or "").strip()
        if key.lower().strip("<>") in KEY_PLACEHOLDERS or key.startswith("${"):
            return ""
        return key

    key = usable(os.environ.get("ROBOFLOW_API_KEY"))
    if key:
        return key
    values = dotenv_values(PROJECT_ROOT / ".env", encoding="utf-8-sig", interpolate=False)
    return usable(values.get("ROBOFLOW_API_KEY"))


def redact(message, api_key):
    # Never emit raw HTTP errors or URLs. Also protect text read from export metadata.
    message = re.sub(r"""https?://[^\s<>"']+""", "[URL redacted]", message)
    for secret in {api_key, quote(api_key, safe=""), quote_plus(api_key, safe="")} - {""}:
        message = message.replace(secret, "[redacted]")
    return message


def load_datasets():
    datasets = [Dataset(**entry) for entry in read_yaml(CONFIG_PATH)]
    slugs, folders = set(), set()
    for dataset in datasets:
        if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", part)
                   for part in (dataset.workspace, dataset.project)):
            raise ValueError("Workspace and project must be Roboflow slugs.")
        if dataset.version is not None and (type(dataset.version) is not int or dataset.version < 1):
            raise ValueError(f"{dataset.slug}: version must be a positive integer.")
        if dataset.task not in (None, "detection", "segmentation") or type(dataset.enabled) is not bool:
            raise ValueError(f"{dataset.slug}: invalid task or enabled value.")
        if type(dataset.manually_provided) is not bool:
            raise ValueError(f"{dataset.slug}: manually_provided must be a boolean.")
        if not dataset.enabled and not dataset.reason:
            raise ValueError(f"{dataset.slug}: disabled datasets need a reason.")
        if dataset.folder and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_. -]*[A-Za-z0-9]", dataset.folder):
            raise ValueError(f"{dataset.slug}: folder must be a single local name.")
        slug, folder = dataset.slug.casefold(), dataset.local_name.casefold()
        if slug in slugs or folder in folders:
            raise ValueError(f"{dataset.slug}: duplicate project or output folder.")
        slugs.add(slug)
        folders.add(folder)
    return datasets


def api_get(session, path, api_key):
    try:
        return session.get(f"{API_URL}/{path}", params={"api_key": api_key},
                           timeout=(10, 30), allow_redirects=False)
    except requests.Timeout:
        raise ApiError("Roboflow request timed out. No HTTP status was received.") from None
    except requests.RequestException:
        raise ApiError("Could not connect to api.roboflow.com. No HTTP status was received.") from None


def read_response(response, operation):
    try:
        payload = response.json()
        if isinstance(payload, dict):
            return payload
    except ValueError:
        pass
    raise ApiError(f"{operation} returned invalid JSON (HTTP {response.status_code}).")


def discover_versions(session, dataset, api_key):
    response = api_get(session, dataset.slug, api_key)
    status = response.status_code
    if status in UNAVAILABLE:
        raise UnusableProject(f"Project metadata unavailable (HTTP {status}). {FORK_HINT}")
    if status != 200:
        raise ApiError(f"Version lookup failed (HTTP {status}).")
    payload = read_response(response, "Version lookup")
    project = payload.get("project")
    if not isinstance(project, dict):
        project = {}
    if "classif" in str(project.get("type", "")).lower():
        raise UnusableProject("Classification-only project (HTTP 200); no detection annotations.")
    versions = payload.get("versions", project.get("versions"))
    numbers = set()
    if isinstance(versions, list):
        for item in versions:
            version = (item.get("id") or item.get("version")) if isinstance(item, dict) else item
            if isinstance(version, (int, str)) and (number := str(version).rsplit("/", 1)[-1]).isdigit():
                if int(number) > 0:
                    numbers.add(int(number))
    if not numbers:
        raise UnusableProject(f"Roboflow returned no accessible dataset versions (HTTP {status}). {FORK_HINT}")
    if dataset.version is not None:
        if dataset.version not in numbers:
            raise UnusableProject(f"Configured v{dataset.version} is missing from the version list (HTTP {status}). {FORK_HINT}")
        return [dataset.version]
    return sorted(numbers, reverse=True)


def export_link(session, dataset, version, api_key):
    path = f"{dataset.slug}/{version}/yolov8"
    deadline = time.monotonic() + 300
    while True:
        response = api_get(session, path, api_key)
        status = response.status_code
        if status in UNAVAILABLE | {400, 422}:
            raise UnusableProject(f"v{version} does not offer a YOLOv8 export (HTTP {status})")
        if status not in (200, 202):
            raise ApiError(f"v{version} export request failed (HTTP {status}).")
        payload = read_response(response, f"v{version} export")
        export = payload.get("export")
        link = export.get("link") if isinstance(export, dict) else None
        if status == 200 and isinstance(link, str) and urlsplit(link).scheme == "https":
            return link
        if status == 200 and payload.get("ready") is not False:
            raise UnusableProject(f"v{version} returned no HTTPS export link (HTTP 200)")
        if time.monotonic() >= deadline:
            raise ApiError(f"v{version} export did not become ready (HTTP {status}).")
        time.sleep(3)


def fetch_archive(session, link, archive, version):
    try:
        with session.get(link, timeout=(10, 120), stream=True) as response:
            if response.status_code in UNAVAILABLE:
                raise UnusableProject(f"v{version} archive unavailable (HTTP {response.status_code})")
            if response.status_code != 200:
                raise ApiError(f"v{version} archive request failed (HTTP {response.status_code}).")
            with archive.open("wb") as file:
                for chunk in response.iter_content(1024 * 1024):
                    file.write(chunk)
    except requests.RequestException:
        raise ApiError(f"v{version} archive transfer failed.") from None


def extract_archive(archive, folder):
    with zipfile.ZipFile(archive) as export:
        members = set()
        for item in export.infolist():
            parts = item.filename.rstrip("/").split("/")
            if any(part in ("", ".", "..") or part.endswith((".", " "))
                   or re.search(r'[\x00-\x1f\\:<>|?*"]', part) or PureWindowsPath(part).is_reserved()
                   for part in parts):
                raise ValueError("Export archive contains an unsafe path.")
            canonical = "/".join(parts).casefold()
            if canonical in members or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Export archive contains a duplicate path or symbolic link.")
            members.add(canonical)
        export.extractall(folder)


def split_dirs(folder):
    """Locate the three image/label trees in a Roboflow YOLO export."""
    valid = "val" if (folder / "val").is_dir() and not (folder / "valid" / "images").is_dir() else "valid"
    return dict(zip(SPLITS, (folder / "train", folder / valid, folder / "test")))


def images_by_split(folder):
    images = {}
    for split, directory in split_dirs(folder).items():
        images[split] = sorted(path for path in (directory / "images").rglob("*")
                               if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file())
    return images


def label_for(image, directory):
    relative = image.relative_to(directory / "images")
    return (directory / "labels" / relative).with_suffix(".txt")


def split_counts(images):
    return {split: len(paths) for split, paths in images.items()}


def needs_resplit(counts):
    return 2 * counts["train"] < sum(counts.values())


def image_counts_line(counts):
    return "- Images: " + ", ".join(f"{split} {count}" for split, count in counts.items())


def warning_lines(counts):
    total = sum(counts.values())
    if needs_resplit(counts):
        return [f"- Warning: train has {counts['train']}/{total} images ({counts['train'] / total:.1%}), under 50%."]
    return []


def summarize_dataset(folder, images):
    data_file = folder / "data.yaml"
    counts = split_counts(images)
    split_details = [image_counts_line(counts), *warning_lines(counts)]
    if not data_file.is_file():
        return split_details, False

    data = read_yaml(data_file)
    names = class_names(data_file, data)
    license_name = (data.get("roboflow") or {}).get("license")
    readme = folder / "README.dataset.txt"
    if not license_name and readme.is_file():
        match = re.search(r"^License:[ \t]*(.+)$", readme.read_text(encoding="utf-8-sig"), re.MULTILINE)
        license_name = match[1].strip() if match else None
    rows = [f"- Classes: {json.dumps(list(names.values()), ensure_ascii=False)}",
            f"- License: {license_name or 'verify on the Roboflow page'}", *split_details,
            "", "| Source class | Train | Valid | Test |", "|---|---:|---:|---:|"]
    boxes = {}
    for split, directory in split_dirs(folder).items():
        boxes[split] = Counter()
        for label in {label_for(image, directory) for image in images[split]}:
            if label.is_file():
                for line in label.read_text(encoding="utf-8-sig").splitlines():
                    parts = line.split()
                    if len(parts) >= 5 and len(parts) % 2 == 1 and parts[0].isdigit():
                        boxes[split][int(parts[0])] += 1
    for index, name in names.items():
        rows.append(f"| {name} | " + " | ".join(str(boxes[split][index]) for split in SPLITS) + " |")
    return rows, any(boxes[split][index] for index in names for split in SPLITS)


def polygon_box(parts):
    coords = [float(value) for value in parts[1:]]
    if len(coords) < 6 or len(coords) % 2 or not all(map(math.isfinite, coords)):
        raise ValueError("Invalid YOLO polygon coordinates.")
    xs, ys = coords[::2], coords[1::2]
    left, right = max(0.0, min(xs)), min(1.0, max(xs))
    top, bottom = max(0.0, min(ys)), min(1.0, max(ys))
    if right <= left or bottom <= top:
        raise ValueError("YOLO polygon has no area inside the image.")
    box = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
    return " ".join([parts[0], *(f"{value:.10g}" for value in box)])


def convert_polygons(folder):
    converted = 0
    for directory in split_dirs(folder).values():
        for label in (directory / "labels").rglob("*.txt"):
            lines = label.read_text(encoding="utf-8-sig").splitlines()
            if not any(len(line.split()) > 5 for line in lines):
                continue
            try:
                boxed = [polygon_box(parts) if len(parts := line.split()) > 5 else line for line in lines]
            except ValueError:
                raise UnusableProject(f"Invalid polygon in {label.relative_to(folder)}.") from None
            backup = folder / "labels_polygon_backup" / label.relative_to(folder)
            backup.parent.mkdir(parents=True, exist_ok=True)
            if backup.exists():
                raise UnusableProject("An existing polygon backup conflicts with the export labels.")
            shutil.copyfile(label, backup)
            label.write_text("\n".join(boxed) + "\n", encoding="utf-8")
            converted += 1
    return converted


def resplit_dataset(folder, images):
    """Shuffle paired images/labels inside a staging directory before publication."""
    directories = split_dirs(folder)
    shuffled = [(split, image) for split in SPLITS for image in images[split]]
    random.Random(RESPLIT_SEED).shuffle(shuffled)
    size = len(shuffled)
    train_end, valid_end = (8 * size + 5) // 10, (9 * size + 5) // 10
    partitions = (shuffled[:train_end], shuffled[train_end:valid_end], shuffled[valid_end:])
    staging = folder.parent / "resplit"
    staging.mkdir()
    moves = []
    label_uses = Counter(label_for(image, directories[source]) for source, image in shuffled)
    used = set()
    for target, partition in zip(SPLITS, partitions):
        for source, image in partition:
            label = label_for(image, directories[source])
            relative = image.relative_to(directories[source] / "images")
            target_dir = directories[target]
            target_image = target_dir / "images" / relative
            target_label = label_for(target_image, target_dir)
            suffix = 0
            while str(target_label).casefold() in used or (
                target_label.exists() and target_label not in label_uses
            ):
                suffix += 1
                target_image = target_dir / "images" / relative.with_stem(f"{relative.stem}_{suffix}")
                target_label = label_for(target_image, target_dir)
            used.add(str(target_label).casefold())
            pairs = [(image, target_image), (label, target_label)]
            if label.is_file():
                backup = folder / "labels_polygon_backup" / label.relative_to(folder)
                target_backup = folder / "labels_polygon_backup" / target_label.relative_to(folder)
                pairs.append((backup, target_backup))
            for original, destination in pairs:
                if original.is_file():
                    temporary = staging / str(len(moves))
                    shutil.copyfile(original, temporary)
                    moves.append((original, temporary, destination))
    for original in {entry[0] for entry in moves}:
        original.unlink()
    for _, temporary, destination in moves:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ValueError("Resplit would overwrite an unrelated file.")
        temporary.rename(destination)

    data_file = folder / "data.yaml"
    data = read_yaml(data_file)
    for key in ("path", "valid"):
        data.pop(key, None)
    for split, directory in directories.items():
        (directory / "images").mkdir(parents=True, exist_ok=True)
        data["val" if split == "valid" else split] = f"{directory.name}/images"
    data_file.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def install_dataset(staged, destination, force):
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError("Dataset destination must be a regular directory.")
    if destination.exists() and not force:
        return False
    backup = staged.parent.with_name(staged.parent.name + "-previous")
    if destination.exists():
        destination.rename(backup)
    try:
        staged.rename(destination)
    except BaseException:
        if backup.exists() and not destination.exists():
            try:
                backup.rename(destination)
            except OSError:
                raise OSError(f"Could not restore the original export; it is preserved in {backup.name}.") from None
        raise
    if backup.exists():
        shutil.rmtree(backup)
    return True


def resplit_note(counts):
    return (f"Resplit 80/10/10 with seed {RESPLIT_SEED} "
            f"(previously train {counts['train']}, valid {counts['valid']}, test {counts['test']}).")


def resplit_existing(destination, counts):
    stage = RAW_DIR / f".resplit-{uuid4().hex}"
    stage.mkdir()
    try:
        staged = stage / "dataset"
        shutil.copytree(destination, staged)
        resplit_dataset(staged, images_by_split(staged))
        details, usable = summarize_dataset(staged, images_by_split(staged))
        if not usable:
            raise UnusableProject("Local export has no usable detection labels after resplitting.")
        install_dataset(staged, destination, force=True)
        return Result("Resplit", resplit_note(counts), [*warning_lines(counts), *details])
    finally:
        shutil.rmtree(stage)


def download_dataset(session, dataset, versions, destination, args, api_key):
    problems = []
    for version in versions:
        stage = RAW_DIR / f".export-{uuid4().hex}"
        stage.mkdir()
        try:
            link = export_link(session, dataset, version, api_key)
            archive = stage / "export.zip"
            fetch_archive(session, link, archive, version)
            staged = stage / "dataset"
            extract_archive(archive, staged)
            if not (staged / "data.yaml").is_file():
                raise UnusableProject(f"v{version} has no YOLO data.yaml")
            images = images_by_split(staged)
            original_counts = split_counts(images)
            notes = []
            if args.resplit and needs_resplit(original_counts):
                resplit_dataset(staged, images)
                images = images_by_split(staged)
                notes += [f"- {resplit_note(original_counts)}", *warning_lines(original_counts)]
            converted = convert_polygons(staged)
            if converted:
                notes.append(f"- Converted polygons in {converted} label files. Originals are in labels_polygon_backup/.")
            details, usable = summarize_dataset(staged, images)
            if not usable:
                raise UnusableProject(f"v{version} has no usable detection labels")
            if not install_dataset(staged, destination, args.force):
                return Result("Skipped", "Folder appeared during download; preserved the existing export.")
            return Result("Downloaded", f"v{version}", [*notes, *details])
        except UnusableProject as error:
            problems.append(str(error))
        finally:
            shutil.rmtree(stage)
    raise UnusableProject("; ".join(problems) + f". {FORK_HINT}")


def process_dataset(session, dataset, args, api_key):
    destination = RAW_DIR / dataset.local_name
    if destination.is_symlink() or destination.resolve().parent != RAW_DIR.resolve():
        return Result("Failed", "Dataset folder points outside its expected location.")

    if not dataset.enabled:
        details = []
        if destination.is_dir():
            images = images_by_split(destination)
            counts = split_counts(images)
            details = [image_counts_line(counts), *warning_lines(counts)]
            if not args.dry_run:
                try:
                    details, _ = summarize_dataset(destination, images)
                except (OSError, ValueError, yaml.YAMLError):
                    details.append("- Local annotation details unavailable.")
        return Result("Disabled", dataset.reason, details)

    if destination.exists() and not destination.is_dir():
        return Result("Failed", "A file already occupies the dataset folder path.")
    if dataset.manually_provided and not destination.is_dir():
        return Result("Unusable", f"Manually provided export expected at {destination}.")
    if destination.is_dir() and (dataset.manually_provided or not args.force or args.resplit):
        images = images_by_split(destination)
        counts = split_counts(images)
        warnings = warning_lines(counts)
        if args.resplit and warnings and args.force and not dataset.manually_provided:
            if args.dry_run:
                return Result("Would resplit", resplit_note(counts), warnings)
            return resplit_existing(destination, counts)
        why = "Manually provided export." if dataset.manually_provided else "Folder already exists."
        if args.resplit and not dataset.manually_provided:
            if warnings:
                why += " Use --force with --resplit to update this existing folder."
            else:
                why += " Train already holds at least 50% of images."
        if args.dry_run:
            return Result("Skipped", why, warnings)
        details, usable = summarize_dataset(destination, images)
        if not usable:
            return Result("Unusable", "Existing folder has no YOLO metadata or usable detection boxes.", details)
        return Result("Skipped", why, details)
    try:
        versions = discover_versions(session, dataset, api_key)
    except (UnusableProject, ApiError) as error:
        warnings = warning_lines(split_counts(images_by_split(destination))) if destination.is_dir() else []
        return Result("Unusable" if isinstance(error, UnusableProject) else "Failed", str(error), warnings)
    if args.dry_run:
        version_list = ", ".join(f"v{version}" for version in versions)
        action = "refresh the existing folder" if destination.is_dir() else "create the dataset folder"
        why = f"Would {action}; try {version_list} in order (export availability unverified)."
        if dataset.task:
            why += f" Configured task: {dataset.task}."
        if args.resplit:
            why += " Would resplit if train holds under 50%."
        warnings = warning_lines(split_counts(images_by_split(destination))) if destination.is_dir() else []
        return Result("Would download", why, warnings)
    return download_dataset(session, dataset, versions, destination, args, api_key)


def write_report(sections, summary):
    report = RAW_DIR / "_report.md"
    temp = RAW_DIR / f".report-{uuid4().hex}.md"
    try:
        temp.write_text(
            f"# Roboflow dataset report\n\n{summary}\n\n" + "\n\n".join(sections) + f"\n\n{summary}\n",
            encoding="utf-8",
        )
        temp.replace(report)
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Allow updates to existing dataset folders")
    parser.add_argument("--resplit", action="store_true", help="Resplit skewed exports 80/10/10; use with --force for existing folders")
    parser.add_argument("--dry-run", action="store_true", help="Show local and version-lookup results without writing or requesting exports")
    args = parser.parse_args(argv)

    api_key = read_api_key()
    if not api_key:
        print('ROBOFLOW_API_KEY is missing. In PowerShell set $env:ROBOFLOW_API_KEY="...", '
              'or add ROBOFLOW_API_KEY=... to the repo-root .env. Replace ... with your private '
              'key from Roboflow Settings > API Keys.', file=sys.stderr)
        return 1
    try:
        datasets = load_datasets()
    except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
        print(redact(f"Invalid dataset config: {error}", api_key), file=sys.stderr)
        return 1

    if not args.dry_run:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
    else:
        print("Dry run: version lookups only; datasets and report will not be changed.")
    sections = []
    counts = Counter()
    with requests.Session() as session:
        for dataset in datasets:
            try:
                result = process_dataset(session, dataset, args, api_key)
            except UnusableProject as error:
                result = Result("Unusable", str(error))
            except (ApiError, OSError, ValueError, yaml.YAMLError, zipfile.BadZipFile) as error:
                result = Result("Failed", f"{type(error).__name__}: {error}")
            counts[result.status] += 1
            print(redact(f"{dataset.slug}: {result.status} | {result.why}", api_key), flush=True)
            for warning in result.details:
                if warning.startswith("- Warning:"):
                    print(redact(f"  {warning}", api_key))
            sections.append(redact("\n".join([f"## {dataset.local_name}", "",
                                            f"- Status: {result.status}", f"- Why: {result.why}",
                                            *result.details]), api_key))

    summary = ", ".join(f"{counts[status]} {status.lower()}"
                        for status in ("Downloaded", "Skipped", "Unusable", "Disabled", "Failed"))
    extras = [f"{counts[status]} {status.lower()}" for status in ("Resplit", "Would download", "Would resplit")
              if counts[status]]
    summary = ", ".join([summary, *extras]) + "."
    if not args.dry_run:
        write_report(sections, summary)
        print(f"Report saved to {RAW_DIR / '_report.md'}.")
    print(summary)
    return int(counts["Failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())

