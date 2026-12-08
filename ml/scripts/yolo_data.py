"""YOLO export conventions shared by the merge and preview tools."""
import math
import re
from pathlib import Path

from PIL import Image
import yaml

SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {
    ".avif", ".bmp", ".dng", ".heic", ".heif", ".jpeg", ".jpg", ".mpo",
    ".png", ".tif", ".tiff", ".webp",
}


def normalize(name):
    return re.sub(r"[\W_]+", "_", str(name).strip().lower()).strip("_")


def read_yaml(file):
    return yaml.safe_load(file.read_text(encoding="utf-8-sig"))


def class_names(file, data=None):
    if data is None:
        data = read_yaml(file)
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names or not all(isinstance(name, str) for name in names.values()):
        raise ValueError(f"{file.name} must contain class names as a list or ID mapping")
    return dict(sorted((int(index), name) for index, name in names.items()))


def split_images(root, split, data=None):
    if data is None:
        data = read_yaml(root / "data.yaml")
    location = data.get("val", data.get("valid")) if split == "valid" else data.get(split)
    local = root / split / "images"
    if split == "valid" and not local.is_dir():
        local = root / "val" / "images"
    base = root / (data.get("path") or ".")
    sources = location if isinstance(location, list) else [location]
    images = set()
    for source in sources:
        path = base / source if source else local
        if source:
            # Roboflow exports use ../train/images even when data.yaml is next to train/.
            relative = Path(source)
            if relative.parts and relative.parts[0] == ".." and not data.get("path"):
                colocated = root.joinpath(*relative.parts[1:])
                if colocated.exists():
                    path = colocated
            # A copied export can still contain the original machine's absolute path.
            if not path.exists() and local.is_dir():
                path = local
        if path.is_dir():
            paths = path.rglob("*")
        elif path.suffix.lower() == ".txt" and path.is_file():
            paths = (path.parent / line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines())
        else:
            paths = [path]
        images.update(p.resolve() for p in paths if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())
    return sorted(images)


def label_path(image):
    images = next((p for p in image.parents if p.name == "images"), None)
    if images is None:
        return image.with_suffix(".txt")
    return (images.parent / "labels" / image.relative_to(images)).with_suffix(".txt")


def group_id(path):
    return Path(path).stem.split(".rf.", 1)[0]


def to_box(coords):
    if not all(math.isfinite(n) for n in coords):
        raise ValueError("non-finite label coordinate")
    if len(coords) == 4:
        x, y, w, h = coords
        left, right, top, bottom = x-w/2, x+w/2, y-h/2, y+h/2
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs, ys = coords[::2], coords[1::2]
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
    else:
        raise ValueError("invalid number of label coordinates")
    left, right = max(0, left), min(1, right)
    top, bottom = max(0, top), min(1, bottom)
    w, h = right-left, bottom-top
    if min(w, h) < 0.002:
        return None
    return (left+right)/2, (top+bottom)/2, w, h


def dhash(path):
    with Image.open(path) as image:
        pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    value = 0
    for row in range(8):
        for column in range(8):
            i = row * 9 + column
            value = (value << 1) | (pixels[i] > pixels[i + 1])
    return value
