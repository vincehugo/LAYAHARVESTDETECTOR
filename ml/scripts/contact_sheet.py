"""Preview a YOLO export with its own class names and bounding boxes."""
import argparse
import math
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .yolo_data import SPLITS, class_names, label_path, normalize, read_yaml, split_images, to_box
else:
    from yolo_data import SPLITS, class_names, label_path, normalize, read_yaml, split_images, to_box

PREVIEWS = Path(__file__).resolve().parents[2] / "ml/data/_previews"
COLORS = ("#ffbd59", "#7ee5ff", "#ff97ba", "#a6ef77", "#e3acff", "#ffff87")


def boxes(image, names):
    label = label_path(image)
    if not label.is_file():
        return []
    found = []
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if parts:
            index = int(parts[0])
            box = to_box(list(map(float, parts[1:])))
            if box:
                found.append((names[index], index, box))
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--split", choices=SPLITS, default="train")
    p.add_argument("--class", dest="name")
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.n < 1 or not (args.folder / "data.yaml").is_file():
        p.error("Provide a dataset folder containing data.yaml and a positive --n.")
    file = args.folder / "data.yaml"
    data = read_yaml(file)
    names = class_names(file, data)
    selected_class = normalize(args.name) if args.name else None
    if selected_class and selected_class not in {normalize(name) for name in names.values()}:
        p.error(f"Unknown class {args.name!r}. Available classes: {', '.join(names.values())}.")
    paths = split_images(args.folder, args.split, data)
    random.Random(42).shuffle(paths)
    selected = []
    for path in paths:
        annotations = boxes(path, names)
        if selected_class and not any(normalize(name) == selected_class for name, _, _ in annotations):
            continue
        selected.append((path, annotations))
        if len(selected) == args.n:
            break
    if not selected:
        p.error(f"No matching images in {args.folder} ({args.split}, class={args.name}).")
    sheet = Image.new("RGB", (1280, math.ceil(len(selected)/4)*320), "#202420")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (path, annotations) in enumerate(selected):
        with Image.open(path) as src:
            thumb = src.convert("RGB")
        thumb.thumbnail((318, 292), Image.Resampling.LANCZOS)
        x = (i % 4)*320 + (320-thumb.width)//2
        y = (i // 4)*320 + (292-thumb.height)//2
        sheet.paste(thumb, (x, y))
        for name, index, (cx, cy, w, h) in annotations:
            rect = (x+(cx-w/2)*thumb.width, y+(cy-h/2)*thumb.height,
                    x+(cx+w/2)*thumb.width, y+(cy+h/2)*thumb.height)
            color = COLORS[index % len(COLORS)]
            draw.rectangle(rect, outline=color, width=2)
            tx = max(x, min(rect[0], x+thumb.width-draw.textlength(name, font=font)-2))
            ty = max(y, rect[1]-12)
            draw.text((tx, ty), name, font=font, fill=color, stroke_width=1, stroke_fill="black")
        draw.text(((i%4)*320+3, (i//4)*320+296), path.name[:47], font=font, fill="white")
    suffix = "_" + selected_class if selected_class else ""
    out = args.out or PREVIEWS / f"{args.folder.name}_{args.split}{suffix}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, "JPEG", quality=90)
    print(f"{out.resolve()} ({len(selected)} images)")


if __name__ == "__main__":
    main()
