"""Train or resume a Harvest Detector model with Ultralytics on CUDA device 0."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
import io
import logging
from pathlib import Path
import re
import shutil
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "ml" / "runs"
DATASETS = {
    "merged": ROOT / "ml" / "data" / "merged" / "data.yaml",
    "defect": ROOT / "ml" / "data" / "merged_defect" / "data.yaml",
}
GIB = 1 << 30


class RunLog:
    """Stream to the console and save the same output under the new run."""

    def __init__(self, folder, console):
        self.folder = folder
        self.console = console
        self.encoding = console.encoding
        self.pending = io.StringIO()
        self.file = None

    def _attach(self):
        if self.file is None and self.folder.is_dir():
            self.file = (self.folder / "train.log").open("a", encoding="utf-8", buffering=1)
            self.file.write(self.pending.getvalue())
            self.pending.close()

    def write(self, message):
        self._attach()
        (self.file or self.pending).write(message)
        return self.console.write(message)

    def flush(self):
        self.console.flush()
        if self.file is not None:
            self.file.flush()

    def isatty(self):
        return self.console.isatty()

    def fileno(self):
        return self.console.fileno()

    def close(self):
        self._attach()
        (self.file or self.pending).close()


def available_name(base):
    name = base
    number = 2
    while (RUNS / name).exists() or (RUNS / name).is_symlink():
        name = f"{base}_{number}"
        number += 1
    return name


@contextmanager
def remove_generated_label_caches(data):
    from ultralytics.data.utils import check_det_dataset

    splits = check_det_dataset(data, autodownload=False)
    root = data.parent.resolve()
    generated = set()
    for split in ("train", "val", "test"):
        images = Path(splits[split]).resolve()
        cache = images.with_name("labels.cache")
        if cache.is_relative_to(root) and not cache.exists() and not cache.is_symlink():
            generated.add(cache)

    try:
        yield
    finally:
        for cache in sorted(generated):
            if cache.is_file() and not cache.is_symlink():
                cache.unlink()
                print(f"Removed generated label cache: {cache}")


def evaluate(weights, data, args, folder):
    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data), split="test", device=0, imgsz=args.imgsz, batch=args.batch,
        workers=args.workers, cache=False, project=str(folder), name="test", plots=True,
    )
    by_id = {
        int(class_id): metrics.box.class_result(index)
        for index, class_id in enumerate(metrics.box.ap_class_index)
    }
    print("\nClass | Precision | Recall | mAP50 | mAP50-95")
    print("--- | ---: | ---: | ---: | ---:")
    out = folder / "test_per_class.csv"
    with out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class_id", "class", "precision", "recall", "mAP50", "mAP50-95"])
        for class_id, name in sorted(model.names.items()):
            scores = by_id.get(class_id)
            row = [f"{score:.6f}" for score in scores] if scores is not None else [""] * 4
            writer.writerow([class_id, name, *row])
            print(" | ".join([name, *(value or "n/a" for value in row)]))
    print(f"Test metrics: {out}")


def run(args, folder):
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device 0 is unavailable. Install CUDA-enabled PyTorch before training.")
    free = shutil.disk_usage(RUNS if RUNS.is_dir() else RUNS.parent).free
    print(f"GPU: {torch.cuda.get_device_name(0)}. Output drive free: {free / GIB:.2f} GiB.")
    if free < 3 * GIB:
        raise RuntimeError("At least 3 GiB of free space is required for checkpoints and plots.")

    data = DATASETS[args.data]
    if not data.is_file():
        raise FileNotFoundError(data)
    checkpoint = folder / "weights" / "last.pt"
    if args.resume and not checkpoint.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint}")

    with remove_generated_label_caches(data):
        started = time.monotonic()
        if args.resume:
            model = YOLO(str(checkpoint))
            model.train(resume=True, device=0, data=str(data), cache=False, save_dir=str(folder))
        else:
            local = ROOT / args.model
            model = YOLO(str(local) if local.is_file() else args.model)
            model.train(
                data=str(data), device=0, amp=True, cache=False, workers=args.workers,
                batch=args.batch, imgsz=args.imgsz, epochs=args.epochs, patience=args.patience,
                project=str(RUNS), name=folder.name, plots=True, close_mosaic=10,
                exist_ok=False, fraction=args.fraction,
            )
        print(f"Training time: {time.monotonic() - started:.1f} s")
        actual_folder = Path(model.trainer.save_dir)
        weights = actual_folder / "weights" / "best.pt"
        if not weights.is_file():
            raise FileNotFoundError(f"Training did not produce best weights: {weights}")
        print(f"Best weights: {weights}")
        if (results := actual_folder / "results.png").is_file():
            print(f"Results plot: {results}")
        else:
            print(f"Results plot was not generated: {results}")
        try:
            evaluate(weights, data, args, actual_folder)
        except Exception as error:
            print(f"Test evaluation failed: {type(error).__name__}: {error}\nTrained weights: {weights}", file=sys.stderr)
            return 1
    return 0


def train(args, name):
    folder = RUNS / name
    log = RunLog(folder, sys.stdout)
    streams = []
    try:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                from ultralytics.utils import LOGGER

                for handler in LOGGER.handlers:
                    if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                        streams.append((handler, log.console if handler.stream is log else handler.stream))
                        handler.stream = log
                return run(args, folder)
            except KeyboardInterrupt:
                print(f"Training interrupted. Resume from a saved checkpoint with:\n"
                      f"python ml/scripts/train_local.py --data {args.data} --name {name} --resume")
                return 130
            except Exception as error:
                print(f"Training failed: {type(error).__name__}: {error}", file=sys.stderr)
                return 1
    finally:
        for handler, stream in streams:
            handler.stream = stream
        log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=DATASETS, default="merged")
    parser.add_argument("--name")
    parser.add_argument("--model", default="yolov8s.pt")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--fraction", type=float, help="Fraction of training images to use")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--smoke", action="store_true", help="Default to one epoch and 5%% of training data")
    args = parser.parse_args(argv)
    if args.epochs is None:
        args.epochs = 1 if args.smoke else 80
    if args.fraction is None:
        args.fraction = 0.05 if args.smoke else 1.0
    if min(args.epochs, args.imgsz, args.batch) < 1 or min(args.workers, args.patience) < 0:
        parser.error("epochs, imgsz and batch must be positive; workers and patience must be nonnegative")
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be greater than 0 and at most 1")
    base = args.name or ("smoke" if args.smoke else "v2" if args.data == "merged" else "defect_v1")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", base):
        parser.error("--name must be a single run name using letters, digits, hyphens and underscores")
    name = base if args.resume else available_name(base)
    return train(args, name)


if __name__ == "__main__":
    raise SystemExit(main())
