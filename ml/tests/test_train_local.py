import os
import struct
import subprocess
import sys
import zlib

import pytest

from ml.scripts import train_local


def write_png(path, offset):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    rows = []
    for y in range(32):
        row = bytearray([0])
        for x in range(32):
            inside = 8 <= x < 24 and 8 <= y < 24
            row.extend((220, offset * 11, 40) if inside else (30, 70, 130))
        rows.append(bytes(row))
    header = struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))


def test_tiny_gpu_smoke_completes_without_dataset_caches(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    if not torch.cuda.is_available():
        pytest.skip("The one-epoch integration test requires a CUDA GPU.")

    data = tmp_path / "tiny.yaml"
    data.write_text("train: train/images\nval: valid/images\ntest: test/images\n"
                    "nc: 1\nnames: [tomato_unripe]\n", encoding="utf-8")
    offset = 0
    for split, count in (("train", 12), ("valid", 2), ("test", 2)):
        images, labels = [tmp_path / split / name for name in ("images", "labels")]
        images.mkdir(parents=True)
        labels.mkdir()
        for i in range(count):
            write_png(images / f"sample{i}.png", offset)
            (labels / f"sample{i}.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            offset += 1

    code = """
from pathlib import Path
import sys
from ml.scripts import train_local

fixture = Path(sys.argv[1])
train_local.DATASETS = {"merged": fixture / "tiny.yaml"}
train_local.RUNS = fixture / "runs"
raise SystemExit(train_local.main([
    "--data", "merged", "--name", "tiny_smoke", "--model", "yolov8n.yaml",
    "--epochs", "1", "--imgsz", "320", "--batch", "4", "--workers", "0",
]))
"""
    result = subprocess.run(
        [sys.executable, "-u", "-c", code, str(tmp_path)], cwd=train_local.ROOT,
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode == 0, (result.stdout + result.stderr)[-6000:]
    out = tmp_path / "runs" / "tiny_smoke"
    assert (out / "weights" / "best.pt").is_file()
    assert (out / "weights" / "last.pt").is_file()
    assert "tomato_unripe" in (out / "test_per_class.csv").read_text(encoding="utf-8")
    assert not any(path.suffix == ".cache" for split in ("train", "valid", "test")
                   for path in (tmp_path / split).rglob("*"))
