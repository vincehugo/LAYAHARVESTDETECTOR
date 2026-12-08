"""Package the merged YOLO dataset for upload to Colab."""

from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MERGED_DIR = PROJECT_ROOT / "ml" / "data" / "merged"
ARCHIVE_PATH = PROJECT_ROOT / "merged.zip"
IMAGE_EXTENSIONS = {
    ".avif", ".bmp", ".dng", ".heic", ".heif", ".jpeg", ".jpg", ".mpo",
    ".png", ".tif", ".tiff", ".webp",
}


def main():
    if not MERGED_DIR.is_dir():
        print(f"Merged dataset folder does not exist: {MERGED_DIR}", file=sys.stderr)
        return 1
    if not (MERGED_DIR / "data.yaml").is_file():
        print(f"Warning: data.yaml is missing from {MERGED_DIR}", file=sys.stderr)

    # Publish the archive only once it has been written successfully.
    temporary = NamedTemporaryFile(
        dir=ARCHIVE_PATH.parent, prefix=".merged-", suffix=".zip", delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary, ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            archive.write(MERGED_DIR, arcname="merged")
            for path in sorted(MERGED_DIR.rglob("*")):
                archive.write(path, arcname=path.relative_to(MERGED_DIR.parent).as_posix())
        temporary_path.replace(ARCHIVE_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)

    size = ARCHIVE_PATH.stat().st_size
    print(f"Archive: {ARCHIVE_PATH}")
    print(f"Size: {size / (1024 ** 2):.2f} MiB ({size:,} bytes)")
    for split in ("train", "valid", "test"):
        image_dir = MERGED_DIR / split / "images"
        count = sum(
            path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            for path in image_dir.rglob("*")
        )
        print(f"{split}: {count:,} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
