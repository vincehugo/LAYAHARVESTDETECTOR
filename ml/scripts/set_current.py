"""Copy versioned model weights to models/current.pt."""

import argparse
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile


MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Version of the trained model, such as v1")
    args = parser.parse_args()
    if not re.fullmatch(r"v[1-9][0-9]*", args.version):
        parser.error("Expected a version like v1 or v2.")

    source = MODELS_DIR / f"{args.version}_best.pt"
    current = MODELS_DIR / "current.pt"
    if not source.is_file():
        parser.error(f"Weights not found at {source}")

    # Replacing the directory entry also detaches any existing link at current.pt.
    temporary = NamedTemporaryFile(dir=MODELS_DIR, prefix=".current-", suffix=".pt", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary, source.open("rb") as weights:
            shutil.copyfileobj(weights, temporary)
        temporary_path.replace(current)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(f"Copied {source.name} to {current}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
