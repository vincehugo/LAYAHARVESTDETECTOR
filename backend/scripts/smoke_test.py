import argparse
import json
import mimetypes
import sys
from pathlib import Path

import httpx


def main() -> int:
    parser = argparse.ArgumentParser(description="Send a photo to the Harvest Detector API.")
    parser.add_argument("photo", type=Path)
    parser.add_argument("--url", default="http://localhost:8000", help="Base URL of the backend")
    args = parser.parse_args()
    if not args.photo.is_file():
        parser.error(f"Photo not found: {args.photo}")

    content_type = mimetypes.guess_type(args.photo.name)[0] or "application/octet-stream"
    try:
        with args.photo.open("rb") as photo, httpx.Client(timeout=120, trust_env=False) as client:
            response = client.post(
                f"{args.url.rstrip('/')}/api/analyze",
                files={"file": (args.photo.name, photo, content_type)},
            )
        result = response.json()
    except (OSError, httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
        print(f"Smoke test failed: {error}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not response.is_success:
        print(f"HTTP {response.status_code}", file=sys.stderr)
        return 1
    print(f"Inference {result['inference_ms']} ms, summary {result['llm_ms']} ms.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
