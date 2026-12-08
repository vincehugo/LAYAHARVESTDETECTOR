# Harvest Detector

Harvest Lens reviews photos of tomatoes, chilies, and bell peppers for harvest readiness. Photo Review uses two YOLO checkpoints to identify ripeness stages, flag defects from the main model, and show possible damage from the defect model. It supports photo upload and webcam stills.

## Run the app

Put `main_best.pt` and `defect_best.pt` in `models/`. From the project root, run these commands in PowerShell. The existing CUDA-enabled PyTorch installation can stay in the virtual environment. [Checkpoint sources](models/README.md)

```powershell
.venv\Scripts\activate
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open a second terminal at the project root.

```powershell
cd frontend
npm install
npm run dev
```

Open [Photo Review](https://localhost:5173/?view=outlines) to upload a JPEG, PNG or WebP up to 10 MB, or take a still with **Use webcam**. Open **Settings** in the scanner or Photo Review to change thresholds and drawing options. Balanced uses 0.40 for fruit, 0.35 for a damage check, and 0.75 for damaged. The current photo updates after you pause the slider. Details shows the scores and thresholds behind the displayed result.

Use **Wrong?** beside a fruit to save a correction on the backend computer. Each entry in `feedback/YYYYMMDD/<uuid>/` contains the original photo (PNG and WebP are converted to full-resolution JPEG), the detection response, and the correction. To prepare provisional YOLO boxes for human review, run

```powershell
.\.venv\Scripts\python.exe scripts/export_feedback.py
```

The exporter prints counts and writes stage and damage drafts under `ml/data/feedback_export/`. Each sample covers one correction. A damage mark uses the fruit box as a coarse annotation. Healthy and non-fruit corrections have empty labels in their respective drafts. Review other objects and group copies of the same photo before assigning validation splits.

Test uploads in the [API test page](http://127.0.0.1:8000/docs) or check [detector readiness](http://127.0.0.1:8000/health). `MAIN_MODEL` and `DEFECT_MODEL` override the checkpoint paths. `CORS_ORIGINS` accepts a comma-separated list of browser origins. Vite proxies `/api` and `/health` to `http://127.0.0.1:8000`. Set `VITE_API_URL` before starting Vite to connect directly to a different backend.

## Try the demo

Clone the repository and open a terminal in the project root, the folder containing this README. The demo needs Node.js 22 or newer with npm. [Download Node.js](https://nodejs.org/en/download)

In PowerShell, run the following. The demo uses bundled photos and works without weights, camera access, or a backend.

```powershell
Set-Location frontend
npm.cmd ci
$env:VITE_MOCK = "1"
npm.cmd run dev
```

Open [Harvest Lens](http://localhost:5173), choose a **Demo frame**, and click **Capture photo**. The damaged and all-damaged frames are available in the same menu.

## Run the live camera with the v1 checkpoint

### 1. Set up the backend

Install Python 3.12 and open a terminal in the project root. PyTorch is installed with the backend dependencies. [Download Python](https://www.python.org/downloads/)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Get the trained Harvest Detector v1 checkpoint from the project maintainer. Save it as `models/v1_best.pt` and activate it. Model weights are stored separately from the source code. [Model weights instructions](models/README.md)

```powershell
.\.venv\Scripts\python.exe ml/scripts/set_current.py v1
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
```

Once the API starts, open [the local API test page](http://localhost:8000/docs) to try a photo. [Backend setup and troubleshooting](backend/README.md)

### 2. Start the frontend

Stop the demo if it is running. Open a second terminal in the project root and run the following. If you already installed the frontend dependencies for the demo, skip `npm.cmd ci`.

```powershell
Set-Location frontend
npm.cmd ci
Remove-Item Env:VITE_MOCK -ErrorAction SilentlyContinue
npm.cmd run dev
```

Open [Live camera](http://localhost:5173/?view=camera) and allow camera access or choose a photo. Vite forwards `/api` requests to the laptop backend on port 8000.

**On a phone.** Set `$env:VITE_LAN_HTTPS = "1"` before starting Vite. Connect the phone and laptop to the same Wi-Fi network or hotspot and open `https://<laptop-LAN-IP>:5173`. Keep both servers running and allow the laptop firewall to accept port 5173 on the private network. Camera access depends on the phone browser trusting the HTTPS certificate. [Frontend and phone setup](frontend/README.md)

**Optional summaries with Ollama.** Start Ollama and run `ollama pull qwen2.5:1.5b`. When Ollama is unavailable, the backend uses a built-in English summary. [Download Ollama](https://ollama.com/download)

**macOS and Linux.** Use `python3.12 -m venv .venv` and `.venv/bin/python` for the Python commands above. Use `cp .env.example .env` to create a missing `.env` and `npm` in place of `npm.cmd`. Start the demo with `VITE_MOCK=1 npm run dev` in `frontend/`. For live detection, run `unset VITE_MOCK` before `npm run dev`.

## Run tests

From the project root, with the backend and frontend dependencies installed.

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests
.\.venv\Scripts\python.exe -m pip install -r ml/requirements.txt
.\.venv\Scripts\python.exe -m pytest ml/tests
npm.cmd --prefix frontend run test
npm.cmd --prefix frontend run build
```

The API tests use fake vision and Ollama clients.

## Work with training data

For Roboflow downloads, set `ROBOFLOW_API_KEY` in your shell or the project-root `.env` using your private key from **Roboflow > Settings > API Keys**. Keep `.env` local and use `.env.example` as the shared template. Downloaded datasets, generated outputs, and model weights are Git-ignored.

From the project root, install the ML dependencies and preview the download plan.

```powershell
.\.venv\Scripts\python.exe -m pip install -r ml/requirements.txt
.\.venv\Scripts\python.exe ml/scripts/download_datasets.py --dry-run
```

For a fresh clone, run the downloader before previewing the merge. The last command publishes both datasets.

```powershell
.\.venv\Scripts\python.exe ml/scripts/download_datasets.py
.\.venv\Scripts\python.exe ml/scripts/build_merged_dataset.py --dry-run
.\.venv\Scripts\python.exe ml/scripts/build_merged_dataset.py
```

Downloads go into `ml/data/raw/`, with a report in `ml/data/raw/_report.md`. The builder creates `ml/data/merged/` and the separate `ml/data/merged_defect/` dataset. These experimental datasets use a different label scheme from the active v1 checkpoint. [Dataset sources and attribution](docs/dataset-sources.md) · [Download config](ml/configs/datasets.yaml) · [Class mapping](ml/configs/class_map.yaml)

## Train locally on an NVIDIA GPU

From the project root, use a virtual environment with CUDA-enabled PyTorch and Ultralytics. The smoke run uses one epoch and 5% of the main training split. Local training uses batch size 8, four workers, and disabled image caching by default.

```powershell
.\.venv\Scripts\python.exe ml/scripts/train_local.py --data merged --smoke --name smoke_3
.\.venv\Scripts\python.exe ml/scripts/train_local.py --data merged --name v2 --model yolov8s.pt --epochs 80 --patience 20
```

Run the commands in order. Use the printed run name for resume if a numeric suffix was added. Once `last.pt` has been saved, resume an interrupted run with the command below.

```powershell
.\.venv\Scripts\python.exe ml/scripts/train_local.py --data merged --name v2 --resume
```

Each completed run stores `train.log`, `weights/best.pt`, `results.png`, and `test_per_class.csv` under `ml/runs/<name>/`.

## Run combined inference

Place the trained checkpoints at `models/main_best.pt` and `models/defect_best.pt`. `--defect-mode both` is the default. Use `--defect-mode main_only` to run with only `models/main_best.pt`. From the project root, use one of the commands below for an image, a folder, or webcam 0. A video file also works with `--source`. The script selects CUDA device 0 when available and falls back to CPU. Use `--device cpu` to run on CPU explicitly.

```powershell
.\.venv\Scripts\python.exe ml/scripts/predict_combined.py --source "photos\tomato.jpg"
.\.venv\Scripts\python.exe ml/scripts/predict_combined.py --source "photos"
.\.venv\Scripts\python.exe ml/scripts/predict_combined.py --source 0
```

Press Ctrl+C to finish a webcam run. The output folder defaults to `ml/runs/predict_combined/` and gets a numeric suffix if it already exists. It contains annotated images or MP4 videos under `annotated/` and a `results.csv` with detections, confidences, pixel coordinates, and zero-based frame numbers.

The CLI uses its original default thresholds.

- **Damaged** covers fruit with a linked `chili_defect` prediction or a linked defect-model score of `0.60` or higher.
- **Check for damage** covers linked scores from `0.35` up to `0.60`. **Ready to harvest** and **Not ready** follow the fruit's stage when no damage verdict applies.
- The API returns unmatched defect boxes in `unlinked_defects`. The CLI CSV marks these rows with empty crop and stage fields.

The per-crop summary counts fruit by stage and verdict. Use `strict=false` in the API or `--no-strict` in the CLI to retain stage-based readiness for defect-model hits. Linked main-model `chili_defect` predictions still make those fruits damaged.

Overlapping fruit predictions compete by confidence across all crops and stages. The API exposes dropped fruit in `suppressed`. Each defect can link to one fruit when the fruit contains its center and covers at least half its box. Use `--link-threshold` in the CLI or `link_threshold` in the API to adjust the minimum coverage. Fruit rows report `defect_count` and the highest linked `defect_conf`.

Run `.\.venv\Scripts\python.exe ml/scripts/tune_defect_threshold.py` to compare defect confidence thresholds on the two test splits. The report is saved to `ml/runs/_defect_threshold.md`.

### Review object outlines

In Photo Review, switch between **Box**, **Ellipse**, and **Polygon**. Polygon mode uses MobileSAM. Put `mobile_sam.pt` in `models/` and restart the backend to enable it. The viewer uses ellipses when MobileSAM is unavailable or a mask falls outside its validation limits. [MobileSAM weights](https://docs.ultralytics.com/models/mobile-sam/#model-download)

The CLI draws ellipses by default. Use `--outline none` for boxes or `--outline sam` for MobileSAM polygons with ellipse fallback.

```powershell
.\.venv\Scripts\python.exe ml/scripts/predict_combined.py --source "photos\tomato.jpg" --outline sam
```
