# Harvest Detector backend

Run these PowerShell commands from the project root. Ultralytics installs
PyTorch, which is a large download. CPU inference is fine for YOLOv8n.

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
ollama pull qwen2.5:1.5b
```

If `.env` already exists, use `.env.example` to see the available backend
settings and add any overrides you need. Save the combined checkpoints as
`models/main_best.pt` and `models/defect_best.pt`. Override their location with
`MAIN_MODEL` and `DEFECT_MODEL`. The optional v1 live camera uses `models/current.pt`.
Start the Ollama desktop app or run `ollama serve` in a separate terminal if
Ollama is stopped. The backend can use its English summary template whenever
Ollama is unavailable.

Start the API.

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open [the local API test page](http://localhost:8000/docs), select a photo, and
choose **Detect** or **Analyze**. The page and OpenAPI schema work offline.
**Detect** returns combined detections and per-crop harvest counts. **Analyze**
returns a v1 harvest verdict and optional Ollama summary. `/health` reports
combined model availability and device. `/api/health` and `/api/live` support the v1 live camera.

Use a second terminal for a CLI smoke test or for the mocked test suite.

```powershell
.\.venv\Scripts\python.exe backend/scripts/smoke_test.py "path\to\photo.jpg"
.\.venv\Scripts\python.exe -m pytest backend/tests
```

For canvas overlays, `image.width` and `image.height` describe the image after EXIF
rotation and downscaling. `/api/detect` returns a normalized `box`, optional normalized
polygon, and normalized ellipse center and radii. It accepts JPEG, PNG, and WebP up to
10 MB and downsizes the longer side to 2000 px. Pass `conf_main` (0.20–0.80), `check_conf` (0.20–0.80), `damaged_conf` (0.40–0.95), `defect_mode`, or `outline` as query parameters. The check threshold must be lower than the damaged threshold. The response includes the applied `thresholds` and each fruit’s highest linked `damage_conf`, or null when it has no linked spots. The CLI smoke command above exercises `/api/analyze`.

**Phone access.** The phone camera needs HTTPS. If the React app is served over
HTTPS (Vite basic-ssl) it cannot call this backend over plain http (mixed content).
The Vite dev server proxies `/api` and `/health` to `http://127.0.0.1:8000`.
Set `CORS_ORIGINS` for direct requests from custom frontend origins.
