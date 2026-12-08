import json
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from ml.scripts.combined_inference import CombinedPrediction

from backend.app import config
from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.schemas import CombinedDetection
from backend.app.services import combined, llm, vision


class FakeVision:
    names = {0: "tomato_ripe", 1: "pepper_unripe"}

    def __init__(self):
        self.images = []
        self.detections = [{
            "class_name": "pepper_unripe", "confidence": 0.55,
            "box_norm": (0.25, 0.25, 0.75, 0.75), "box_px": (2.0, 1.0, 6.0, 3.0),
        }]

    def predict(self, image):
        self.images.append((image.size, image.mode))
        return self.detections


class FakeOllama:
    def __init__(self):
        self.down = False
        self.summary = "  The bell pepper is still green and should wait.  "
        self.prompts = []
        self.timeouts = {}

    def handle(self, request):
        self.timeouts[request.url.path] = request.extensions["timeout"]["read"]
        if request.url.path == "/api/tags":
            if self.down:
                raise httpx.ConnectError("Ollama is offline", request=request)
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:1.5b"}]})
        assert request.url.path == "/api/generate"
        payload = json.loads(request.content)
        if "prompt" not in payload:
            return httpx.Response(200, json={})
        self.prompts.append(payload)
        if self.down:
            raise httpx.ConnectError("Ollama is offline", request=request)
        return httpx.Response(200, json={"response": self.summary})


@pytest.fixture
def api(monkeypatch, tmp_path):
    engine, ollama = FakeVision(), FakeOllama()
    load_calls = []

    def load_vision(settings):
        load_calls.append(settings.model_path)
        return engine

    monkeypatch.setattr(config, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setattr(vision, "load_vision", load_vision)
    monkeypatch.setattr(combined, "load_combined", lambda _: None)
    monkeypatch.setattr(llm, "ollama_client", lambda settings, timeout: httpx.AsyncClient(
        base_url=settings.ollama_url, timeout=timeout, transport=httpx.MockTransport(ollama.handle)
    ))
    settings = Settings(
        model_path=tmp_path / "fake.pt", max_upload_mb=0.001, conf_threshold=0.4,
        uncertain_below=0.6, ollama_model="qwen2.5:1.5b", ollama_timeout=60,
        ollama_keep_alive="30m", summary_language="English", allowed_origins="*",
    )
    with TestClient(create_app(settings)) as client:
        yield client, engine, ollama
    assert load_calls == [settings.model_path]


def image_bytes(fmt="PNG", size=(8, 4)):
    with BytesIO() as buffer, Image.new("RGB", size) as image:
        image.save(buffer, format=fmt)
        return buffer.getvalue()


def post_photo(client, endpoint):
    return client.post(f"/api/{endpoint}", files={"file": ("user_filename.png", image_bytes(), "image/png")})


def test_health(api):
    client, _, ollama = api
    response = client.get("/api/health")
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "ok"
    assert result["model_loaded"] is True
    assert result["model_path"].endswith("fake.pt")
    assert result["classes"] == ["tomato_ripe", "pepper_unripe"]
    assert result["ollama_model"] == "qwen2.5:1.5b"
    assert result["ollama_reachable"] is result["ollama_model_available"] is True
    assert ollama.timeouts["/api/tags"] == 2
    ollama.down = True
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["ollama_reachable"] is False


def test_detect_has_no_summary(api):
    client, engine, ollama = api
    response = post_photo(client, "live")
    assert response.status_code == 200
    result = response.json()
    assert set(result) == {"image", "detections", "inference_ms"}
    assert result["image"] == {"width": 8, "height": 4}
    assert result["inference_ms"] >= 0
    assert result["detections"] == [{
        "veggie": "pepper", "state": "unripe", "confidence": 0.55,
        "box_norm": [0.25, 0.25, 0.75, 0.75], "box_px": [2.0, 1.0, 6.0, 3.0],
    }]
    assert engine.images == [((8, 4), "RGB")]
    assert not ollama.prompts


def outline_detection():
    return {
        "id": 1,
        "crop": "tomato", "stage": "ripe", "defective": False, "main_conf": 0.91, "defect_conf": None,
        "defect_source": "none", "possible_damage": False, "defect_count": 0,
        "status": "ready", "damage_conf": None, "linked_defects": [],
        "box": (0.25, 0.25, 0.75, 0.75),
        "shape_type": "polygon", "polygon": [(0.25, 0.5), (0.5, 0.25), (0.75, 0.5)],
        "ellipse": {"cx": 0.5, "cy": 0.5, "rx": 0.25, "ry": 0.25, "angle": 0.0},
    }


def test_outline_response_and_sam_fallback(api, monkeypatch):
    client, _, _ = api
    assert post_photo(client, "detect").status_code == 503
    assert client.get("/health").json() == {"status": "degraded", "device": None, "models_loaded": False}
    client.app.state.combined = SimpleNamespace(sam=object())
    polygon = {**outline_detection(), "defective": True, "defect_source": "main_model", "defect_conf": 0.81,
               "defect_count": 1, "status": "damaged", "damage_conf": 0.81}
    check = {"defect_source": "defect_model", "status": "check", "confidence": 0.5, "box": [0.25, 0.25, 0.5, 0.5]}
    ellipse = {**outline_detection(), "id": 2, "shape_type": "ellipse", "polygon": None,
               "defect_source": "defect_model", "possible_damage": True, "defect_conf": 0.5, "defect_count": 1,
               "status": "check", "damage_conf": 0.5, "linked_defects": [check]}
    unlinked = {**check, "box": [0.1, 0.1, 0.15, 0.15]}
    duplicate = {"crop": "bellpepper", "stage": "ripe", "main_conf": 0.57, "box": [0.25, 0.25, 0.74, 0.74]}
    calls = []

    def predict(_, image, mode, **options):
        calls.append((image.size, mode, options))
        return CombinedPrediction([polygon, ellipse], [duplicate], [unlinked])

    monkeypatch.setattr(combined, "predict_image", predict)
    response = post_photo(client, "detect?outline=sam&conf_main=0.7&check_conf=0.55&defect_mode=both&link_threshold=0.7&damaged_conf=0.75&strict=false")
    assert response.status_code == 200
    result = response.json()
    assert calls == [((8, 4), "sam", {
        "conf_main": 0.7, "check_conf": 0.55, "defect_mode": "both", "link_threshold": 0.7, "damaged_conf": 0.75, "strict": False,
    })]
    assert result["image"] == {"width": 8, "height": 4}
    assert result["thresholds"] == {"conf_main": 0.7, "check_conf": 0.55, "damaged_conf": 0.75}
    assert result["detections"][1]["damage_conf"] == 0.5
    assert result["sam_available"] is True and result["sam_fallbacks"] == 1
    assert result["detections"][0] == CombinedDetection.model_validate(polygon).model_dump(mode="json")
    assert result["detections"][1]["polygon"] is None and result["detections"][1]["ellipse"]["rx"] == 0.25
    assert result["detections"][1]["possible_damage"] is True
    assert result["detections"][1]["defect_source"] == "defect_model"
    assert result["detections"][1]["defective"] is False
    assert result["unlinked_defects"] == [unlinked]
    assert [row["defect_count"] for row in result["detections"]] == [1, 1]
    assert result["detections"][1]["linked_defects"] == [check]
    assert result["suppressed"] == [duplicate]
    assert result["summary"]["bellpepper"]["ready_to_harvest"] == 0
    assert result["summary"]["tomato"] == {
        "unripe": 0, "half": 0, "ripe": 2, "defective": 1, "possible_damage": 1, "ready_to_harvest": 0,
        "ready": 0, "not_ready": 0, "check": 1, "damaged": 1,
    }
    assert result["timing_ms"] >= 0


@pytest.mark.parametrize(("fmt", "mime"), [("JPEG", "image/jpeg"), ("PNG", "image/png"), ("WEBP", "image/webp")])
def test_combined_accepts_supported_images(api, monkeypatch, fmt, mime):
    client, _, _ = api
    client.app.state.combined = SimpleNamespace(sam=None, device="cpu")
    monkeypatch.setattr(combined, "predict_image", lambda *args, **kwargs: CombinedPrediction([], []))
    assert client.get("/health").json() == {"status": "ok", "device": "cpu", "models_loaded": True}
    response = client.post("/api/detect", files={"file": ("photo", image_bytes(fmt), mime)})
    assert response.status_code == 200
    assert response.json()["image"] == {"width": 8, "height": 4}


def test_combined_rejects_wrong_format_and_oversized_uploads(api):
    client, _, _ = api
    client.app.state.combined = SimpleNamespace(sam=None)
    client.app.state.settings.max_upload_mb = 20
    cases = [
        (image_bytes("GIF"), "image/gif", 415),
        (image_bytes("GIF"), "image/png", 415),
        (b"not an image", "image/png", 415),
        (b"x" * (10 * 1024 * 1024 + 1), "image/png", 413),
    ]
    for data, mime, status in cases:
        response = client.post("/api/detect", files={"file": ("photo", data, mime)})
        assert response.status_code == status
        assert "error" in response.json()


def test_combined_downscales_and_reports_unavailable_sam(api, monkeypatch):
    client, _, _ = api
    client.app.state.combined = SimpleNamespace(sam=None, device=0)
    client.app.state.settings.max_upload_mb = 10

    def predict(_, image, mode, **options):
        assert image.size == (2000, 400)
        assert mode == "sam"
        assert options == {"conf_main": 0.4, "check_conf": 0.35, "defect_mode": "main_only",
                           "link_threshold": 0.5, "damaged_conf": 0.75, "strict": True}
        return CombinedPrediction([{**outline_detection(), "shape_type": "ellipse", "polygon": None}], [])

    monkeypatch.setattr(combined, "predict_image", predict)
    assert client.get("/health").json()["device"] == "cuda:0"
    response = client.post("/api/detect?outline=sam&defect_mode=main_only", files={
        "file": ("wide.png", image_bytes(size=(2500, 500)), "image/png"),
    })
    assert response.status_code == 200
    assert response.json()["image"] == {"width": 2000, "height": 400}
    assert response.json()["sam_available"] is False and response.json()["sam_fallbacks"] == 1


def test_combined_returns_readable_cuda_oom(api, monkeypatch):
    from torch.cuda import OutOfMemoryError

    client, _, _ = api
    client.app.state.combined = SimpleNamespace(sam=None)

    def predict(*args, **kwargs):
        raise OutOfMemoryError("fixture CUDA memory exhaustion")

    monkeypatch.setattr(combined, "predict_image", predict)
    response = post_photo(client, "detect")
    assert response.status_code == 503
    assert "GPU ran out of memory" in response.json()["error"]


def test_outline_schema_rejects_missing_polygon_and_out_of_range_point():
    item = outline_detection()
    with pytest.raises(ValidationError, match="polygon is required"):
        CombinedDetection.model_validate({**item, "polygon": None})
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        CombinedDetection.model_validate({**item, "polygon": [(0, 0), (1.1, 0), (1, 1)]})


def test_analyze_uses_structured_facts(api):
    client, _, ollama = api
    response = post_photo(client, "analyze")
    assert response.status_code == 200
    result = response.json()
    assert result["overall"] == "not_ready"
    assert result["items"][0]["low_confidence"] is True
    assert result["items"][0]["ready"] is False
    assert result["items"][0]["damaged"] is False
    assert result["damaged_count"] == 0
    assert result["per_veggie"] == {"pepper": {"total": 1, "ready": 0, "not_ready": 1, "damaged": 0}}
    assert result["summary"] == "The bell pepper is still green and should wait."
    assert result["summary_source"] == "llm"
    assert result["inference_ms"] >= 0 and result["llm_ms"] >= 0
    payload, = ollama.prompts
    assert set(payload) == {"model", "prompt", "stream", "keep_alive", "options"}
    assert payload["stream"] is False
    assert payload["keep_alive"] == "30m"
    assert payload["options"] == {"temperature": 0.2, "num_predict": 120}
    assert "Bell pepper is still green." in payload["prompt"]
    assert '"not_ready": 1' in payload["prompt"]
    assert "user_filename" not in payload["prompt"]


def test_all_damaged_round_trips_through_detect_and_analyze(api):
    client, engine, ollama = api
    engine.detections[0]["class_name"] = "pepper_damaged"
    detected = post_photo(client, "live")
    assert detected.status_code == 200
    assert detected.json()["detections"][0]["state"] == "damaged"
    ollama.summary = "One bell pepper looks damaged. Set it aside."
    analyzed = post_photo(client, "analyze")
    assert analyzed.status_code == 200
    result = analyzed.json()
    assert result["overall"] == "damaged" and result["damaged_count"] == 1
    assert result["items"][0]["damaged"] is True and result["items"][0]["ready"] is False
    assert result["per_veggie"] == {"pepper": {"total": 1, "ready": 0, "not_ready": 0, "damaged": 1}}
    prompt = ollama.prompts[0]["prompt"]
    assert "Total damaged: 1" in prompt
    assert '"damaged": 1' in prompt and '"not_ready": 0' in prompt
    assert "Bell pepper looks damaged or rotten. Set it aside and do not sell it with the good ones." in prompt


def test_template_mentions_damage_before_harvest_counts(api):
    client, engine, ollama = api
    engine.detections.extend([
        {**engine.detections[0], "class_name": "tomato_damaged"},
        {**engine.detections[0], "class_name": "chili_ripe"},
    ])
    ollama.down = True
    response = post_photo(client, "analyze")
    assert response.status_code == 200
    result = response.json()
    assert result["overall"] == "mixed" and result["damaged_count"] == 1
    assert result["summary_source"] == "template"
    assert result["summary"].startswith("Tomatoes: 1 damaged.")
    assert "Chilies — 1 ready" in result["summary"]
    assert "Bell peppers — 0 ready, 1 should wait" in result["summary"]


@pytest.mark.parametrize(("data", "status"), [(b"", 400), (b"not an image", 415), (b"x" * 2048, 413)])
def test_invalid_upload(api, data, status):
    client, engine, _ = api
    response = client.post("/api/analyze", files={"file": ("photo.png", data, "image/png")})
    assert response.status_code == status
    assert set(response.json()) == {"error"}
    assert not engine.images


def test_missing_upload(api):
    client, _, _ = api
    response = client.post("/api/detect")
    assert response.status_code == 400
    assert "multipart field" in response.json()["error"]


@pytest.mark.parametrize("mode", ["offline", "empty"])
def test_ollama_failure_uses_template(api, mode):
    client, _, ollama = api
    ollama.down = mode == "offline"
    ollama.summary = "   "
    response = post_photo(client, "analyze")
    assert response.status_code == 200
    assert response.json()["summary_source"] == "template"
    assert "Bell peppers" in response.json()["summary"]


def test_no_detections_skip_ollama(api):
    client, engine, ollama = api
    engine.detections = []
    response = post_photo(client, "analyze")
    assert response.status_code == 200
    result = response.json()
    assert result["overall"] == "retake"
    assert result["items"] == [] and result["per_veggie"] == {}
    assert result["damaged_count"] == 0
    assert result["summary_source"] == "template"
    assert "No vegetable found" in result["summary"]
    assert result["llm_ms"] == 0
    assert not ollama.prompts


def test_offline_docs_and_openapi(api):
    client, _, _ = api
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "new FormData(form)" in docs.text
    assert '<script src=' not in docs.text
    assert set(client.get("/openapi.json").json()["paths"]) == {
        "/health", "/api/health", "/api/detect", "/api/live", "/api/analyze", "/api/feedback",
    }


def test_dotenv_reads_only_backend_settings(monkeypatch, tmp_path):
    env_path = tmp_path / ".env"
    env_path.write_text(
        'export MODEL_PATH="models/example.pt"\n'
        'ROBOFLOW_API_KEY=unused-fixture\n'
        'ALLOWED_ORIGINS="https://phone.test, https://laptop.test"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "ENV_PATH", env_path)
    settings_source = Settings.backend_dotenv()
    assert settings_source == {
        "model_path": "models/example.pt",
        "allowed_origins": "https://phone.test, https://laptop.test",
    }
    settings = Settings(**settings_source)
    assert settings.model_path == config.PROJECT_ROOT / "models/example.pt"
    assert settings.cors_origin_list == ["https://phone.test", "https://laptop.test"]


def test_combined_env_paths_and_cors(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ENV_PATH", tmp_path / ".env")
    monkeypatch.setenv("MAIN_MODEL", "models/main_override.pt")
    monkeypatch.setenv("DEFECT_MODEL", "models/defect_override.pt")
    settings = Settings()
    assert settings.main_model == config.PROJECT_ROOT / "models/main_override.pt"
    assert settings.defect_model == config.PROJECT_ROOT / "models/defect_override.pt"
    assert settings.cors_origin_list == ["http://localhost:5173", "http://127.0.0.1:5173"]
    monkeypatch.setenv("CORS_ORIGINS", "https://phone.test, https://laptop.test")
    assert Settings().cors_origin_list == ["https://phone.test", "https://laptop.test"]


def test_decode_rotates_phone_photo_and_downscales():
    exif = Image.Exif()
    exif[274] = 6
    with BytesIO() as buffer, Image.new("RGB", (1600, 800)) as image:
        image.save(buffer, format="JPEG", exif=exif)
        with vision.decode_image(buffer.getvalue()) as decoded:
            assert decoded.size == (640, 1280)
            assert decoded.mode == "RGB"


def test_missing_weights_error_explains_setup(tmp_path):
    settings = Settings(model_path=tmp_path / "missing.pt")
    with pytest.raises(RuntimeError, match="models/current.pt.*set_current.py"):
        vision.load_vision(settings)


@pytest.mark.parametrize("query", [
    "conf_main=.19", "conf_main=.81", "check_conf=.19", "check_conf=.81",
    "damaged_conf=.39", "damaged_conf=.96", "check_conf=.60&damaged_conf=.60",
    "check_conf=.70&damaged_conf=.60", "outline=square", "defect_mode=invalid",
])
def test_invalid_review_settings(api, query):
    assert post_photo(api[0], "detect?" + query).status_code == 400


def test_feedback_and_export(api, tmp_path, monkeypatch):
    from backend.app.routers import feedback
    from scripts.export_feedback import export

    client = api[0]
    monkeypatch.setattr(feedback, "FEEDBACK_ROOT", tmp_path / "feedback")
    client.app.state.combined = SimpleNamespace(sam=None)
    monkeypatch.setattr(combined, "predict_image", lambda *a, **kw: CombinedPrediction([outline_detection()], []))
    detection = post_photo(client, "detect").json()
    data = {"fruit_id": "1", "correction": "half", "detections": json.dumps(detection)}
    def send(content, mime):
        return client.post("/api/feedback", data=data, files={"file": ("upload", content, mime)})
    image = image_bytes("JPEG")
    response = send(image, "image/jpeg")
    assert response.status_code == 201
    entry, = (tmp_path / "feedback").glob("*/*")
    assert entry.name == response.json()["id"] and len(entry.parent.name) == 8
    assert (entry / "image.jpg").read_bytes() == image
    assert json.loads((entry / "detections.json").read_text()) == detection
    assert json.loads((entry / "correction.json").read_text()) == {"fruit_id": 1, "correction": "half"}
    export(tmp_path / "feedback", tmp_path / "draft")
    label, = (tmp_path / "draft/stage/labels/train").glob("*.txt")
    assert label.read_text().split() == ["1", "0.500000", "0.500000", "0.500000", "0.500000"]
    data["fruit_id"] = "2"
    assert send(image, "image/jpeg").status_code == 400
    data["fruit_id"] = "1"
    assert send(b"not a photo", "image/png").status_code == 415
    assert send(image_bytes(), "text/plain").status_code == 415
    client.app.state.settings.max_upload_mb = 20
    assert send(b"x" * (10 * 1024 * 1024 + 1), "image/png").status_code == 413
    assert len(list((tmp_path / "feedback").glob("*/*"))) == 1
