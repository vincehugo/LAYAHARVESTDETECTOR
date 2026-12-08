from io import BytesIO
from types import SimpleNamespace
import zipfile

import pytest
import requests

from ml.scripts import download_datasets as downloader


class Response:
    def __init__(self, status=200, payload=None, content=b""):
        self.status_code = status
        self.payload = payload
        self.content = content

    def json(self):
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_content(self, size):
        yield self.content


class Session:
    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.routes[url]


def options(**overrides):
    return SimpleNamespace(**({"force": False, "resplit": False, "dry_run": False} | overrides))


def test_key_uses_environment_then_dotenv(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "PROJECT_ROOT", tmp_path)
    (tmp_path / ".env").write_text("ROBOFLOW_API_KEY=file-key\n", encoding="utf-8")
    monkeypatch.setenv("ROBOFLOW_API_KEY", "environment-key")
    assert downloader.read_api_key() == "environment-key"
    monkeypatch.delenv("ROBOFLOW_API_KEY")
    assert downloader.read_api_key() == "file-key"


def test_discovery_uses_list_and_honors_pin():
    url = f"{downloader.API_URL}/space/pepper"
    session = Session({url: Response(payload={"versions": [{"id": "space/pepper/9"}, {"id": "space/pepper/2"}]})})
    assert downloader.discover_versions(session, downloader.Dataset("space", "pepper"), "private") == [9, 2]
    assert downloader.discover_versions(session, downloader.Dataset("space", "pepper", version=2), "private") == [2]
    with pytest.raises(downloader.UnusableProject, match="Configured v1.*HTTP 200"):
        downloader.discover_versions(session, downloader.Dataset("space", "pepper", version=1), "private")
    assert all(url == requested and options["allow_redirects"] is False for requested, options in session.calls)


def test_dry_run_only_looks_up_enabled_missing_datasets(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(downloader, "RAW_DIR", tmp_path)
    monkeypatch.setattr(downloader, "read_api_key", lambda: "private")
    datasets = [downloader.Dataset("space", name) for name in ("present", "missing", "candidate")]
    datasets.append(downloader.Dataset("space", "fork", enabled=False, reason="Awaiting fork."))
    monkeypatch.setattr(downloader, "load_datasets", lambda: datasets)
    (tmp_path / "space__present").mkdir()
    report = tmp_path / "_report.md"
    report.write_text("existing report")
    routes = {
        f"{downloader.API_URL}/space/missing": Response(payload={"project": {"versions": 10}, "versions": []}),
        f"{downloader.API_URL}/space/candidate": Response(payload={"versions": [4]}),
    }
    session = Session(routes)
    monkeypatch.setattr(downloader.requests, "Session", lambda: session)
    assert downloader.main(["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "HTTP 200" in output and downloader.FORK_HINT in output
    assert "1 skipped, 1 unusable, 1 disabled, 0 failed, 1 would download" in output
    assert report.read_text() == "existing report"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["_report.md", "space__present"]
    assert [url for url, _ in session.calls] == list(routes)


def test_network_error_never_echoes_the_exception_or_key(monkeypatch):
    key = "test/private+key"

    def get(*args, **kwargs):
        raise requests.ConnectionError(f"https://api.roboflow.com/?api_key={key}")

    with pytest.raises(downloader.ApiError, match="No HTTP status") as error:
        downloader.discover_versions(SimpleNamespace(get=get), downloader.Dataset("space", "pepper"), key)
    assert key not in str(error.value)
    assert error.value.__suppress_context__


def test_manually_provided_dataset_stays_local_even_with_force(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "RAW_DIR", tmp_path)
    dataset = downloader.Dataset("space", "fork-with-slug", folder="local__fork", manually_provided=True)
    session = Session({})
    flags = options(force=True, resplit=True)
    assert downloader.process_dataset(session, dataset, flags, "private").status == "Unusable"

    folder = tmp_path / dataset.local_name
    (folder / "valid/images").mkdir(parents=True)
    (folder / "valid/labels").mkdir()
    (folder / "valid/images/fruit.jpg").write_bytes(b"fruit")
    (folder / "valid/labels/fruit.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (folder / "data.yaml").write_text("names: [rot]\n", encoding="utf-8")
    result = downloader.process_dataset(session, dataset, flags, "private")

    assert (result.status, result.why) == ("Skipped", "Manually provided export.")
    assert "| rot | 0 | 1 | 0 |" in result.details
    assert (folder / "valid/images/fruit.jpg").is_file()
    assert not session.calls


def test_download_tries_older_export_and_backs_up_polygon(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "RAW_DIR", tmp_path)
    dataset = downloader.Dataset("space", "pepper", task="segmentation")
    base = f"{downloader.API_URL}/{dataset.slug}"
    link = "https://example.test/fixture.zip?signature=private"
    archive = BytesIO()
    polygon = b"0 0 0 1 0 1 1 0 1\n0 0.5 0.5 0.3 0.3\n"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("data.yaml", "names: [damage]\n")
        bundle.writestr("train/images/image.jpg", b"fixture")
        bundle.writestr("train/labels/image.txt", polygon)
    session = Session({
        base: Response(payload={"versions": [9, 8]}),
        f"{base}/9/yolov8": Response(404),
        f"{base}/8/yolov8": Response(payload={"export": {"link": link}}),
        link: Response(content=archive.getvalue()),
    })
    result = downloader.process_dataset(session, dataset, options(), "private")
    folder = tmp_path / dataset.local_name
    assert (result.status, result.why) == ("Downloaded", "v8")
    assert (folder / "labels_polygon_backup/train/labels/image.txt").read_bytes() == polygon
    assert (folder / "train/labels/image.txt").read_text() == "0 0.5 0.5 1 1\n0 0.5 0.5 0.3 0.3\n"
    assert "| damage | 2 | 0 | 0 |" in result.details
    session.calls.clear()
    assert downloader.process_dataset(session, dataset, options(), "private").status == "Skipped"
    assert not session.calls


@pytest.mark.parametrize("name", ["../outside.txt", "train/../../outside.txt", "C:/outside.txt", r"train\..\outside.txt"])
def test_archive_refuses_unsafe_paths(tmp_path, name):
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(name, "unsafe")
    with pytest.raises(ValueError, match="unsafe path"):
        downloader.extract_archive(archive, tmp_path / "extracted")
    assert not (tmp_path / "extracted").exists()


def test_existing_resplit_requires_force_keeps_pairs_and_is_repeatable(tmp_path, monkeypatch):
    monkeypatch.setattr(downloader, "RAW_DIR", tmp_path)
    dataset = downloader.Dataset("space", "pepper")
    destination = tmp_path / dataset.local_name
    labels = write_skewed_export(destination)
    session = Session({})
    result = downloader.process_dataset(session, dataset, options(resplit=True), "private")
    assert result.status == "Skipped" and "--force" in result.why
    assert downloader.split_counts(downloader.images_by_split(destination)) == {"train": 1, "valid": 5, "test": 4}
    assert downloader.process_dataset(session, dataset, options(resplit=True, force=True, dry_run=True), "private").status == "Would resplit"
    result = downloader.process_dataset(session, dataset, options(resplit=True, force=True), "private")
    assert result.status == "Resplit"
    after = downloader.images_by_split(destination)
    assert downloader.split_counts(after) == {"train": 8, "valid": 1, "test": 1}
    for split, directory in downloader.split_dirs(destination).items():
        for image in after[split]:
            key = image.read_text()
            assert downloader.label_for(image, directory).read_text() == labels[key]
    assert downloader.process_dataset(session, dataset, options(resplit=True, force=True), "private").status == "Skipped"
    assert not session.calls


def write_skewed_export(folder):
    folder.mkdir()
    (folder / "data.yaml").write_text("names: [damage]\n", encoding="utf-8")
    labels = {}
    for split, size in zip(downloader.SPLITS, (1, 5, 4)):
        directory = folder / split
        (directory / "images").mkdir(parents=True)
        (directory / "labels").mkdir()
        for number in range(size):
            image = f"{split}-{number}"
            annotation = f"0 0.{len(labels) + 1} 0.5 0.2 0.2\n"
            (directory / "images" / f"image{number}.jpg").write_text(image)
            (directory / "labels" / f"image{number}.txt").write_text(annotation)
            labels[image] = annotation
    return labels
