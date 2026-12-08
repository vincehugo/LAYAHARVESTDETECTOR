import hashlib
from io import BytesIO

import pytest
import yaml

from ml.scripts import build_merged_dataset as builder


def example(raw, dataset, split, image, content, annotations):
    folder = raw / dataset
    labels = folder / split / "labels"
    images = folder / split / "images"
    labels.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)
    (folder / "data.yaml").write_text("names: [green, rot, review]\n", encoding="utf-8")
    (images / image).write_bytes(content)
    (labels / image.replace(".jpg", ".txt")).write_text(annotations, encoding="utf-8")


def test_dry_run_and_build_split_dedupe_route_and_remap(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    box = "0.5 0.5 0.2 0.2"
    for i in range(10):
        split = "train" if i < 5 else "test"
        example(raw, "main", split, f"fruit{i}.jpg", f"fruit {i}".encode(), f"0 {box}\n2 {box}\n")
    example(raw, "main", "valid", "duplicate.jpg", b"fruit 0", f"0 {box}\n")
    example(raw, "main", "valid", "bad.jpg", b"bad", "0 0.9 0.5 0.4 0.1\n0 0.5 0.5 0 0.2\nbad\n")
    example(raw, "defects", "test", "rot.jpg", b"rot", f"1 {box}\n")
    example(raw, "disabled", "train", "fruit.jpg", b"disabled", f"0 {box}\n")
    (raw / "_report.md").write_text("## disabled\n\n- Status: Disabled\n", encoding="utf-8")
    config = tmp_path / "class_map.yaml"
    config.write_text(yaml.safe_dump({
        "main": {"map": {"green": "bellpepper_unripe", "review": "TODO"}},
        "defects": {"defect_only": True, "map": {"rot": "bellpepper_defect"}},
        "disabled": {"map": {"green": "bellpepper_unripe"}},
    }), encoding="utf-8")
    monkeypatch.setattr(builder, "DATA", tmp_path)
    monkeypatch.setattr(builder, "RAW", raw)
    monkeypatch.setattr(builder, "CLASS_MAP", config)

    builder.main(["--dry-run"])
    report = capsys.readouterr().out
    assert not (tmp_path / "merged").exists() and not (tmp_path / "merged_defect").exists()
    assert "| bellpepper_unripe | 8 | 1 | 1 |" in report
    assert "| defect | 1 | 0 | 0 |" in report
    assert "Mapped classes omitted from the main dataset (zero final boxes): bellpepper_defect." in report
    assert "merged/bellpepper_unripe: valid 1, test 1 (fewer than 100 boxes)." in report
    assert "1 empty, 1 MD5 duplicates" in report
    assert "2 invalid box" in report and "1 malformed" in report
    assert "disabled: Disabled in _report.md" in report

    old = tmp_path / "merged"
    old.mkdir()
    (old / "old.txt").touch()
    defect_dir = tmp_path / "merged_defect"
    defect_dir.mkdir()
    (defect_dir / "old.txt").touch()
    validate = builder.validate_dataset

    def check_backups_before_validation(folder):
        for name in ("merged", "merged_defect"):
            backup, = tmp_path.glob(f"{name}.old-*")
            assert (backup / "old.txt").is_file()
        return validate(folder)

    monkeypatch.setattr(builder, "validate_dataset", check_backups_before_validation)
    builder.main([])
    assert (old / "_merge_report.md").read_text(encoding="utf-8") == report
    assert not (old / "old.txt").exists()
    assert not list(tmp_path.glob("merged*.old-*"))
    assert not list(tmp_path.glob(".build-*"))
    for folder, names in ((old, ["bellpepper_unripe"]), (defect_dir, ["defect"])):
        data = yaml.safe_load((folder / "data.yaml").read_text())
        assert data["names"] == names
        assert "path" not in data
        assert {split: data[split] for split in builder.SPLIT_PATHS} == builder.SPLIT_PATHS
    assert (defect_dir / "train/labels/defects_rot.txt").read_text() == f"0 {box}\n"
    files = list(old.glob("*/images/*.jpg"))
    assert len({file.name.casefold() for file in files}) == 10
    assert len({hashlib.md5(file.read_bytes(), usedforsecurity=False).digest() for file in files}) == 10
    assert all(file.name.startswith("main_") for file in files)
    assert all(label.read_text() == f"0 {box}\n" for label in old.glob("*/labels/*.txt"))


def test_cap_discards_whole_images_and_keeps_only_one_exact_copy(tmp_path):
    box = "0.5 0.5 0.2 0.2"
    for i in range(5):
        example(tmp_path, "dense", "train", f"{i}.jpg", str(i).encode(), f"0 {box}\n1 {box}\n")
    example(tmp_path, "empty", "test", "copy.jpg", b"0", f"2 {box}\n")
    example(tmp_path, "defect", "train", "copy.jpg", b"1", f"1 {box}\n")
    example(tmp_path, "defect", "train", "unique.jpg", b"unique", f"1 {box}\n")
    config = {
        "empty": {"map": {}},
        "dense": {"map": {"green": "tomato_unripe", "rot": "tomato_defect"}},
        "defect": {"defect_only": True, "map": {"rot": "defect"}},
    }
    sources, _ = builder.collect(tmp_path, config, keep_empty=True)
    builder.deduplicate(sources)
    for source in sources:
        builder.cap_source(source, 2)
    builder.split_groups(sources)
    empty, dense, defect = sources
    assert empty.info["duplicates"] == defect.info["duplicates"] == 1
    assert defect.info["cross-source duplicates"] == 1
    assert defect.images[0].labels == [(0, tuple(box.split()))]
    assert dense.info["cap"] == 3
    assert [label[0] for images in dense.splits.values() for image in images for label in image.labels] == [0, 3, 0, 3]


def test_converts_valid_polygons_and_skips_invalid_ones(tmp_path):
    example(tmp_path, "seg", "train", "fruit.jpg", b"fruit", "\n".join([
        "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75",
        "0 -0.1 0.25 0.75 0.25 0.75 0.75",
        "0 0.25 0.25 0.25 0.5 0.25 0.75",
        "0 0.25 0.25 0.75 0.25 0.75",
    ]))
    source = builder.collect_source(tmp_path / "seg", {"map": {"green": "bellpepper_unripe"}}, False)
    assert source.images[0].labels == [(8, ("0.5", "0.5", "0.5", "0.5"))]
    assert source.info["converted polygons"] == 1
    assert source.discarded_labels == {"invalid box": 2, "malformed": 1}


def test_groups_never_cross_output_splits_even_across_sources(tmp_path):
    box = "0.5 0.5 0.2 0.2"
    for source in ("first", "second"):
        for group in range(10):
            for augmented in ("train", "test"):
                suffix = f"{source}-{augmented}"
                example(tmp_path, source, augmented, f"fruit{group}_jpg.rf.{suffix}.jpg",
                        f"{group}-{suffix}".encode(), f"0 {box}\n")
    config = {source: {"map": {"green": "tomato_unripe"}} for source in ("first", "second")}
    sources, _ = builder.collect(tmp_path, config, keep_empty=False)
    builder.deduplicate(sources)
    for source in sources:
        builder.cap_source(source, 3000)
    builder.split_groups(sources)
    assigned = {}
    for source in sources:
        assert [len(images) for images in source.splits.values()] == [16, 2, 2]
        assert source.info["groups"] == 10 and source.info["largest group"] == 2
        for split, images in source.splits.items():
            for image in images:
                key = builder.group_key(image.source)
                assert assigned.setdefault(key, split) == split


def test_preview_reads_source_class_without_a_confirmed_mapping(tmp_path, monkeypatch):
    image_module = pytest.importorskip("PIL.Image")
    jpeg = BytesIO()
    image_module.new("RGB", (40, 30), "green").save(jpeg, "JPEG")
    raw = tmp_path / "raw"
    example(raw, "peppers", "test", "fruit.jpg", jpeg.getvalue(), "2 0.5 0.5 0.5 0.5\n")
    monkeypatch.setattr(builder, "RAW", raw)
    monkeypatch.setattr(builder, "DATA", tmp_path)
    config = {"map": {}, "map_extra": {"review": "TODO"}}
    source = builder.collect_source(raw / "peppers", config, False)
    assert not source.images and source.discarded_labels["TODO"] == 1
    builder.main(["--preview", "peppers:review"])
    with image_module.open(tmp_path / "preview" / "peppers__review.jpg") as sheet:
        assert sheet.size == (1280, 960)


def test_move_retries_permission_errors_then_renames(tmp_path, monkeypatch):
    src = tmp_path / "source"
    dst = tmp_path / "destination"
    src.mkdir()
    real_replace = builder.os.replace
    pauses = []
    attempts = []

    def replace(source, target):
        attempts.append((source, target))
        if len(attempts) <= 2:
            raise PermissionError("Windows sharing violation")
        real_replace(source, target)

    monkeypatch.setattr(builder.os, "replace", replace)
    monkeypatch.setattr(builder.time, "sleep", pauses.append)
    builder.move_dir(src, dst)
    assert attempts == [(src, dst)] * 3
    assert pauses == [0.5, 1]
    assert dst.is_dir() and not src.exists()


def test_move_copies_when_retries_are_exhausted(tmp_path, monkeypatch, capsys):
    src = tmp_path / "source"
    dst = tmp_path / "destination"
    src.mkdir()
    (src / "image.txt").write_text("image", encoding="utf-8")
    pauses = []

    def locked(*_):
        error = OSError("Sharing violation")
        error.winerror = 32
        raise error

    monkeypatch.setattr(builder.os, "replace", locked)
    monkeypatch.setattr(builder.time, "sleep", pauses.append)
    builder.move_dir(src, dst)
    assert pauses == [0.5, 1, 2, 4, 5, 5, 5, 5]
    assert (dst / "image.txt").read_text() == "image"
    assert not src.exists()
    assert "Rename retries exhausted; copying" in capsys.readouterr().out


def test_second_publish_failure_restores_old_outputs_and_keeps_build(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    example(raw, "main", "train", "fruit.jpg", b"fruit", "0 0.5 0.5 0.25 0.25\n")
    source = builder.collect_source(raw / "main", {"map": {"green": "tomato_unripe"}}, False)
    builder.split_groups([source])
    for name in ("merged", "merged_defect"):
        existing = tmp_path / name
        existing.mkdir()
        (existing / "previous.txt").write_text(name, encoding="utf-8")
    move_dir = builder.move_dir

    def fail_second_move(src, dst):
        if src.parent.name.startswith(".build-") and src.name == dst.name == "merged_defect":
            dst.mkdir()
            (dst / "incomplete.txt").touch()
            raise RuntimeError("simulated copy failure")
        move_dir(src, dst)

    monkeypatch.setattr(builder, "move_dir", fail_second_move)
    with pytest.raises(RuntimeError, match="simulated copy failure"):
        builder.publish(tmp_path, [source], builder.output_classes([source]), "test report")
    for name in ("merged", "merged_defect"):
        assert (tmp_path / name / "previous.txt").read_text() == name
    stage, = tmp_path.glob(".build-*")
    assert (stage / "merged" / "_merge_report.md").is_file()
    assert (stage / "merged_defect" / "data.yaml").is_file()
    assert (stage / "unpublished-merged_defect" / "incomplete.txt").is_file()
    assert str(stage) in capsys.readouterr().out


def test_validation_rewrites_absolute_paths_and_rejects_missing_label(tmp_path, capsys):
    source = builder.Source("sample", "merged")
    source.splits = {split: [] for split in builder.SPLITS}
    folder = tmp_path / "merged"
    builder.stage_dataset(folder, folder, [source], {0: "tomato_unripe"})
    config = folder / "data.yaml"
    config.write_text(yaml.safe_dump({
        **{split: str(folder / rel) for split, rel in builder.SPLIT_PATHS.items()},
        "val": r"C:\old\merged\valid\images",
        "path": str(folder),
        "names": ["tomato_unripe"],
    }), encoding="utf-8")
    counts, _ = builder.validate_dataset(folder)
    assert counts == {"train": 0, "val": 0, "test": 0}
    assert yaml.safe_load(config.read_text()) == {**builder.SPLIT_PATHS, "names": ["tomato_unripe"]}
    assert "Fixed" in capsys.readouterr().out
    (folder / "train" / "images" / "unpaired.jpg").touch()
    with pytest.raises(ValueError, match="Missing label for"):
        builder.validate_dataset(folder)


def test_temp_cleanup_is_explicit_and_keeps_outputs(tmp_path, capsys):
    previous, stage, merged = (tmp_path / name for name in (".b-abcd", ".build-old", "merged"))
    for folder in (previous, stage, merged):
        folder.mkdir()
    builder.clean_stale_builds(tmp_path, clean=False)
    assert previous.exists() and stage.exists() and merged.exists()
    assert "Use --clean-temp" in capsys.readouterr().out
    builder.clean_stale_builds(tmp_path, clean=True)
    assert not previous.exists() and not stage.exists() and merged.exists()
