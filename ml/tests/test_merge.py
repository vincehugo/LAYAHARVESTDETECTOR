from argparse import Namespace
from pathlib import Path
import random
import sys

from PIL import Image
import pytest
import yaml

from ml.scripts import contact_sheet, merge


def dataset(root, ds, names, examples):
    folder = root / ds
    folder.mkdir()
    (folder / "data.yaml").write_text(yaml.safe_dump({"names": names}))
    for split, filename, seed, ids in examples:
        images, labels = (folder / split / kind for kind in ("images", "labels"))
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        Image.frombytes("L", (16, 16), random.Random(seed).randbytes(256)).save(images / (filename+".png"))
        (labels / (filename+".txt")).write_text("".join(f"{i} 0.5 0.5 0.2 0.3\n" for i in ids))


def test_normalize_and_group():
    assert merge.normalize(" Green---BELL__ Pepper ") == "green_bell_pepper"
    assert merge.group_id(Path("crop.7_jpg.rf.123.jpg")) == "crop.7_jpg"
    assert merge.group_id(Path("scan.jpg")) == "scan"


def test_boxes():
    assert merge.to_box([-1, 0, 2, 0, .5, 1]) == (.5, .5, 1, 1)
    assert merge.to_box([0, 0, .2, .4]) == pytest.approx((.05, .1, .1, .2))
    assert merge.to_box([.4, .7, .001, .1]) is None


def test_reject_drop_unknown_and_duplicate(tmp_path):
    labels = ["Green", "Stem", "Generic", "Bruised"]
    rules = {"map": {" Green ": "Pepper-Unripe"}, "drop": ["stem"], "reject": ["generic"], "auto_damaged": "pepper"}
    names = {4: "pepper_unripe", 8: "pepper_damaged"}
    dataset(tmp_path, "a", labels, [
        ("train", "crop.rf.a", 1, [0, 1, 3]), ("valid", "crop.rf.b", 2, [0]),
        ("train", "reject", 3, [0, 2]), ("test", "copy", 1, [0]), ("test", "stem", 4, [1]),
    ])
    dataset(tmp_path, "b", labels+["unknown"], [("train", "unsafe", 5, [0])])
    groups, statuses, stats, _ = merge.collect(tmp_path, {"a": rules, "b": rules}, names)
    assert list(groups) == ["crop"]
    assert groups["crop"].split == "train"
    assert groups["crop"].counts == {4: 2, 8: 1}
    assert "unmapped classes ['unknown']" in statuses["b"]
    assert stats["a"]["reject"] == stats["a"]["empty"] == stats["a"]["duplicates"] == 1
    assert stats["a"]["regrouped"] == 1


def test_balance_moves_whole_groups_and_preserves_floor(tmp_path):
    names = {0: "tomato_ripe"}
    dataset(tmp_path, "a", ["red"], [
        ("train", f"plant{i}.rf.{j}", 10*i+j, [0]) for i in range(10) for j in range(2)
    ])
    groups, _, _, _ = merge.collect(tmp_path, {"a": {"map": {"red": "tomato_ripe"}}}, names)
    args = Namespace(min_eval=4, cap=50, target_min=25, max_repeat=2, seed=42)
    counts, moves, _ = merge.balance(groups, names, args, [])
    assert moves and [counts[s][0] for s in merge.SPLITS] == [24, 4, 4]
    assert all(g.repeats == 1 for g in groups.values() if g.split != "train")
    dest = tmp_path / "merged"
    merge.publish(dest, groups, names, "fixture")
    splits = [{merge.group_id(p) for p in (dest/s/"images").iterdir()} for s in merge.SPLITS]
    assert not (splits[0] & splits[1] or splits[1] & splits[2] or splits[0] & splits[2])


def test_cap_and_mixed_group_repeat_limit():
    names = {0: "tomato_ripe", 1: "tomato_damaged"}
    groups = {str(i): merge.Group("train", counts=merge.Counter({0: 1})) for i in range(8)}
    groups["mixed"] = merge.Group("train", counts=merge.Counter({0: 1, 1: 1}))
    args = Namespace(min_eval=0, cap=5, target_min=4, max_repeat=4, seed=42)
    counts, _, capped = merge.balance(groups, names, args, [])
    assert capped == 4
    assert counts["train"] == {0: 5, 1: 1}
    assert groups["mixed"].repeats == 1


def test_undeclared_label_id_quarantines_entire_source(tmp_path):
    names = {0: "tomato_ripe"}
    rules = {"map": {"red": "tomato_ripe"}, "reject": ["generic"]}
    dataset(tmp_path, "bad", ["red", "generic"], [
        ("train", "first", 1, [0]), ("test", "broken", 2, [1, 9]),
    ])
    dataset(tmp_path, "good", ["red", "generic"], [("valid", "good", 1, [0])])
    groups, status, _, _ = merge.collect(tmp_path, {"bad": rules, "good": rules}, names)
    assert "undeclared ID 9" in status["bad"]
    assert list(groups) == ["good"]


def test_dry_run_preserves_existing_output(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    dataset(raw, "a", ["red"], [("train", "fruit", 7, [0])])
    config = tmp_path / "configs"
    config.mkdir()
    (config / "classes.yaml").write_text("names: {0: tomato_ripe}")
    (config / "class_map_v2.yaml").write_text("a: {map: {red: tomato_ripe}}")
    out = tmp_path / "current"
    out.mkdir()
    (out / "existing.txt").write_text("keep")
    monkeypatch.setattr(merge, "RAW", raw)
    monkeypatch.setattr(merge, "CONFIG", config)
    monkeypatch.setattr(merge, "OUT", out)
    monkeypatch.setattr(sys, "argv", ["merge.py", "--dry-run"])
    merge.main()
    assert (out / "existing.txt").read_text() == "keep"
    assert len(list(out.iterdir())) == 1
    assert "Empty split: test" in capsys.readouterr().out


def test_exact_dhash_dedupes_across_datasets_in_split_order(tmp_path):
    names = {0: "tomato_ripe"}
    rules = {"map": {"red": "tomato_ripe"}}
    dataset(tmp_path, "eval", ["red"], [("test", "copy", 1, [0])])
    dataset(tmp_path, "training", ["red"], [("train", "fruit", 1, [0])])
    groups, _, stats, _ = merge.collect(tmp_path, {"eval": rules, "training": rules}, names)
    assert list(groups) == ["fruit"]
    assert stats["eval"]["duplicates"] == 1


def test_contact_sheet_reads_custom_yolo_split(tmp_path, monkeypatch):
    dataset(tmp_path, "raw", ["Red Bell Pepper"], [("validation", "fruit", 1, [0])])
    folder = tmp_path / "raw"
    (folder / "valid.txt").write_text("./validation/images/fruit.png\n")
    (folder / "data.yaml").write_text("val: valid.txt\nnames: [Red Bell Pepper]\n")
    out = tmp_path / "preview.jpg"
    monkeypatch.setattr(sys, "argv", ["contact_sheet.py", str(folder), "--split", "valid",
                                      "--class", "red_bell_pepper", "--out", str(out)])
    contact_sheet.main()
    with Image.open(out) as sheet:
        assert sheet.size == (1280, 320)
