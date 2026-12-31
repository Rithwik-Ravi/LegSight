import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from legged_perception.core.classes import COLORS, ID, NAMES
from legged_perception.core.inference import engine_payload, letterbox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import label_tools  # noqa: E402
import taxonomy  # noqa: E402


def run(*args, ok=True):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


def test_colors_are_unique():
    assert len(set(COLORS)) == len(NAMES)


def test_letterbox_box_matches_content():
    img = np.full((480, 848, 3), 200, np.uint8)
    x, (t, l, h, w) = letterbox(img, (384, 640))
    assert x.shape == (1, 3, 384, 640) and w == 640
    assert np.allclose(x[0, :, t:t + h, l:l + w], 200 / 255, atol=1e-3)
    assert np.allclose(x[0, :, :t], 114 / 255)


def test_engine_header_is_removed():
    meta = json.dumps({"names": {0: "a"}}).encode()
    assert engine_payload(len(meta).to_bytes(4, "little", signed=True) + meta + b"ENGINE") == b"ENGINE"
    assert engine_payload(b"ptrt raw engine bytes") == b"ptrt raw engine bytes"


def test_cvat_round_trip_and_split_by_session(tmp_path):
    rng = np.random.default_rng(0)
    truth = {}
    for s in ("a", "b", "c"):
        (tmp_path / "img" / s).mkdir(parents=True)
        items = []
        for i in range(2):
            ids = rng.integers(0, 12, (20, 30)).astype(np.uint8)
            truth[f"{s}_{i}"] = ids
            items.append((f"{s}_{i}", ids))
            cv2.imwrite(str(tmp_path / "img" / s / f"{s}_{i}.jpg"), np.zeros((20, 30, 3), np.uint8))
        label_tools.write_cvat(tmp_path / "lab" / s, items)
    args = ["training/label_tools.py", "build", "--images", tmp_path / "img", "--labels", tmp_path / "lab", "--out", tmp_path / "ds"]
    run(*args, "--val", "b", "--test", "c")
    for split, s in (("train", "a"), ("val", "b"), ("test", "c")):
        files = sorted((tmp_path / "ds/masks" / split).glob("*.png"))
        assert [f.stem for f in files] == [f"{s}_0", f"{s}_1"]
        for f in files:
            assert (cv2.imread(str(f), -1) == truth[f.stem]).all()
    run(*args, "--val", "b", "--test", "b", ok=False)
    run(*args, "--val", "nope", ok=False)


def test_goose_converter(tmp_path):
    names = [n for g in taxonomy.GOOSE.values() for n in g.split("|")] + taxonomy.GOOSE_IGNORE.split("|") + ["fence"]
    (tmp_path / "m.csv").write_text("class_name,label_key,has_instance,hex\n" + "".join(f"{n},{i},0,#000000\n" for i, n in enumerate(names)))
    img, lab = tmp_path / "g/images/train/scene", tmp_path / "g/labels/train/scene"
    img.mkdir(parents=True), lab.mkdir(parents=True)
    ids = np.array([[names.index("cobble"), names.index("rider"), names.index("fence"), names.index("ego_vehicle")]], np.uint8)
    cv2.imwrite(str(lab / "s__0001_12_labelids.png"), ids)
    cv2.imwrite(str(img / "s__0001_12_windshield_vis.png"), np.zeros((1, 4, 3), np.uint8))
    out = run("scripts/convert_goose.py", "--root", tmp_path / "g", "--csv", tmp_path / "m.csv", "--out", tmp_path / "o")
    assert "converted 1, skipped 0" in out and "fence" in out
    got = cv2.imread(str(next((tmp_path / "o/masks/train").glob("*.png"))), -1)
    assert list(got[0]) == [ID["hard_ground"], ID["person"], ID["obstacle"], 255]


def test_baseline_model_runs():
    pytest.importorskip("onnxruntime")
    path = ROOT / "models/baseline_ade.onnx"
    if not path.exists():
        pytest.skip("baseline model not exported")
    from legged_perception.core.inference import SegModel
    m = SegModel(path)(np.zeros((480, 848, 3), np.uint8))
    assert m.dtype == np.uint8 and m.max() < 12
