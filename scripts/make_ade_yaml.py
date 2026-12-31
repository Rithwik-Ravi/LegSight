"""Write data/legged12_ade.yaml for an extracted ADEChallengeData2016 folder."""
import argparse
import sys
from pathlib import Path

import ultralytics
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from taxonomy import NAMES, ade_lut  # noqa: E402

a = argparse.ArgumentParser()
a.add_argument("--root", default="data/ADEChallengeData2016")
a.add_argument("--out", default="data/legged12_ade.yaml")
a = a.parse_args()
ade = yaml.safe_load((Path(ultralytics.__file__).parent / "cfg/datasets/ade20k.yaml").read_text())
mapping = {0: "ignore_label", **{i + 1: c for i, c in enumerate(ade_lut(ade["names"]))}}  # raw masks start at 1
Path(a.out).write_text(yaml.safe_dump({
    "path": str(Path(a.root).resolve()), "train": "images/training", "val": "images/validation",
    "masks_dir": "annotations", "names": dict(enumerate(NAMES)), "label_mapping": mapping}, sort_keys=False))
print("wrote", a.out)
