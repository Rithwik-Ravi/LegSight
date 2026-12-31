# Models
Each model is two files: `name.onnx` and `name.json` (input size and class table). Keep them together.
`deploy/build_engine.sh` adds `name.engine`, which only works on the Jetson and JetPack version that built it.

**baseline_ade** is Ultralytics' `yolo26n-sem-ade20k.pt` exported at 384x640 without retraining. Its 150 ADE20K classes are
merged into our 12 by the table in the `.json`. Weights: AGPL-3.0, (c) Ultralytics. They were trained on ADE20K, whose
images are for non-commercial research and education. It has no `floor_hazard` class.
