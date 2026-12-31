# Training your own model
Train on a PC with an NVIDIA GPU or in Google Colab, never on the Jetson.

## Step 1: public data
**Colab:** [open the notebook](https://colab.research.google.com/github/Rithwik-Ravi/LegSight/blob/main/training/train_colab.ipynb), choose a GPU runtime, and run the cells.

**PC:**
```bash
pip install -r requirements-train.txt
scripts/download_data.sh ade                 # about 1 GB, asks first
python scripts/make_ade_yaml.py
python training/train.py --data data/legged12_ade.yaml --epochs 1 --fraction 0.01   # quick check
python training/train.py --data data/legged12_ade.yaml
```

## Step 2: outdoor data (skip for indoor robots)
```bash
scripts/download_data.sh goose               # about 16.4 GB, asks first
python scripts/convert_goose.py --root data/gooseEx_2d_train --csv PATH/goose_label_mapping.csv
python scripts/convert_goose.py --root data/gooseEx_2d_val   --csv PATH/goose_label_mapping.csv
python training/train.py --data data/goose12/goose12.yaml --model runs/legged12/weights/best.pt --name goose --lr 0.0003
```
If the CSV is not in either archive, take it from the dataset's test archive. The converter has only been tested on a
small imitation of the dataset, so check a few masks by eye.

## Step 3: your own robot (this matters most)
Public photos are taken at human eye height. Your robot sees the world from 20-30 cm, tilted and blurry.

1. Record several sessions in different rooms and light: `scripts/record.sh hexapod_kitchen_day`
2. Extract images: `python training/extract_frames.py --bags recordings/*`
3. Make rough labels: `python training/label_tools.py prelabel --images data/robot_raw`
4. Correct them in [CVAT](https://www.cvat.ai/). Paint cables, toys and small clutter as `floor_hazard`.
5. Build the dataset. Whole sessions go to train, val or test, so the score is honest:
   `python training/label_tools.py build --images data/robot_raw --labels data/corrected --val SESSION_A --test SESSION_B`
6. Fine-tune: `python training/train.py --data data/robot12/robot12.yaml --model runs/legged12/weights/best.pt --epochs 60 --lr 0.0003 --name robot`

Aim for about 500 corrected images from at least 6 sessions.

## Step 4: compare, then deploy
```bash
python deploy/export_onnx.py --weights runs/robot/weights/best.pt --out models/robot.onnx
for m in baseline_ade robot; do
  python training/evaluate.py --model models/$m.onnx --images data/robot12/images/test --masks data/robot12/masks/test --out docs/results/$m
done
```
If it beats the baseline, copy `robot.onnx` **and** `robot.json` to the Jetson and run `deploy/build_engine.sh models/robot.onnx`.
