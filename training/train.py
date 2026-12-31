"""Fine-tune YOLO26n-sem on the 12 classes. Run on a PC or Colab with an NVIDIA GPU, not on the Jetson.

Smoke test:  python training/train.py --data data/legged12_ade.yaml --epochs 1 --fraction 0.01
Full run:    python training/train.py --data data/legged12_ade.yaml --epochs 100
Own images:  python training/train.py --data data/robot12/robot12.yaml --model runs/ade/weights/best.pt --epochs 60 --lr 0.0003
"""
import argparse
from pathlib import Path

import albumentations as A
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--model", default="yolo26n-sem-ade20k.pt")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--lr", type=float, default=0.001)
p.add_argument("--fraction", type=float, default=1.0)
p.add_argument("--device", default=None)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--name", default="legged12")
a = p.parse_args()

# Pixel-only changes. Rotation and scaling are done by Ultralytics on image and mask together.
walking_camera = [
    A.MotionBlur(blur_limit=(3, 15), p=0.3),
    A.RandomBrightnessContrast(0.35, 0.3, p=0.4),
    A.RandomGamma((60, 150), p=0.2),
    A.GaussNoise(std_range=(0.02, 0.08), p=0.15),
    A.ImageCompression(quality_range=(50, 95), p=0.2),
]
model = YOLO(a.model)
model.train(
    data=a.data, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, device=a.device, workers=a.workers,
    fraction=a.fraction, optimizer="AdamW", lr0=a.lr, cos_lr=True, patience=30,
    degrees=10.0, scale=0.5, translate=0.1, mosaic=0.5, close_mosaic=15, fliplr=0.5,
    augmentations=walking_camera, project=str(Path("runs").resolve()), name=a.name)
print("best weights:", model.trainer.best)
