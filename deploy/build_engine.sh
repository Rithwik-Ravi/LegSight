#!/usr/bin/env bash
# Run ON THE JETSON. Turns model.onnx into model.engine (FP16). Rebuild after any JetPack update.
set -euo pipefail
onnx="${1:?usage: deploy/build_engine.sh models/baseline_ade.onnx}"
trt=/usr/src/tensorrt/bin/trtexec
[[ -x $trt ]] || { echo "trtexec not found. Install it with: sudo apt install libnvinfer-bin"; exit 1; }
$trt --onnx="$onnx" --saveEngine="${onnx%.onnx}.engine" --fp16 --skipInference
ls -lh "${onnx%.onnx}.engine"
