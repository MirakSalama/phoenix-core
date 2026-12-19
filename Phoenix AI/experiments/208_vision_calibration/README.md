# 208 — Phoenix Core pretrained vision calibration

Two fixed adapters, isolated from 207 and production. Tested on Phoenix NPU1 in Performance mode. XRT verified the worker and partition at both ends. Performance restored to initial Default after the batch. Sixteen tiles use columns 1–4. Twenty use 0–4, with column 0 fed through 1. No GPU provider or CPU inference engine. Host work includes offline export, normalization and LUT construction, live orchestration, DMA packet packing, im2col, nearest-neighbor replication, slicing, concatenation, and scoring. This is accelerator-only model arithmetic with substantial host data movement, not a device-resident graph.

## Findings

Five alternating paired trials per model, one fresh worker per image per layout. Mean latency from packed input through decoded tensors includes host layout work and XRT. Load is separate, first inference included. Memory is peak process working set, not total shared device RAM. The 20-tile default switches to 16 only with 5 wins and at least 5% median saving above three median absolute deviations. Reference here means bit-identical between layouts, not parity with another framework.

- YOLOv8 640 square. 16 tiles 14.324 s, 249.1 MiB, 2053 submissions. 20 tiles 11.696 s, 251.0 MiB, 1642 submissions. 18.3% less latency. Selected 20. Both found 6/6 expected class presences across 5 photos at confidence >=0.5 with positive box sizes. No NMS, IoU, false-positive measurement or mAP. DFL uses Q20 exponent tables and integer division, XYWH fixed point in sixteenths of a pixel and scores in bytes.
- MobileNet V1 0.25 128 quantized. 16 tiles 210.81 ms, 109.7 MiB. 20 tiles 212.36 ms, 110.8 MiB. 30 submissions each. Kept 20 on an inconclusive difference. Both got 1/5 top one, 3/5 top five using logits. Very small sample, not a quality certification. The class scores and logits matched across layouts. Investigate export parity before deployment. No software inference was used to generate reference outputs.
- All 10 pairs matched raw and decoded bytes. The two networks share a single device image per layout, including blocked matrix multiply, activation, residual, pooling, depthwise, box and probability routines. Static export is model-specific. With five samples this is a feasibility test. Neither throughput supports real-time video.

## Reproduce locally

Run from this directory. Requires the 207 Python controller, Phoenix portable Python with XRT, system Python with NumPy, and AMD XDNA1. Build with build.ps1 and the existing IRON environment if images are absent. The final source is math.cc and chains.py. The screen folder and earlier logs describe the reduced-size raw-head check only. For offline re-export use python export.py with Pillow, ONNX, flatbuffers and the extracted tflite 2.18.0 schema wheel in parser. The input ONNX graph is fixed to the local camera model. Do not substitute a different graph without auditing the exporter.

- python -B calibrate.py report regenerates profiles from the original saved runs only. Use only with original artifacts.
- python -B calibrate.py calibrate runs both again and saves new profiles. No automatic background runs.
- python -B calibrate.py run --model mobile --case dog uses a cached layout. Other valid combinations in bench.py. Output in inference. Changing artifacts invalidates the selected profile. No production integrations.
- run.log, runs, both profiles and the worker logs contain source hashes in the model manifests, paired outputs, scores, times, and XRT evidence. New runs go under calibrations. No host-reference accuracy check, sustained throughput test or per-tile occupancy trace.

## Inputs

- Local xdna1-camera/models/yolov8/DetectionModel_int.onnx
- https://storage.googleapis.com/download.tensorflow.org/models/mobilenet_v1_2018_08_02/mobilenet_v1_0.25_128_quant.tgz
- https://github.com/ultralytics/ultralytics/tree/main/ultralytics/assets (bus and zidane)
- https://github.com/pytorch/hub (dog and imagenet_classes)
- https://github.com/EliSchwartz/imagenet-sample-images (goldfish, African elephant, tabby, banana)
- https://pypi.org/project/tflite/2.18.0/
