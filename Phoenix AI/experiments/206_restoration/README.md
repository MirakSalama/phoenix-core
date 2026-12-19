# 206 — independent luma restoration screens

No hardware promotion. No device run or power change. Offline training and quality references on host including simulated INT8 with floating rescale. No GPU. Test results are specific to these two small networks.

Native 224 square luma center crops. Two 48-frame training sources (tree and Zuzu), one 16-frame validation source (Starlight), three held-out 16-frame sources (vtest, Megamind, hakko1), each with two degradations per task. Sources include existing compression, so the reference only tests recovery of added damage. Independent 2x2 pixel unshuffle, four 3x3 convolutions 4/16/16/16/4, shuffle and add. Seed 206. Noise standard deviations 10/22 train and 12/20 test. H264 CRF 30/39 train, 35 test plus unseen VP9 CRF 42. No per-frame tuning or temporal feedback.

Use validation MSE to choose one conventional filter per task including identity. Noise adds nonlocal means, compression adds deblock, both include Gaussian and bilateral. Require 10% lower MSE than the better of identity and selected filter, SSIM no worse than filter, edge gradient MSE and static-region mean absolute change in error at most 5% worse, INT8 MSE at most 2% above float. Static mask uses reference local motion. No perceptual or live claims.

Primary (noise.json, codec.json): simulated INT8 denoising reduced input MSE 76.99% but 36.35% more error than nonlocal means. Codec repair 4.07% worse than input and 4.97% worse than bilateral. Both lost every primary segment to selected controls. Packing roundtrip, raw scores and means verified. Two static test crops prompted an additional frozen check on highest mean motion windows selected by clean content only. See motion folder. Noise and codec respectively 46.65% and 4.42% worse than controls. Neither float model cleared quality either. Training diversity limited. Do not infer hardware performance.

JSON rows in source then degradation order. Methods input, control, float, simulated INT8. Columns MSE, SSIM, edge error, flicker proxy. PNGs reference / input / conventional / INT8. Keep fixtures local.

Run python train.py then python quality.py then python verify.py in this folder. Python torch CPU, scipy, numpy, Pillow and FFmpeg with libx264 and libvpx-vp9 needed. Keep 205 and Perch source clips. For motion sensitivity run python moving.py inside motion with copies of the two frozen pt files, clip2.npz, train.py and quality.py. Uses saved motion fixtures when present. Fresh generation requires an empty motion fixture set for reproducible RNG sequence. Original input generation logs retained.

Deferred if quality passes in future: 20 vs 16 straight paths, NPU-only model math Performance, full 720p measured 30fps with 33.3ms p95, 8 native pixels halo, exact seams and pixel phase checks.
