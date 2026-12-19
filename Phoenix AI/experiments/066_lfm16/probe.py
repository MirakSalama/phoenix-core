"""Bounded DDR-streaming baseline versus the unchanged LFM350 NPU program."""
import ctypes
import importlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PORTABLE = ROOT / "dist/Phoenix-AI-Portable-win-x64"
sys.path.insert(0, str(ROOT / "experiments"))


def save(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def probe():
    import numpy as np
    import npu_direct as nd
    source=HERE.parent/"043_npu_memory_compute"
    nd.require_phoenix()
    keep, rows = [], []
    for mib in (64, 256):
        count = mib * 1024 * 1024 // 2
        program = nd.Program(source/f"stream-{mib}.xclbin",source/f"stream-{mib}.bin")
        weights, out = nd.Buffer(count), nd.Buffer(128)
        keep += [program, weights, out]
        # Each tile must return its own final object's marker. Output ordering
        # is column-major: tiles 0,4,1,5,2,6,3,7.
        weights.array[:] = 0
        per_core = count // 8
        for k in range(8):
            weights.array[(k + 1) * per_core - 512] = k + 1
        weights.to_device()
        expected = np.repeat([1, 5, 2, 6, 3, 7, 4, 8], 16)
        samples = []
        for repeat in range(9):
            started = time.perf_counter()
            program(weights, out)
            elapsed = time.perf_counter() - started
            actual = out.from_device().astype(np.float32)
            if not np.array_equal(actual, expected):
                raise RuntimeError(f"{mib} MiB stream marker mismatch: {actual[::16]}")
            if repeat >= 2:
                samples.append(elapsed)
        med = statistics.median(samples)
        rows.append({"mib": mib, "bytes": count * 2, "seconds": samples,
                     "median_ms": med * 1000, "gb_s": count * 2 / med / 1e9,
                     "all_markers_correct": True})
    save("stream.json", rows)
    print("stream GB/s",192*1024**2/(rows[1]["median_ms"]-rows[0]["median_ms"])/1e6)
    nd.finish()


probe()
