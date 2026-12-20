"""Compile the two XDNA 1 programs used alongside experiment 034's packed GEMV."""
from pathlib import Path
import shutil
import sys
import aie.iron as iron
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import Buffer, CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU1, Tile
from aie.iron.kernel import ExternalFunction
from aie.utils import config
import numpy as np

HERE = Path(__file__).resolve().parent


def recurrent(src, dst, op, buf, scratch):
    for _ in range_(6):
        for j in range_(4):
            packet = src.acquire(1)
            op(packet, scratch, buf, 0, j)
            src.release(1)
        for j in range_(128):
            packet = src.acquire(1)
            result = dst.acquire(1)
            op(packet, result, buf, 1, j)
            src.release(1)
            dst.release(1)
        result = dst.acquire(1)
        op(scratch, result, buf, 2, 0)
        dst.release(1)


def vector(src, dst, op):
    packet = src.acquire(1)
    result = dst.acquire(1)
    op(packet, result)
    src.release(1)
    dst.release(1)


def build(name):
    state = name == "state"
    ins, outs = (128, 128) if state else (4096, 1280)
    ni, no = (6*132*128, 6*129*128) if state else (count*ins, count*outs)
    src_t = np.ndarray[(ins,), np.dtype[np.float32]]
    dst_t = np.ndarray[(outs,), np.dtype[np.float32]]
    buf_t = np.ndarray[(640,), np.dtype[np.float32]]

    @iron.jit
    def program(data: In, result: Out, *, batches: CompileTime[int]):
        src = [ObjectFifo(src_t, depth=2 if state else 1, name=f"s{k}") for k in range(8)]
        dst = [ObjectFifo(dst_t, depth=2 if state else 1, name=f"d{k}") for k in range(8)]
        fn = ExternalFunction("bonsai_" + name, source_file=str(HERE.parent / "219_bonsai_ternary" / (name + ".cc")),
                              arg_types=[src_t, dst_t] + ([buf_t, np.int32, np.int32] if state else []),
                              include_dirs=[config.cxx_header_path(), str(HERE.parent / "kernels/x8")])
        workers = []
        for k in range(8):
            args = [src[k].cons(), dst[k].prod(), fn]
            if state:
                args.extend([Buffer(buf_t, name=f"buf{k}"), Buffer(src_t, name=f"tmp{k}")])
            workers.append(Worker(recurrent if state else vector, args, tile=Tile(k//2, 2+k%2),
                                  dynamic_objfifo_lowering=True))

        def sequence(x, y, sources, sinks):
            group = TaskGroup()
            for k in range(8):
                tx = TensorAccessPattern((8*ni,), k*ni, [1,1,1,ni], [0,0,0,1])
                ty = TensorAccessPattern((8*no,), k*no, [1,1,1,no], [0,0,0,1])
                sources[k].fill(x, tap=tx, group=group)
                sinks[k].drain(y, tap=ty, group=group, wait=True)
            group.finish()

        rt = Runtime(sequence, [np.ndarray[(8*ni,), np.dtype[np.float32]], np.ndarray[(8*no,), np.dtype[np.float32]],
                                [src[k].prod(tile=Tile(k//2, 0)) for k in range(8)],
                                [dst[k].cons(tile=Tile(k//2, 0)) for k in range(8)]])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    binary, commands = program.specialize(batches=count).compilable.compile()

    shutil.copy2(commands, HERE / (name + f"-{count}.bin"))


if __name__ == "__main__":
    iron.set_current_device(NPU1())
    for count in (2,3,4,5,6,8):
        build("vector")
