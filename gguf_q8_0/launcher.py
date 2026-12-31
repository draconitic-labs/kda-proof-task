"""Launches a proved kernel. This file is the task's, and nothing submitted runs on the host.

The proof assumes four relations between the sizes, so they're checked on the real buffers
before each launch.
"""
import ctypes
import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SHAPE = json.loads((HERE / 'shape.json').read_text())
CUDA = ctypes.CDLL('libcuda.so.1')
kernel = None


def call(name, *args):
    code = getattr(CUDA, name)(*args)
    if code:
        raise RuntimeError(f'{name} returned {code}')


def load():
    global kernel
    torch.cuda.current_stream()  # makes PyTorch's CUDA context the current one
    module, function = ctypes.c_void_p(), ctypes.c_void_p()
    call('cuModuleLoadData', ctypes.byref(module), (HERE / 'candidate.ptx').read_bytes() + b'\0')
    call('cuModuleGetFunction', ctypes.byref(function), module, b'q8_0')
    kernel = function


def run(w, x, groups, stride, rows):
    if w.dtype != torch.uint8 or x.dtype != torch.float32 or not (w.is_contiguous() and x.is_contiguous()):
        raise TypeError('w must be contiguous uint8 and x contiguous float32')
    sizes = (groups, stride, rows)
    if not (all(0 <= n < 2**32 for n in sizes) and stride >= 34 * groups
            and w.numel() >= rows * stride and x.numel() >= 32 * groups):
        raise ValueError(f'the contract does not allow groups, stride, rows = {sizes}')
    if kernel is None:
        load()
    y = torch.empty(rows, dtype=torch.float32, device=w.device)
    values = [ctypes.c_uint64(v) for t in (w, x, y) for v in (t.data_ptr(), t.numel())]
    values += [ctypes.c_uint32(n) for n in sizes]
    slots = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
    blocks = -(-rows // SHAPE['rows_per_block'])
    if blocks:
        call('cuLaunchKernel', kernel, blocks, 1, 1, SHAPE['block'], 1, 1, 0,
             ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), slots, None)
    return y
