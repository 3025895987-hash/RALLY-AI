"""Static parser for RacketVision RacketPose's two exact upstream checkpoints.

Use Python 3.11+ and numpy. No pickle loading, torch imports, dynamic globals,
or code embedded in checkpoint files are used. Each download is authenticated
by a SHA256 pinned to the upstream HF LFS records before extraction.
"""

import hashlib
import math
import pickletools
from pathlib import Path
import re
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent / 'racketpose'
FILES = {
    'pose': (
        'best_PCK_epoch_90.pth',
        'faab22d4c8753759a6c6d4b48241e97b560f5a1b4374ba5cd4074932801a51e2',
        362,
    ),
    'det': ('epoch_300.pth', 'e6ad74371259d844b11529a64b09052edaec4277ce9ebeeca64d77b9131a19cd', 692),
}
OUTPUTS = {
    'pose.npz': '549799f5be216f22c4299ac61fd2a22bc7e26cb2e6b427f0fc3845b762c20f9e',
    'det.npz': '653fe319068c971298a33e732ae5a5503b28f5cc946a630bd57a72fc6c86d3c3',
}
DTYPES = {'torch FloatStorage': '<f4', 'torch LongStorage': '<i8'}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(p):
    with p.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def describe(blob):
    # Only parse the exact state_dict substream. Memo identifiers there do
    # not refer to the metadata, history, optimizer, or other outer fields.
    marker = object()
    items = pickletools.genops(blob)
    for op, value, offset in items:
        if op.name == 'BINUNICODE' and value == 'state_dict':
            break
    else:
        raise ValueError('missing state_dict')
    memo, stack = {}, ['state_dict']
    for op, arg, offset in items:
        name = op.name
        if name in ('BINUNICODE', 'BININT', 'BININT1', 'BININT2'):
            stack.append(arg)
        elif name == 'GLOBAL':
            check(arg in (*DTYPES, 'collections OrderedDict', 'torch._utils _rebuild_tensor_v2'), arg)
            stack.append(arg)
        elif name in ('BINPUT', 'LONG_BINPUT'):
            memo[arg] = stack[-1]
        elif name in ('BINGET', 'LONG_BINGET'):
            stack.append(memo[arg])
        elif name == 'EMPTY_TUPLE':
            stack.append(())
        elif name == 'MARK':
            stack.append(marker)
        elif name == 'TUPLE':
            pos = next(i for i in range(len(stack) - 1, -1, -1) if stack[i] is marker)
            stack[pos:] = [tuple(stack[pos + 1 :])]
        elif name in ('TUPLE1', 'TUPLE2', 'TUPLE3'):
            n = int(name[-1])
            stack[-n:] = [tuple(stack[-n:])]
        elif name == 'NEWFALSE':
            stack.append(False)
        elif name == 'BINPERSID':
            key, dtype, index, device, size = stack[-1]
            check(
                key == 'storage' and dtype in DTYPES and index.isdigit() and device == 'cuda:0',
                stack[-1],
            )
            stack[-1] = (index, DTYPES[dtype], size)
        elif name == 'REDUCE':
            args, label = stack.pop(), stack.pop()
            if label == 'collections OrderedDict':
                check(args == (), 'unexpected constructor arguments')
                stack.append({})
            elif label == 'torch._utils _rebuild_tensor_v2':
                (index, dtype, size), start, shape, strides, grad, hooks = args
                check(start == 0 and not grad and hooks == {}, 'unexpected tensor properties')
                check(size == math.prod(shape) and len(shape) == len(strides), 'mismatched shape')
                check(
                    all(math.prod(shape[i + 1 :]) == s for i, s in enumerate(strides)),
                    'non-contiguous tensor',
                )
                stack.append((index, dtype, shape))
            else:
                raise ValueError('unexpected operation')
        elif name == 'SETITEMS':
            check(
                stack[:3] == ['state_dict', {}, marker] and len(stack) % 2 == 1, 'malformed state_dict'
            )
            specs = dict(zip(stack[3::2], stack[4::2]))
            check(len(specs) * 2 + 3 == len(stack), 'duplicate key')
            check(all(re.fullmatch(r'[a-zA-Z0-9_.]+', k) for k in specs), 'unsupported key')
            return specs
        else:
            raise ValueError(f'unsupported {name} at {offset}')
    raise ValueError('no state_dict items')


def extract(tag):
    import numpy as np

    source, expected, count = FILES[tag]
    path = ROOT / source
    check(digest(path) == expected, f'SHA-256 mismatch: {path}')
    arrays = {}
    with ZipFile(path) as package:
        specs = describe(package.read('archive/data.pkl'))
        check(len(specs) == count, 'wrong key count')
        for key, (index, dtype, shape) in specs.items():
            raw = package.read('archive/data/' + index)
            array = np.frombuffer(raw, dtype=dtype).reshape(shape)
            check(np.isfinite(array).all(), 'non-finite weights')
            arrays[key] = array
    dest = ROOT / (tag + '.npz')
    tmp = ROOT / (tag + '.tmp.npz')
    np.savez(tmp, **arrays)
    with np.load(tmp, allow_pickle=False) as test:
        check(list(test.files) == list(arrays), 'key mismatch')
        for key, value in arrays.items():
            check(
                np.array_equal(test[key], value) and value.dtype == test[key].dtype, 'numeric mismatch'
            )
    check(digest(tmp) == OUTPUTS[dest.name], f'SHA-256 mismatch: {dest.name}')
    tmp.replace(dest)
