from itertools import product
from math import prod
from typing import Protocol

import torch
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata
from torch.distributed.tensor import DTensor

from ..patterns import fill_prng

BLOCK = 4 << 20


class CheckpointEngine(Protocol):
    def transfer(self, mode, path, model, optimizer, fmt, *, sink="check") -> dict: ...


def checkpoint_tensors(model, optimizer, engine):
    native = engine == "dcp"
    parameters = dict(model.named_parameters())
    if native:
        tensors = {f"model.{name}": p.detach() for name, p in parameters.items()}
    else:
        aliases = {
            n for n, _ in model.named_parameters(remove_duplicate=False)
        } - parameters.keys()
        tensors = {n: v for n, v in model.state_dict().items() if n not in aliases}
    if optimizer is not None:
        prefix = "optimizer" if native else "state"
        for name, p in parameters.items():
            for field, value in optimizer.state.get(p, {}).items():
                tensors[f"{prefix}.{name}.{field}"] = value
    return tensors


def tiles(offsets, sizes, capacity):
    step = [1] * len(sizes)
    for axis in reversed(range(len(step))):
        step[axis] = max(1, min(sizes[axis], capacity))
        capacity //= step[axis]
    for start in product(*(range(0, n, s) for n, s in zip(sizes, step))):
        yield ChunkStorageMetadata(
            torch.Size(a + b for a, b in zip(offsets, start)),
            torch.Size(min(s, n - b) for s, n, b in zip(step, sizes, start)),
        )


def pattern(key, shape, offsets, sizes, dtype):
    result = torch.empty(sizes, dtype=dtype)
    raw = memoryview(result.reshape(-1).view(torch.uint8).numpy())
    width = result.element_size()
    axis = len(shape) - 1
    while axis > 0 and sizes[axis] == shape[axis]:
        axis -= 1
    length = prod(sizes[axis:]) * width if shape else width
    strides = [prod(shape[i + 1 :]) for i in range(len(shape))]
    base = sum(a * b for a, b in zip(offsets, strides))
    for i, coord in enumerate(product(*(range(n) for n in sizes[: max(0, axis)]))):
        start = base + sum(a * b for a, b in zip(coord, strides))
        fill_prng(raw[i * length : (i + 1) * length], key, start * width)
    return result


def local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def tensor_slice(tensor, offsets, sizes):
    return tensor[tuple(slice(o, o + s) for o, s in zip(offsets, sizes, strict=True))]


@torch.no_grad()
def apply_pattern(tensors, *, verify):
    for key, tensor in tensors.items():
        shard = local(tensor)
        origin = (
            tensor.__create_chunk_list__()[0].offsets
            if isinstance(tensor, DTensor)
            else (0,) * tensor.ndim
        )
        for tile in tiles(
            (0,) * shard.ndim, shard.shape, BLOCK // shard.element_size()
        ):
            offsets = tuple(a + b for a, b in zip(origin, tile.offsets, strict=True))
            actual = tensor_slice(shard, tile.offsets, tile.sizes)
            expected = (
                torch.tensor(7.0)
                if key.endswith(".step") and tensor.ndim == 0
                else pattern(key, tensor.shape, offsets, tile.sizes, tensor.dtype)
            )
            if not verify:
                actual.copy_(expected)
            elif not torch.equal(
                actual.cpu().contiguous().reshape(-1).view(torch.uint8),
                expected.reshape(-1).view(torch.uint8),
            ):
                raise ValueError(f"byte mismatch in {key} at {offsets}")
