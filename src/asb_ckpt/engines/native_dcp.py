"""Bound each native torch.save record before collective DCP planning."""

from contextlib import contextmanager
from dataclasses import replace
from math import prod
from time import perf_counter

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.metadata import MetadataIndex
from torch.distributed.checkpoint.planner import WriteItemType
from torch.distributed.tensor import DTensor

from ..telemetry import instrument
from .base import BLOCK, checkpoint_tensors, local, pattern, tensor_slice, tiles


class Save(dcp.DefaultSavePlanner):
    def create_local_plan(self):
        plan = super().create_local_plan()
        items = []
        for item in plan.items:
            data = item.tensor_data
            width = torch.empty((), dtype=data.properties.dtype).element_size()
            for chunk in tiles(data.chunk.offsets, data.chunk.sizes, BLOCK // width):
                items.append(
                    replace(
                        item,
                        index=MetadataIndex(item.index.fqn, chunk.offsets),
                        type=WriteItemType.SHARD,
                        tensor_data=replace(data, chunk=chunk),
                    )
                )
        return replace(plan, items=items)

    def resolve_data(self, item):
        start = perf_counter()
        data = item.tensor_data
        key = item.index.fqn
        source = self.state_dict[key]
        offsets = data.chunk.offsets
        if source.is_meta:
            tensor = pattern(key, data.size, offsets, data.chunk.sizes, source.dtype)
        else:
            if isinstance(source, DTensor):
                origin = source.__create_chunk_list__()[0].offsets
                offsets = [a - b for a, b in zip(offsets, origin, strict=True)]
            tensor = tensor_slice(local(source), offsets, data.chunk.sizes).cpu()
        self.elapsed += perf_counter() - start
        self.key_bytes[key] += tensor.nbytes
        return tensor


class Load(dcp.DefaultLoadPlanner):
    def set_up_planner(self, state_dict, metadata=None, is_coordinator=False):
        # Default setup materializes meta tensors. Local planning needs only geometry.
        self.ring = torch.empty(BLOCK, dtype=torch.uint8)
        self.state_dict = state_dict
        self.metadata = metadata
        self.is_coordinator = is_coordinator

    def create_local_plan(self):
        plan = super().create_local_plan()
        items = []
        for req in plan.items:
            capacity = BLOCK // self.state_dict[req.dest_index.fqn].element_size()
            if prod(req.lengths) <= capacity:
                items.append(req)
                continue
            # Stock real-tensor saves can have records larger than the meta ring.
            for tile in tiles(req.dest_offsets, req.lengths, capacity):
                offsets = torch.Size(
                    s + t - d
                    for s, t, d in zip(
                        req.storage_offsets, tile.offsets, req.dest_offsets, strict=True
                    )
                )
                items.append(
                    replace(
                        req,
                        dest_offsets=tile.offsets,
                        storage_offsets=offsets,
                        lengths=tile.sizes,
                    )
                )
        return replace(plan, items=items)

    def resolve_tensor(self, req):
        dtype = self.state_dict[req.dest_index.fqn].dtype
        return self.ring.view(dtype)[: prod(req.lengths)].view(req.lengths)

    def commit_tensor(self, req, tensor):
        key = req.dest_index.fqn
        self.key_bytes[key] += tensor.nbytes
        if self.sink != "check":
            return
        start = perf_counter()
        dest = self.state_dict[key]
        offsets = [a + b for a, b in zip(req.dest_index.offset, req.dest_offsets)]
        expected = (
            pattern(key, dest.shape, offsets, req.lengths, tensor.dtype)
            if dest.is_meta
            else tensor_slice(local(dest), req.dest_offsets, req.lengths)
            .contiguous()
            .cpu()
        )
        if not torch.equal(
            expected.reshape(-1).view(torch.uint8), tensor.reshape(-1).view(torch.uint8)
        ):
            raise ValueError(f"byte mismatch in {key} at {offsets}")
        self.elapsed += perf_counter() - start


class MeteredStream:
    def __init__(self, stream, totals):
        self.stream = stream
        self.totals = totals

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def read(self, *args):
        data = self.stream.read(*args)
        self.totals["engine_bytes"] += len(data)
        return data

    def readinto(self, buf):
        count = self.stream.readinto(buf)
        self.totals["engine_bytes"] += count
        return count

    def write(self, buf):
        count = self.stream.write(buf)
        self.totals["engine_bytes"] += count
        return count


def count_io(storage, totals):
    create = storage.fs.create_stream
    totals["engine_bytes"] = 0

    @contextmanager
    def opened(path, mode):
        with create(path, mode) as stream:
            yield (
                MeteredStream(stream, totals)
                if str(path).endswith(".distcp")
                else stream
            )

    storage.fs.create_stream = opened


class NativeDCP:
    def transfer(self, mode, path, model, optimizer, fmt, *, sink="check"):
        if fmt != "dcp":
            raise ValueError("For safetensors or hf select --engine gdcp")
        if sink not in ("check", "ring"):
            raise ValueError(f"Unsupported sink mode: {sink}")
        state = checkpoint_tensors(model, optimizer, "dcp")
        device = next(model.parameters()).device.type
        if device == "meta":
            planner = (Save if mode == "save" else Load)(flatten_state_dict=False)
            planner.key_bytes = dict.fromkeys(state, 0)
            planner.elapsed = 0
            planner.sink = sink
        else:
            planner = (
                dcp.DefaultSavePlanner if mode == "save" else dcp.DefaultLoadPlanner
            )(flatten_state_dict=False)
        totals = {}
        for method in ("create_local_plan", "create_global_plan"):
            instrument(planner, method, totals, "cpu_plan_s")
        if mode == "save":
            storage = dcp.FileSystemWriter(
                path, thread_count=1, per_thread_copy_ahead=0
            )
            count_io(storage, totals)
            instrument(storage, "write_data", totals, "payload_io_s")
            instrument(storage, "finish", totals, "metadata_io_s")
            dcp.save(state, storage_writer=storage, planner=planner)
        else:
            storage = dcp.FileSystemReader(path)
            count_io(storage, totals)
            instrument(storage, "read_metadata", totals, "metadata_io_s")
            instrument(storage, "read_data", totals, "payload_io_s")
            dcp.load(state, storage_reader=storage, planner=planner)
            if device == "meta" and sink == "check":
                for key, dest in state.items():
                    expected = local(dest).nbytes
                    if planner.key_bytes[key] != expected:
                        raise ValueError(
                            f"{key}: expected {expected} bytes, received {planner.key_bytes[key]}"
                        )
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = 0.0
        if device == "meta":
            moved = sum(planner.key_bytes.values())
            elapsed = planner.elapsed
        elif mode == "save":
            moved = sum(
                item.tensor_data.chunk.sizes.numel()
                * state[item.index.fqn].element_size()
                for item in planner.plan.items
            )
        else:
            moved = sum(local(t).nbytes for t in state.values())
        totals["payload_io_s"] = max(0.0, totals["payload_io_s"] - elapsed)
        return dict(
            bytes=moved,
            accessor_s=elapsed,
            byte_verified=(device == "meta" and mode == "load" and sink == "check"),
            **totals,
        )
