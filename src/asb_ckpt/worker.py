import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from . import cache_control
from .cache_control import (
    block_device_io_bytes,
    block_device_stat,
    checkpoint_files,
    cold,
    proc_io,
)
from .doctor import node
from .engines import engine
from .engines.base import apply_pattern, checkpoint_tensors, local
from .models import ModelSpec
from .schemas import read, write
from .sharding import _build_model, resolve_parallel_spec


def topology(case):
    return resolve_parallel_spec(
        case.get("layout", "fsdp"),
        case["ranks"],
        **{
            k: case[k]
            for k in (
                "tp",
                "dp_shard",
                "dp_replicate",
                "mesh",
                "tp_style",
                "placement_policy",
            )
            if k in case
        },
    )


@contextmanager
def pss_sampler():
    rollup = Path("/proc/self/smaps_rollup")
    peak = []
    if not rollup.is_file():
        yield peak
        return
    # Sample through a separate process so /proc/self/io excludes smaps reads.
    with (
        rollup.open() as stream,
        subprocess.Popen(
            [sys.executable, cache_control.__file__, str(stream.fileno())],
            pass_fds=(stream.fileno(),),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as sampler,
    ):
        try:
            yield peak
        finally:
            output, _ = sampler.communicate()
            if output.strip():
                peak.append(int(output))


def sync_files(files):
    for file in files:
        with file.open("rb") as stream:
            os.fsync(stream.fileno())


def sync_directories(path):
    dirs = [p for p in path.rglob("*") if not p.is_symlink() and p.is_dir()]
    for directory in [
        *sorted(dirs, key=lambda p: len(p.parts), reverse=True),
        path,
        path.parent,
    ]:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def work(case, mode, path, out):
    spec = ModelSpec(case["model"], **case.get("overrides", {}))
    tensor_device = case.get("device", "meta")
    sink = case.get("sink", "check")
    model, optimizer = _build_model(spec, topology(case), tensor_device, case["state"])
    if tensor_device != "meta":
        tensors = checkpoint_tensors(model, optimizer, case["engine"])
        if mode == "save":
            apply_pattern(tensors, verify=False)
        else:
            for tensor in tensors.values():
                local(tensor).detach().zero_()
        expected_keys = set(tensors) if mode == "load" and sink == "check" else None
        del tensors
        if tensor_device == "cuda":
            torch.cuda.synchronize()
    impl = engine(case["engine"])
    leader = int(os.environ.get("LOCAL_RANK", "0")) == 0
    system = node(path.parent)
    evidence = cold(path) if leader and mode == "load" else None
    rank, world = dist.get_rank(), dist.get_world_size()
    stat = block_device_stat(path.parent) if leader else None
    external = barrier = 0.0

    def wait():
        nonlocal barrier
        started = perf_counter()
        dist.barrier()
        barrier += perf_counter() - started

    with pss_sampler() as peak:
        dist.barrier()  # Exclude other ranks' preflight and cache eviction.
        before_dev = block_device_io_bytes(path.parent) if stat else None
        dist.barrier()  # No rank starts transfer before its node's device sample.
        before_io = proc_io()
        start = perf_counter()
        stats = impl.transfer(mode, path, model, optimizer, case["format"], sink=sink)
        engine_return = perf_counter() - start
        if mode == "save":
            wait()
            t = perf_counter()
            sync_files(checkpoint_files(path)[rank::world])
            external = perf_counter() - t
            wait()
            if rank == 0:
                t = perf_counter()
                sync_directories(path)
                external += perf_counter() - t
        after_io = proc_io()
        wait()
        wall = perf_counter() - start
        after_dev = block_device_io_bytes(path.parent) if stat else None
    if tensor_device != "meta" and mode == "load" and sink == "check":
        started = perf_counter()
        restored = checkpoint_tensors(model, optimizer, case["engine"])
        if restored.keys() != expected_keys:
            raise ValueError("restored tensor keys differ from destination")
        apply_pattern(restored, verify=True)
        stats.update(byte_verified=True, verify_s=perf_counter() - started)
    counters = ("rchar", "wchar", "read_bytes", "write_bytes")
    posix = (
        {k: after_io[k] - before_io[k] for k in counters}
        if all(k in before_io and k in after_io for k in counters)
        else None
    )
    device = None
    if before_dev is not None and after_dev is not None:
        direction = int(mode == "save")
        delta = after_dev[direction] - before_dev[direction]
        if delta >= 0:
            device = {"device": stat.parent.name, "bytes": delta}
    stats["commit_s"] = stats.get("commit_s", 0.0) + external
    stats["collective_s"] = stats.get("collective_s", 0.0) + barrier
    stats.update(
        node=system,
        node_leader=leader,
        rank=rank,
        cold=evidence,
        pss=peak[0] if peak else None,
        posix_io=posix,
        block_device=device,
        device=tensor_device,
        wall_s=wall,
        engine_return_s=engine_return,
        external_fsync_s=external,
        barrier_s=barrier,
    )
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, stats)
    if dist.get_rank() == 0:
        write(out, gathered)


def process_backend(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device=cuda requires CUDA, but torch.cuda.is_available() is false"
            )
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank % torch.cuda.device_count())
        return "cpu:gloo,cuda:nccl"
    if device in ("cpu", "meta"):
        return "gloo"
    raise ValueError(f"Unsupported device: {device}")


def main():
    case_path, mode, path, out, *extra = sys.argv[1:]
    case = read(case_path)
    backend = process_backend(case.get("device", "meta"))
    if extra == ["--single"]:
        from uuid import uuid4

        store = (Path(out).resolve().parent / uuid4().hex).as_uri()
        dist.init_process_group(backend, init_method=store, rank=0, world_size=1)
    else:
        dist.init_process_group(backend)
    try:
        work(case, mode, Path(path), out)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
