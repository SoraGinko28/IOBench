import pytest
import torch.distributed as dist

from asb_ckpt.engines import engine
from asb_ckpt.models import ModelSpec, estimate_checkpoint
from asb_ckpt.sharding import _build_model, resolve_parallel_spec


@pytest.mark.parametrize(
    "backend,fmt",
    [("dcp", "dcp"), ("gdcp", "safetensors"), ("gdcp", "dcp"), ("gdcp", "hf")],
)
def test_optimizer_states(tmp_path, backend, fmt):
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "init").as_uri(), world_size=1, rank=0
    )
    try:
        mesh = resolve_parallel_spec("fsdp", 1)
        spec = ModelSpec("tiny")
        for state in ("sgd", "adamw", "adamw-master", "flat"):
            path = tmp_path / state
            est = estimate_checkpoint(spec, state=state)
            for mode in ("save", "load"):
                model, optim = _build_model(spec, mesh, "meta", state)
                stats = engine(backend).transfer(mode, path, model, optim, fmt)
                assert stats["bytes"] >= est["total_logical_bytes"]
    finally:
        dist.destroy_process_group()


def test_flat_mixed_mesh_reshard(tmp_path):
    """A flattened column shard must keep disjoint rows from overlapping."""
    import os
    import socket
    import subprocess
    import sys
    from pathlib import Path

    for ranks, mode in [(8, "save"), (1, "load")]:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--master-addr=127.0.0.1",
                f"--master-port={port}",
                f"--nproc-per-node={ranks}",
                str(Path(__file__).resolve()),
                str(tmp_path),
                mode,
            ],
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            timeout=180,
        )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    dist.init_process_group("gloo")
    try:
        world = dist.get_world_size()
        mesh = resolve_parallel_spec("hsdp-tp-mixed" if world == 8 else "fsdp", world)
        for state in ("flat", "adamw-master"):
            model, opt = _build_model(ModelSpec("tiny"), mesh, "meta", state)
            for name, fmt in (
                ("dcp", "dcp"),
                ("gdcp", "safetensors"),
                ("gdcp", "dcp"),
                ("gdcp", "hf"),
            ):
                stats = engine(name).transfer(
                    sys.argv[2],
                    Path(sys.argv[1]) / f"{name}-{fmt}-{state}",
                    model,
                    opt,
                    fmt,
                )
                if world == 1:
                    assert (
                        stats["bytes"]
                        >= estimate_checkpoint(ModelSpec("tiny"), state=state)[
                            "total_logical_bytes"
                        ]
                    )
    finally:
        dist.destroy_process_group()
