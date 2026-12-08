import json
import os
import subprocess
import sys

import pytest


@pytest.fixture
def roundtrip(tmp_path):
    def run(engine, fmt):
        fixture = tmp_path / "case.json"
        checkpoint = tmp_path / "checkpoint"
        for world, mode in [(2, "save"), (2, "load"), (3, "load")]:
            fixture.write_text(
                json.dumps(
                    {
                        "model": "tiny",
                        "state": "model",
                        "engine": engine,
                        "format": fmt,
                        "ranks": world,
                        "layout": "placement" if world == 2 else "fsdp",
                    }
                )
            )
            out = tmp_path / "result.json"
            import socket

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
                    f"--nproc-per-node={world}",
                    "-m",
                    "asb_ckpt.worker",
                    str(fixture),
                    mode,
                    str(checkpoint),
                    str(out),
                ],
                check=True,
                timeout=180,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            count = sum(r["bytes"] for r in json.loads(out.read_text()))
            if mode == "save":
                saved = count
                assert saved > 0
            else:
                assert count == saved
        return checkpoint

    return run
