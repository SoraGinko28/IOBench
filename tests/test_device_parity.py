import sys

import pytest
import torch
import torch.distributed as dist

from asb_ckpt import sharding, worker
from asb_ckpt.cli import main
from asb_ckpt.engines.base import apply_pattern, checkpoint_tensors
from asb_ckpt.engines.native_dcp import BLOCK, NativeDCP
from asb_ckpt.models import ModelSpec, estimate_checkpoint
from asb_ckpt.schemas import read, write

FORMATS = [("dcp", "dcp"), ("gdcp", "safetensors"), ("gdcp", "dcp"), ("gdcp", "hf")]


def _parity_worker(rank, world, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / f"store-{world}").as_uri(),
        rank=rank,
        world_size=world,
    )
    try:
        spec = ModelSpec("tiny", num_layers=1)
        estimate = estimate_checkpoint(spec, state="adamw-master")
        step_bytes = 4 * estimate["model_tensor_count"]
        logical = estimate["total_logical_bytes"] + step_bytes
        for engine, fmt in FORMATS:
            for source in ("cpu", "meta"):
                phases = (
                    [("save", source), ("load", "cpu")]
                    if world == 2
                    else [("load", "cpu" if source == "meta" else "meta")]
                )
                if source == "cpu" and world == 3:
                    phases.append(("load", "cpu"))
                for mode, device in phases:
                    case = {
                        "model": "tiny",
                        "overrides": {"num_layers": 1},
                        "ranks": world,
                        "layout": "placement" if world == 2 else "fsdp",
                        "state": "adamw-master",
                        "engine": engine,
                        "format": fmt,
                        "device": device,
                    }
                    out = root / f"{engine}-{fmt}-{source}-{mode}-{device}-{world}.json"
                    worker.work(case, mode, root / f"{engine}-{fmt}-{source}", out)
                    if rank == 0:
                        rows = read(out)
                        assert all(r["byte_verified"] == (mode == "load") for r in rows)
                        assert all(r["device"] == device for r in rows)
                        assert all(
                            (r.get("verify_s", 0) > 0)
                            == (mode == "load" and device == "cpu")
                            for r in rows
                        )
                        assert sum(r["bytes"] for r in rows) == logical + (
                            world - 1
                        ) * step_bytes * (mode == "load")
                        assert sum(r["engine_bytes"] for r in rows) >= logical
                        if engine == "gdcp" and device == "cpu":
                            for r in rows:
                                assert r["accessor_s"] > 0 and r["payload_io_s"] > 0
                                assert (
                                    sum(
                                        r.get(k, 0)
                                        for k in (
                                            "cpu_plan_s",
                                            "collective_s",
                                            "metadata_io_s",
                                            "payload_io_s",
                                            "accessor_s",
                                            "commit_s",
                                        )
                                    )
                                    <= r["wall_s"]
                                )
    finally:
        dist.destroy_process_group()


def test_cpu_reshard_and_cross_device_parity(tmp_path):
    for world in (2, 3):
        torch.multiprocessing.spawn(
            _parity_worker, args=(world, tmp_path), nprocs=world
        )


def test_cli_device_compare(tmp_path):
    hashes = []
    for device in ("cpu", "meta"):
        out = tmp_path / device
        assert (
            main(
                [
                    "plan",
                    "--suite",
                    "standard-v1-L0",
                    "--device",
                    device,
                    "--output-dir",
                    str(out),
                    "--target-root",
                    str(tmp_path / "target"),
                ]
            )
            == 0
        )
        plan = read(out / "plan.json")
        (case,) = plan["cases"]
        assert plan["division"] == "custom" and case["device"] == device
        hashes.append(case["step_hash"])
        assert (
            main(
                [
                    "run",
                    "--plan",
                    str(out / "plan.json"),
                    "--local-work-dir",
                    str(tmp_path / "work"),
                ]
            )
            == 0
        )
        assert main(["score", "--run-dir", str(out), "--allow-unverified-cold"]) == 0
        raw = read(out / "raw" / "tiny_r0.json")
        assert raw["device"] == device and all(
            p["device"] == device for p in raw["phases"]
        )
        assert raw["byte_verified"] and raw["verification_mode"] == "content_verified"
    assert hashes[0] != hashes[1]
    assert (
        main(
            [
                "compare",
                "--run-a",
                str(tmp_path / "cpu"),
                "--run-b",
                str(tmp_path / "meta"),
            ]
        )
        == 0
    )
    result = read(tmp_path / "meta" / "compare.json")
    assert result["comparable"] and result["differences"]["devices"] == [
        ["cpu"],
        ["meta"],
    ]
    phases = result["phase_deltas"]["tiny"]
    assert list(phases) == ["save", "load"]
    for op, metrics in phases.items():
        for side, device in zip("ab", ("cpu", "meta"), strict=True):
            phase = read(tmp_path / device / "scorecard.json")["flow_summary"]["tiny"][
                op
            ]
            assert metrics["wall_s"][side] == phase["wall_s_median"]
            assert metrics["engine_bytes"][side] == phase["engine_api"]["bytes"]


def test_suite_device(tmp_path):
    path = tmp_path / "suite.json"
    args = [
        "plan",
        "--suite",
        str(path),
        "--output-dir",
        str(tmp_path),
        "--target-root",
        str(tmp_path / "target"),
    ]
    for device in ("cpu", "cuda", "mps"):
        write(path, {"cases": [{"case_id": "test", "device": device}]})
        assert main(args) == (1 if device == "mps" else 0)
        if device != "mps":
            assert read(tmp_path / "plan.json")["cases"][0]["device"] == device
    assert main(args + ["--device", "cpu"]) == 0
    assert read(tmp_path / "plan.json")["cases"][0]["device"] == "cpu"


def test_cuda_worker_preflight(monkeypatch, tmp_path):
    case = tmp_path / "case.json"
    write(case, {"device": "cuda"})
    monkeypatch.setattr(
        sys, "argv", ["worker", str(case), "load", "unused", "unused", "--single"]
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="device=cuda requires CUDA"):
        worker.main()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    devices = []
    monkeypatch.setattr(torch.cuda, "set_device", devices.append)
    monkeypatch.setenv("LOCAL_RANK", "11")
    assert worker.process_backend("cuda") == "cpu:gloo,cuda:nccl" and devices == [3]


def test_flat_shards_before_materializing(monkeypatch):
    distribute = sharding.distribute_tensor

    def checked(tensor, *args, **kwargs):
        assert tensor.is_meta and tensor.ndim == 1
        return distribute(tensor, *args, **kwargs)

    monkeypatch.setattr(sharding, "distribute_tensor", checked)
    dist.init_process_group("fake", store=dist.HashStore(), rank=0, world_size=2)
    try:
        model, optim = sharding._build_model(
            ModelSpec("tiny"),
            sharding.resolve_parallel_spec("placement", 2),
            "cpu",
            "flat",
        )
        for param in model.parameters():
            slot = optim.state[param]["momentum_buffer"]
            shard = slot.to_local()
            assert slot.numel() == param.numel()
            assert shard.device.type == "cpu" and shard.numel() * 2 == slot.numel()
            assert shard.untyped_storage().nbytes() == shard.nbytes
    finally:
        dist.destroy_process_group()


def test_large_stock_record_to_meta(tmp_path):
    model = torch.nn.Linear(1025, 1025, bias=False)
    assert model.weight.nbytes > BLOCK
    tensors = checkpoint_tensors(model, None, "dcp")
    apply_pattern(tensors, verify=False)
    native = NativeDCP()
    native.transfer("save", tmp_path, model, None, "dcp")
    meta = torch.nn.Linear(1025, 1025, bias=False, device="meta")
    assert native.transfer("load", tmp_path, meta, None, "dcp")["byte_verified"]
    model.weight.detach().view(torch.uint8)[-1, -1] ^= 1
    with pytest.raises(ValueError, match="byte mismatch in model.weight"):
        apply_pattern(tensors, verify=True)
