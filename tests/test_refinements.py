from unittest.mock import MagicMock, patch

import pytest

from asb_ckpt.cli import main
from asb_ckpt.doctor import load_hosts
from asb_ckpt.runner import launch
from asb_ckpt.schemas import read, write
from asb_ckpt.telemetry import ExclusiveTimer


def test_exclusive_timer_no_double_counting(monkeypatch):
    clock = iter([0, 2, 5, 7, 11, 13, 17, 19, 23, 29])
    monkeypatch.setattr("asb_ckpt.telemetry.perf_counter", lambda: next(clock))
    timer = ExclusiveTimer()
    with timer.track("plan"), timer.track("accessor"):
        with timer.pause(), timer.track("io"):
            pass
        with timer.pause():
            pass
    assert timer.totals == {"plan": 14, "accessor": 11, "io": 4}
    assert sum(timer.totals.values()) == 29


@pytest.mark.parametrize("engine_name,fmt", [("dcp", "dcp"), ("gdcp", "safetensors")])
def test_sink_ring_and_gdcp_cpu_plan(tmp_path, engine_name, fmt):
    suite_path = tmp_path / "suite.json"
    write(
        suite_path,
        {
            "schema_version": "1.0",
            "cases": [
                {
                    "case_id": f"ring-{engine_name}",
                    "model": "tiny",
                    "engine": engine_name,
                    "format": fmt,
                    "ranks": 1,
                    "state": "model",
                    "repeats": 1,
                    "reshard_targets": [],
                }
            ],
        },
    )
    out = tmp_path / f"out-{engine_name}"
    target = tmp_path / f"target-{engine_name}"
    assert (
        main(
            [
                "plan",
                "--suite",
                str(suite_path),
                "--target-root",
                str(target),
                "--output-dir",
                str(out),
                "--sink",
                "ring",
            ]
        )
        == 0
    )
    plan_doc = read(out / "plan.json")
    assert plan_doc["division"] == "custom"
    assert plan_doc["cases"][0]["sink"] == "ring"

    assert (
        main(
            [
                "run",
                "--plan",
                str(out / "plan.json"),
                "--local-work-dir",
                str(tmp_path / f"work-{engine_name}"),
            ]
        )
        == 0
    )
    raw = read(out / "raw" / f"ring-{engine_name}_r0.json")
    assert raw["byte_verified"] is False
    assert raw["verification_mode"] == "performance_only"
    save_phase, load_phase = raw["phases"]
    assert save_phase["byte_verified"] is False
    assert load_phase["byte_verified"] is False
    assert load_phase["moved_bytes"] >= plan_doc["cases"][0]["logical_bytes"]
    if engine_name == "dcp":
        assert load_phase["stages"]["accessor_s"] == 0.0
    else:
        assert save_phase["stages"]["cpu_plan_s"] > 0.0
        assert load_phase["stages"]["cpu_plan_s"] > 0.0
        assert save_phase["stages"]["unattributed_s"] >= -1e-6
        assert load_phase["stages"]["unattributed_s"] >= -1e-6

    assert main(["score", "--run-dir", str(out), "--allow-unverified-cold"]) == 0
    sc = read(out / "scorecard.json")
    assert sc["validity"] == "VALID"
    assert sc["verification_mode"] == "performance_only"
    assert sc["sla_highest_tier"] == "PASS @ tiny / 1 ranks"
    assert sc["metrics"]["L_SLA"] == "PASS @ tiny / 1 ranks"
    assert any("Ring sink" in w for w in sc["warnings"])


@pytest.mark.parametrize("mode,span", [("save", 7), ("load", 4), ("reshard", 4)])
def test_phase_reconciles_without_using_waiting_rank(mode, span):
    from asb_ckpt.runner import phase

    rows = [
        {
            "rank": i,
            "wall_s": wall,
            "payload_io_s": io,
            "commit_s": commit,
            "bytes": 128,
            "engine_return_s": io,
            "external_fsync_s": commit,
            "barrier_s": 0,
            "engine_bytes": 150,
            "node": {"hostname": "host"},
            "node_leader": i == 0,
            "block_device": {"device": "nvme0n1p1", "bytes": 512} if i == 0 else None,
            "posix_io": {
                "wchar": 190,
                "rchar": 160,
                "read_bytes": 50,
                "write_bytes": 75,
            },
        }
        for i, (wall, io, commit) in enumerate([(10, 0.01, 0), (8, 4, 3)])
    ]
    footprint = {
        "total_bytes": 400,
        "payload_bytes": 360,
        "metadata_bytes": 40,
        "file_count": 3,
    }
    result = phase(mode, rows, 256, footprint)
    assert result["storage_payload_gib_s"] == 256 / span / 2**30
    assert {r["rank"] for r in result["per_rank"]} == {0, 1}
    for r in result["per_rank"]:
        assert {
            "rank",
            "hostname",
            "wall_s",
            "engine_return_s",
            "external_fsync_s",
            "barrier_s",
            "stages",
            "bytes",
            "engine_bytes",
            "posix_io",
        } <= r.keys()
        assert len(r["stages"]) == 7 and sum(r["stages"].values()) == r["wall_s"]
    flow = result["flow_telemetry"]
    assert flow["logical_delivery"] == {
        "logical_bytes": 256,
        "delivered_bytes": 256,
        "delivery_ratio": 1,
        "logical_gib_s": 256 / 10 / 2**30,
    }
    assert flow["engine_api"]["format_amplification"] == 300 / 256
    vfs = 380 if mode == "save" else 320
    assert flow["posix_io"]["vfs_bytes"] == vfs
    assert flow["posix_io"]["storage_bytes"] == (150 if mode == "save" else 100)
    assert flow["on_disk_footprint"] == footprint
    assert flow["block_device"] == {
        "device": "nvme0n1p1",
        "bytes": 512,
        "gib_s": 512 / 10 / 2**30,
    }
    assert flow["reconciliation"] == {
        "engine_to_logical": 300 / 256,
        "posix_vfs_to_engine": vfs / 300,
        "disk_to_logical": 400 / 256,
        "device_to_logical": 2,
    }
    rows[0].update(block_device=None, posix_io=None)
    flow = phase(mode, rows, 256, footprint)["flow_telemetry"]
    assert flow["block_device"] is flow["posix_io"] is None
    assert (
        flow["reconciliation"]["device_to_logical"]
        is flow["reconciliation"]["posix_vfs_to_engine"]
        is None
    )


def test_hosts_config_schema_and_launch_limits(tmp_path):
    hosts_file = tmp_path / "hosts.json"
    write(
        hosts_file,
        {
            "schema_version": "1.0",
            "master_addr": "192.0.2.11",
            "rdzv_port_range": {"min": 29500, "max": 29600},
            "nodes": [
                {
                    "hostname": "storage-client-01",
                    "ip": "192.0.2.11",
                    "ifname": "eth1",
                    "max_local_ranks": 4,
                    "local_work_dir": "/var/tmp/asb-ckpt",
                },
                {
                    "hostname": "storage-client-02",
                    "ip": "192.0.2.12",
                    "ifname": "eth1",
                    "max_local_ranks": 4,
                    "local_work_dir": "/var/tmp/asb-ckpt",
                },
            ],
        },
    )
    cfg = load_hosts(str(hosts_file))
    assert cfg["master_addr"] == "192.0.2.11"
    assert len(cfg["nodes"]) == 2

    # Legacy comma-separated list still works
    legacy = load_hosts("node-a,node-b")
    assert legacy["master_addr"] == "node-a"
    assert [n["hostname"] for n in legacy["nodes"]] == ["node-a", "node-b"]

    # Exceeding max_local_ranks is rejected before spawning SSH
    with pytest.raises(ValueError, match="max_local_ranks"):
        launch(
            {"ranks": 10},
            "save",
            tmp_path / "ckpt",
            tmp_path,
            hosts_cfg=cfg,
        )

    # Valid rank count invokes ssh with GLOO_SOCKET_IFNAME, master_addr, and rdzv port
    spawned = []

    def fake_popen(cmd, *, stdout):
        assert stdout == 2
        spawned.append(cmd)
        write(tmp_path / "ranks.json", [{"ok": True}])
        proc = MagicMock()
        proc.wait.return_value = 0
        proc.poll.return_value = 0
        return proc

    with patch("asb_ckpt.runner.subprocess.Popen", side_effect=fake_popen):
        res = launch(
            {"ranks": 4},
            "save",
            tmp_path / "ckpt",
            tmp_path,
            hosts_cfg=cfg,
        )
    assert res == [{"ok": True}]
    assert len(spawned) == 2
    assert spawned[0][:3] == ["ssh", "-oBatchMode=yes", "192.0.2.11"]
    assert "GLOO_SOCKET_IFNAME=eth1" in spawned[0][3]
    assert "--master-addr=192.0.2.11" in spawned[0][3]
    assert "--master-port=29500" in spawned[0][3]
    assert "--nproc-per-node=2" in spawned[0][3]

    # Invalid port range rejected
    bad_hosts = tmp_path / "bad_hosts.json"
    write(
        bad_hosts,
        {
            "schema_version": "1.0",
            "master_addr": "192.0.2.11",
            "rdzv_port_range": {"min": 30000, "max": 29000},
            "nodes": cfg["nodes"],
        },
    )
    with pytest.raises(ValueError, match="rdzv_port_range"):
        load_hosts(str(bad_hosts))


def test_external_durability_distributes_files_before_directory_sync(
    tmp_path, monkeypatch
):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from asb_ckpt import worker

    path = tmp_path / "ckpt"
    (path / "model").mkdir(parents=True)
    files = [
        path / ".metadata",
        path / "model" / "a.distcp",
        path / "model" / "b.distcp",
    ]
    for file in files:
        file.touch()
    monkeypatch.setattr(worker, "_build_model", lambda *args: (None, None))
    monkeypatch.setattr(worker, "pss_sampler", lambda: nullcontext([]))
    monkeypatch.setattr(worker, "node", lambda _: {"hostname": "host"})
    monkeypatch.setattr(worker, "block_device_stat", lambda _: None)
    monkeypatch.setattr(worker, "write", lambda *args: None)
    monkeypatch.setattr(worker.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(worker.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(
        worker.dist, "all_gather_object", lambda _, row: results.append(row)
    )
    monkeypatch.setattr(worker.dist, "barrier", lambda: events.append("barrier"))

    def transfer(*args, **kwargs):
        events.append("engine")
        return {}

    def proc_io():
        events.append("proc_io")
        return dict.fromkeys(
            ("rchar", "wchar", "read_bytes", "write_bytes"), len(events)
        )

    monkeypatch.setattr(worker, "proc_io", proc_io)
    monkeypatch.setattr(worker, "engine", lambda _: SimpleNamespace(transfer=transfer))
    monkeypatch.setattr(worker, "sync_files", lambda files: events.append(files))
    monkeypatch.setattr(worker, "sync_directories", lambda _: events.append("dirs"))
    results = []
    for rank in (0, 1):
        events = []
        worker.work(
            {
                "model": "tiny",
                "ranks": 2,
                "state": "model",
                "engine": "dcp",
                "format": "dcp",
            },
            "save",
            path,
            None,
        )
        assert events == [
            "barrier",
            "barrier",
            "proc_io",
            "engine",
            "barrier",
            files[rank::2],
            "barrier",
            *(["dirs"] if rank == 0 else []),
            "proc_io",
            "barrier",
        ]
    assert all(
        r["posix_io"]["write_bytes"] > 0 and r["wall_s"] >= r["external_fsync_s"] > 0
        for r in results
    )


def test_probe_uses_distinct_global_offsets(monkeypatch):
    from threading import Barrier

    from asb_ckpt import telemetry

    calls = []
    fill = telemetry.fill_prng

    def record(buf, key, pos=0):
        calls.append((pos, len(buf)))
        fill(buf, key, pos)

    monkeypatch.setattr(telemetry, "fill_prng", record)
    monkeypatch.setattr(telemetry, "_aligned", Barrier(1), raising=False)
    telemetry._probe_worker(0, 5 << 20, None)
    assert calls[-4:] == [(0, 4 << 20), (4 << 20, 1 << 20)] * 2


def test_block_device_partition_counters(tmp_path, monkeypatch):
    from pathlib import Path

    from asb_ckpt import cache_control

    monkeypatch.setattr(cache_control.sys, "platform", "linux")
    stat = Path("/sys/class/block/nvme0n1p2/stat")
    mounts = "server:/ / nfs ro 0 0\n/dev/nvme0n1p2 /data\\040volume ext4 rw 0 0\n"

    def read(path):
        return {Path("/proc/mounts"): mounts, stat: "1 2 30 4 5 6 70 8 9 10 11"}[path]

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(Path, "is_file", lambda path: path == stat)
    assert cache_control.block_device_io_bytes("/data volume/ckpt") == (
        30 * 512,
        70 * 512,
    )
    assert cache_control.block_device_io_bytes("/data volume2/ckpt") is None
    monkeypatch.setattr(cache_control.sys, "platform", "darwin")
    assert cache_control.block_device_io_bytes("/data volume/ckpt") is None


def test_cold_inventory_and_node_reconciliation(tmp_path, monkeypatch):
    from asb_ckpt import cache_control
    from asb_ckpt.runner import cold_evidence

    for name in ("a.distcp", "b.safetensors", ".metadata"):
        (tmp_path / name).write_bytes(b"x" * 100)
    monkeypatch.setattr(
        cache_control,
        "advise_evict_checkpoint",
        lambda _: {"method": "POSIX_FADV_DONTNEED"},
    )

    def residency(_):
        return {
            "files": [
                {
                    "path": p.name,
                    "size": 100,
                    "resident_bytes": res,
                    "resident_percent": res,
                    "data_file": p.suffix in cache_control.DATA_SUFFIXES,
                }
                for p, res in zip(sorted(tmp_path.iterdir()), [100, 0, payload])
            ]
        }

    monkeypatch.setattr(cache_control, "checkpoint_residency", residency)
    payload = 0.1
    a = cache_control.cold(tmp_path)
    payload = 1
    b = cache_control.cold(tmp_path)
    assert a["client_cold_verified"] and not b["client_cold_verified"]
    rows = [
        {"node_leader": True, "node": {"hostname": h}, "cold": s}
        for h, s in zip("ab", [a, b])
    ]
    cold = cold_evidence(rows)
    assert not cold["client_cold_verified"] and len(cold["files"]) == 6
    assert (
        cold["max_resident_percent"] == 1
        and cold["metadata_max_resident_percent"] == 100
    )
    assert cold["checked_at"] and cold["eviction_method"] == "POSIX_FADV_DONTNEED"
    with patch.object(
        cache_control, "checkpoint_residency", side_effect=RuntimeError("missing row")
    ):
        failed = cache_control.cold(tmp_path)
    assert not failed["client_cold_verified"] and "missing row" in failed["error"]
    assert len(failed["files"]) == 3 and all(
        f["resident_bytes"] is None for f in failed["files"]
    )


def test_sla_policy_appendix_b_tiers_and_check_gate(tmp_path):
    out = tmp_path / "report"
    target = tmp_path / "target"
    assert (
        main(
            [
                "plan",
                "--suite",
                "standard-v1-L0",
                "--target-root",
                str(target),
                "--output-dir",
                str(out),
            ]
        )
        == 0
    )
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

    # Custom Appendix B SLA policy: first tier passes, second tier has tighter cap and fails
    sla_path = tmp_path / "sla.json"
    write(
        sla_path,
        {
            "schema_version": "1.0",
            "tiers": [
                {
                    "tier": "tiny / 1 ranks",
                    "max_save_s": 60.0,
                    "max_cold_load_s": 60.0,
                    "max_reshard_s": 60.0,
                    "max_delete_s": 30.0,
                },
                {
                    "tier": "70B / 64 ranks",
                    "max_save_s": 120.0,
                    "max_cold_load_s": 120.0,
                    "max_reshard_s": 180.0,
                    "max_delete_s": 30.0,
                },
            ],
        },
    )
    assert (
        main(
            [
                "score",
                "--run-dir",
                str(out),
                "--sla-config",
                str(sla_path),
                "--allow-unverified-cold",
            ]
        )
        == 0
    )
    sc = read(out / "scorecard.json")
    assert sc["validity"] == "VALID"
    assert sc["sla_highest_tier"] == "PASS @ tiny / 1 ranks"

    # Impossible cap -> sla_highest_tier is None
    tight_sla = tmp_path / "tight_sla.json"
    write(
        tight_sla,
        {
            "schema_version": "1.0",
            "tiers": [
                {
                    "tier": "tiny / 1 ranks",
                    "max_save_s": 1e-9,
                    "max_cold_load_s": 1e-9,
                    "max_reshard_s": 1e-9,
                    "max_delete_s": 1e-9,
                }
            ],
        },
    )
    assert (
        main(
            [
                "score",
                "--run-dir",
                str(out),
                "--sla-config",
                str(tight_sla),
                "--allow-unverified-cold",
            ]
        )
        == 0
    )
    assert read(out / "scorecard.json")["sla_highest_tier"] is None

    # Legacy dict SLA policy remains supported
    legacy_sla = tmp_path / "legacy_sla.json"
    write(legacy_sla, {"schema_version": "1.0", "tiers": {"bronze": 0.0, "gold": 1e9}})
    assert (
        main(
            [
                "score",
                "--run-dir",
                str(out),
                "--sla-config",
                str(legacy_sla),
                "--allow-unverified-cold",
            ]
        )
        == 0
    )
    assert read(out / "scorecard.json")["sla_highest_tier"] == "bronze"

    # Tampering byte_verified=False on a sink=check raw report triggers INVALID
    raw_path = out / "raw" / "tiny_r0.json"
    raw_doc = read(raw_path)
    original = read(raw_path)
    for timing in (raw_doc["phases"][0], raw_doc["phases"][1]["per_rank"][0]):
        stages = timing["stages"]
        old = stages["unattributed_s"]
        stages["unattributed_s"] = -0.01
        stages["payload_io_s"] += old + 0.01
        write(raw_path, raw_doc)
        assert main(["score", "--run-dir", str(out), "--allow-unverified-cold"]) == 0
        assert read(out / "scorecard.json")["gates"]["run_continuity"] is False
        stages["unattributed_s"] = old
        stages["payload_io_s"] -= old + 0.01
    raw_doc = original
    raw_doc["byte_verified"] = False
    write(raw_path, raw_doc)
    assert main(["score", "--run-dir", str(out), "--allow-unverified-cold"]) == 0
    tampered = read(out / "scorecard.json")
    assert tampered["validity"] == "INVALID"
    assert tampered["gates"]["byte_correctness"] is False


@pytest.mark.parametrize(
    "preset,expected_params_b,min_tensors",
    [
        ("deepseek-v2-lite", 15.7, 5_000),
        ("qwen3-30b-a3b", 30.5, 18_000),
    ],
)
def test_opensource_moe_presets(preset, expected_params_b, min_tensors):
    import torch

    from asb_ckpt.model_builder import model_from_config
    from asb_ckpt.models import ModelSpec, estimate_checkpoint, load_model_config

    est = estimate_checkpoint(
        ModelSpec(preset), state="adamw-master", world_size=8, checkpoint_format="dcp"
    )
    assert abs(est["parameter_count"] / 1e9 - expected_params_b) < 0.3
    assert est["model_tensor_count"] >= min_tensors

    # Scaled-down override verifies exact parameter tree parity with estimator
    small_spec = ModelSpec(preset, num_layers=2, num_experts=4)
    small_est = estimate_checkpoint(small_spec, state="model", world_size=2)
    cfg = load_model_config(small_spec)
    with torch.device("meta"):
        model = model_from_config(cfg, torch.bfloat16)
    built_params = sum(p.numel() for p in model.parameters())
    built_tensors = sum(1 for _ in model.named_parameters())
    assert built_params == small_est["parameter_count"]
    assert built_tensors == small_est["model_tensor_count"]
