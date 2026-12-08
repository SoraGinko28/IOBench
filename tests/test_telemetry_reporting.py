from statistics import median

import pytest

from asb_ckpt import runner
from asb_ckpt.cli import main
from asb_ckpt.schemas import SummaryReport, read, write

GIB = 2**30


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    def run(name, engine, with_counters):
        out = tmp_path / name
        suite = tmp_path / f"{name}.json"
        write(
            suite,
            {
                "cases": [
                    {
                        "case_id": name,
                        "ranks": 1,
                        "repeats": 2,
                        "engine": engine,
                        "reshard_targets": [{"ranks": 2}, {"ranks": 2}],
                    }
                ]
            },
        )
        assert (
            main(
                [
                    "plan",
                    "--suite",
                    str(suite),
                    "--target-root",
                    str(tmp_path / "target"),
                    "--output-dir",
                    str(out),
                ]
            )
            == 0
        )
        calls = []

        def launch(case, mode, path, scratch, hosts):
            i = len(calls)
            calls.append(mode)
            index, repeat = i % 4, i // 4
            if mode == "save":
                path.mkdir()
                (path / "shard.distcp").write_bytes(b"x" * 1024)
                (path / ".metadata").write_bytes(b"m" * 128)
            wall = 2.0 + 4 * repeat + index
            rows = []
            for rank in range(case["ranks"]):
                n = 1 + repeat + rank
                rows.append(
                    {
                        "rank": rank,
                        "node": {"hostname": "host", "target_mount": "test"},
                        "node_leader": rank == 0,
                        "bytes": case["logical_bytes"] // case["ranks"],
                        "engine_bytes": n * GIB,
                        "posix_io": {
                            "wchar": 3 * n * GIB,
                            "rchar": 4 * n * GIB,
                            "write_bytes": 5 * n * GIB,
                            "read_bytes": 6 * n * GIB,
                        }
                        if with_counters
                        else None,
                        "block_device": {"device": "nvme0n1", "bytes": n * 7 * GIB}
                        if with_counters and not rank
                        else None,
                        "pss": n * GIB if with_counters else None,
                        "byte_verified": mode != "save",
                        "wall_s": wall - rank / 8,
                        "engine_return_s": wall / 2 + rank / 8,
                        "external_fsync_s": (rank + repeat + 1) / 10
                        if mode == "save"
                        else 0.0,
                        "barrier_s": (index + rank) / 10,
                        "cpu_plan_s": 0.5,
                        "accessor_s": 0.125,
                        "payload_io_s": 0.375,
                        "commit_s": 0.25,
                        "metadata_io_s": 0.0625,
                        "collective_s": 0.03125,
                        "verify_s": n / 10 if mode != "save" else 0.0,
                        "cold": {
                            "files": [],
                            "error": None,
                            "checked_at": "test",
                            "eviction_method": "test",
                            "client_cold_verified": not repeat,
                            "max_resident_percent": 0.2 * repeat,
                            "metadata_max_resident_percent": 2.0 * repeat,
                        },
                    }
                )
            return rows

        monkeypatch.setattr(runner, "launch", launch)
        args = [
            "run",
            "--plan",
            str(out / "plan.json"),
            "--local-work-dir",
            str(tmp_path / "work"),
        ]
        assert main(args) == 0
        return out, args, calls

    return run


def test_flow_summary_resume_and_independent_score(pipeline):
    out, args, calls = pipeline("native", "dcp", True)
    summary = read(out / "summary.json")
    phases = summary["flow_summary"]["native"]
    assert list(phases) == ["save", "load", "reshard_0", "reshard_1"]
    assert all(p["repeats"] == 2 for p in phases.values())
    assert (
        SummaryReport.parse(
            {k: v for k, v in summary.items() if k != "flow_summary"}
        ).flow_summary
        == {}
    )
    p = phases["reshard_0"]
    assert [
        p[k]
        for k in (
            "case_id",
            "operation",
            "ranks",
            "device",
            "engine",
            "format",
            "sink",
            "verification_mode",
        )
    ] == ["native", "reshard", 2, "meta", "dcp", "dcp", "check", "content_verified"]
    assert (
        p["wall_s_min"] == 4
        and p["wall_s_median"] == p["rank_max_s_median"] == 6
        and p["wall_s_max"] == 8
    )
    assert p["rank_p50_s_median"] == 6 - 1 / 16
    assert p["engine_return_s_max_median"] == 3.125 and p["barrier_s_max_median"] == 0.3
    assert phases["save"]["external_fsync_s_max_median"] == pytest.approx(0.15)
    assert p["verify_s_median"] == 0.25 and phases["reshard_1"]["wall_s_median"] == 7
    assert p["stages"] == {
        "cpu_plan_s": 0.5,
        "accessor_s": 0.125,
        "payload_io_s": 0.375,
        "metadata_io_s": 0.0625,
        "commit_s": 0.25,
        "collective_s": 0.03125,
        "unattributed_s": 4.65625,
    }
    assert p["client_overhead_ratio"] == median([0.625 / 4, 0.625 / 8])
    assert p["cold_verified"] is False and phases["save"]["cold_verified"] is None
    assert (
        p["max_resident_percent"] == 0.1
        and p["metadata_max_resident_percent"] == 1
        and p["peak_vm_pss_gib"] == 4
    )
    logical = read(out / "plan.json")["cases"][0]["logical_bytes"]
    assert p["logical_delivery"] == {
        "logical_bytes": logical,
        "delivered_bytes": logical,
        "delivery_ratio": 1,
        "logical_gib_s": median([logical / 4 / GIB, logical / 8 / GIB]),
    }
    assert p["engine_api"] == {
        "bytes": 4 * GIB,
        "format_amplification": 4 * GIB / logical,
        "gib_s": median([3 / 4, 5 / 8]),
    }
    assert p["posix_io"] == {
        "vfs_bytes": 16 * GIB,
        "storage_bytes": 24 * GIB,
        "vfs_gib_s": 2.75,
        "storage_gib_s": 4.125,
    }
    assert p["block_device"] == {
        "device": "nvme0n1",
        "bytes": 10.5 * GIB,
        "gib_s": 1.75,
    }
    assert p["on_disk_footprint"] == {
        "file_count": 2,
        "payload_bytes": 1024,
        "metadata_bytes": 128,
        "total_bytes": 1152,
    }
    assert p["reconciliation"] == {
        "engine_to_logical": 4 * GIB / logical,
        "disk_to_logical": 1152 / logical,
        "device_to_logical": 10.5 * GIB / logical,
        "posix_vfs_to_engine": 4,
    }
    raw = out / "raw" / "native_r0.json"
    saved = raw.read_bytes()
    write(out / "summary.json", summary | {"flow_summary": {}})
    assert main(args + ["--resume"]) == 0
    assert (
        read(out / "summary.json") == summary
        and len(calls) == 8
        and raw.read_bytes() == saved
    )
    (out / "raw" / "native_r1.json").unlink()
    assert main(args + ["--resume"]) == 0 and len(calls) == 12
    resumed = read(out / "summary.json")
    raw_reports = [read(path) for path in (out / "raw").glob("*.json")]
    p = resumed["flow_summary"]["native"]["load"]
    assert p["repeats"] == 2 and p["wall_s_median"] == median(
        r["phases"][1]["wall_s"] for r in raw_reports
    )
    assert p["delete_s_median"] == median(r["delete_s"] for r in raw_reports)
    write(out / "summary.json", resumed | {"flow_summary": {"forged": {}}})
    score_args = ["score", "--run-dir", str(out), "--allow-unverified-cold"]
    assert main(score_args) == 0
    scored = read(out / "scorecard.json")
    assert (
        scored["validity"] == "VALID"
        and scored["flow_summary"] == resumed["flow_summary"]
    )
    altered = read(raw)
    altered["phases"][1]["flow_telemetry"]["posix_io"]["vfs_bytes"] += 1
    write(raw, altered)
    assert (
        main(score_args) == 0 and read(out / "scorecard.json")["validity"] == "INVALID"
    )


def test_markdown_and_engine_comparison(pipeline, capsys):
    a, _, _ = pipeline("native", "dcp", True)
    b, _, _ = pipeline("other", "gdcp", False)
    for out in (a, b):
        assert main(["score", "--run-dir", str(out), "--allow-unverified-cold"]) == 0
    p = read(b / "scorecard.json")["flow_summary"]["other"]["save"]
    logical = p["logical_delivery"]["logical_bytes"] / GIB
    md = (b / "scorecard.md").read_text()
    assert (
        "## Performance & 7-Bucket Stage Breakdown" in md
        and "## Multi-Point Flow Telemetry & Reconciliation" in md
    )
    assert (
        "| verification_mode | content_verified |" in md
        and "| sla_highest_tier | PASS @ tiny / 1 ranks |" in md
    )
    assert (
        "| cpu_plan | payload_io | metadata_io | commit | accessor | collective | unattr |"
        in md
    )
    assert (
        f"| other | save | meta/gdcp/safetensors | 1 | 4 | {p['logical_delivery']['logical_gib_s']:.5g} | 0.5 | 0.375 |"
        in md
    )
    assert (
        f"| other | save | {logical:.5g} | 1.5 | N/A | N/A | {1152 / GIB:.5g} | N/A | {1.5 / logical:.5g} | N/A | N/A | N/A | content_verified |"
        in md
    )
    assert "None" not in md
    capsys.readouterr()
    assert main(["compare", "--run-a", str(a), "--run-b", str(b)]) == 0
    output = capsys.readouterr().out
    assert (
        "## Phase Timing & Flow Reconciliation" in output
        and "native -> other | reshard_1 |" in output
    )
    result = read(b / "compare.json")
    assert (
        result["comparable"]
        and result["cases"]["native -> other"]["S_bw"]["delta_percent"] == 0
    )
    phases = result["phase_deltas"]["native -> other"]
    assert list(phases) == ["save", "load", "reshard_0", "reshard_1"]
    assert set(phases["save"]) == {
        "wall_s",
        "logical_gib_s",
        "engine_api_gib_s",
        "block_device_gib_s",
        "engine_bytes",
        "posix_vfs_bytes",
        "block_device_bytes",
        "client_overhead_ratio",
        "peak_vm_pss_gib",
    }
    assert phases["save"]["engine_bytes"] == {
        "a": 1.5 * GIB,
        "b": 1.5 * GIB,
        "delta_percent": 0,
    }
    assert phases["reshard_0"]["posix_vfs_bytes"] == {
        "a": 16 * GIB,
        "b": None,
        "delta_percent": None,
    }
    assert phases["reshard_1"]["block_device_gib_s"]["b"] is None
