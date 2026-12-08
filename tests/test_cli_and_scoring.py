from asb_ckpt.cli import main
from asb_ckpt.schemas import read, write


def test_pipeline(tmp_path, capsys):
    out = tmp_path / "report"
    target = tmp_path / "target"
    assert (
        main(
            [
                "plan",
                "--suite",
                "standard-v1-L0",
                "--output-dir",
                str(out),
                "--target-root",
                str(target),
            ]
        )
        == 0
    )
    args = [
        "run",
        "--plan",
        str(out / "plan.json"),
        "--local-work-dir",
        str(tmp_path / "work"),
    ]
    assert main(args) == 0
    assert main(args + ["--resume"]) == 0
    assert not list(target.iterdir())
    assert main(["score", "--run-dir", str(out), "--allow-unverified-cold"]) == 0
    sc = read(out / "scorecard.json")
    assert sc["validity"] == "VALID" and sc["verification_mode"] == "content_verified"
    assert main(["compare", "--run-a", str(out), "--run-b", str(out)]) == 0
    assert read(out / "compare.json")["comparable"]
    raw = next((out / "raw").glob("*.json"))
    r = read(raw)
    assert (
        r["verification_mode"]
        == r["phases"][1]["verification_mode"]
        == "content_verified"
    )
    for p in r["phases"]:
        assert len(p["per_rank"]) == p["ranks"]
        assert (
            p["flow_telemetry"]["on_disk_footprint"]["total_bytes"]
            == r["checkpoint_bytes"]
        )
        assert p["flow_telemetry"]["reconciliation"]["disk_to_logical"] > 0
    assert r["cold_evidence"]["checked_at"] and r["cold_evidence"]["files"]
    r["step_hash"] = "bad"
    write(raw, r)
    assert main(args + ["--resume"]) == 1
    assert main(["score", "--run-dir", str(out)]) == 0
    assert read(out / "scorecard.json")["validity"] == "INVALID"
    capsys.readouterr()
    assert (
        main(
            [
                "probe-rate",
                "--size-mib",
                "5",
                "--workers",
                "2",
                "--sink-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    import json
    import os

    probe = json.loads(capsys.readouterr().out)
    assert len(set(probe["worker_pids"]) - {os.getpid()}) == 2
    rates = probe["rates_gib_s"]
    assert set(rates) == {
        "prng_generate",
        "prng_verify",
        "devnull_emit",
        "file_write_durable",
        "file_read_warm",
        "file_read_cold",
    }
    assert all(v > 0 for k, v in rates.items() if k != "file_read_cold")
    assert (rates["file_read_cold"] is not None) == probe["cold_verified"]
    assert not probe["cold_verified"] or probe["max_resident_percent"] <= 0.1


def test_compare_workload_identity(tmp_path):
    from types import SimpleNamespace

    from asb_ckpt.comparator import compare

    a, b = tmp_path / "a", tmp_path / "b"
    args = SimpleNamespace(run_a=a, run_b=b, output=None)
    case = {
        "model": "tiny",
        "overrides": {},
        "state": "model",
        "layout": "fsdp",
        "ranks": 2,
        "reshard_targets": [],
        "sink": "check",
    }
    left = [
        dict(case, case_id="same", ranks=1),
        dict(case, case_id="native", engine="dcp", format="dcp"),
    ]
    right = [left[0], dict(case, case_id="other", engine="gdcp", format="hf")]

    def record(path, cases):
        write(path / "plan.json", {"cases": cases, "division": "custom"})
        write(
            path / "system_profile.json",
            {"software": {}, "nodes": [{"target_mount": str(path)}]},
        )
        write(
            path / "scorecard.json",
            {
                "validity": "VALID",
                "metrics": {},
                "cases": {c["case_id"]: {"S_bw": 2} for c in cases},
            },
        )

    record(a, left)
    record(b, right)
    result = compare(args)
    assert result["comparable"] and set(result["cases"]) == {"same", "native -> other"}
    record(b, [dict(c, device="cuda") for c in left])
    plan = read(a / "plan.json")
    write(a / "plan.json", {**plan, "division": "standard"})
    result = compare(args)
    assert result["comparable"]
    assert result["differences"]["devices"] == [["meta"], ["cuda"]]
    record(a, left)
    for key, val in {
        "model": "7b",
        "overrides": {"num_layers": 3},
        "state": "sgd",
        "layout": "placement",
        "ranks": 8,
        "reshard_targets": [{"ranks": 4}],
        "sink": "ring",
        "tp": 2,
    }.items():
        record(b, [left[0], dict(left[1], **{key: val})])
        result = compare(args)
        assert not result["comparable"] and result["differences"]["workloads"]
    record(b, right[:1])
    assert not compare(args)["comparable"]
    record(b, right)
    score = read(b / "scorecard.json")
    del score["cases"]["other"]
    write(b / "scorecard.json", score)
    assert compare(args)["differences"]["scorecard_cases"] == {"b": ["other"]}
