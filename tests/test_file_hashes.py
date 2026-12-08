import hashlib

import pytest

from asb_ckpt.cli import main
from asb_ckpt.file_hashes import case_evidence, hash_checkpoint
from asb_ckpt.schemas import read, write


def test_hash_manifest(tmp_path):
    root = tmp_path / "checkpoint"
    (root / "a").mkdir(parents=True)
    contents = {
        "a.distcp": b"x" * (8 * 2**20) + b"y",
        "a/.metadata": b"",
        "a/é.safetensors": bytes(range(256)),
    }
    for name, data in contents.items():
        (root / name).write_bytes(data)
    (root / "alias.distcp").symlink_to(root / "a.distcp")
    hashes = hash_checkpoint(root)
    assert hashes["algorithm"] == "sha256" and hashes["elapsed_s"] >= 0
    assert hashes["file_count"] == 3 and hashes["metadata_file_count"] == 1
    assert hashes["payload_file_count"] == 2
    assert (
        hashes["total_bytes"]
        == hashes["payload_bytes"]
        == sum(map(len, contents.values()))
    )
    lines = []
    payload_lines = []
    for (name, data), entry in zip(
        sorted(contents.items()), hashes["files"], strict=True
    ):
        sha = hashlib.sha256(data).hexdigest()
        payload = not name.endswith(".metadata")
        assert entry == {
            "path": name,
            "kind": "payload" if payload else "metadata",
            "size": len(data),
            "sha256": sha,
        }
        line = f"{name}\0{len(data)}\0{sha}\n".encode()
        lines.append(line)
        if payload:
            payload_lines.append(line)
    assert hashes["all_tree_sha256"] == hashlib.sha256(b"".join(lines)).hexdigest()
    assert (
        hashes["payload_tree_sha256"]
        == hashlib.sha256(b"".join(payload_lines)).hexdigest()
    )


@pytest.fixture(
    scope="module",
    params=[("dcp", "dcp"), ("gdcp", "safetensors"), ("gdcp", "dcp"), ("gdcp", "hf")],
)
def device_runs(request, tmp_path_factory):
    engine, fmt = request.param
    root = tmp_path_factory.mktemp(f"{engine}-{fmt}")
    suite = root / "suite.json"
    write(
        suite,
        {
            "cases": [
                {
                    "case_id": "tiny",
                    "engine": engine,
                    "format": fmt,
                    "reshard_targets": [{"ranks": 1}],
                    "state": "adamw-master",
                    "overrides": {"num_layers": 1},
                    "sink": "ring",
                }
            ]
        },
    )
    for source, verify in [("meta", "cpu"), ("cpu", "meta")]:
        out = root / source
        assert (
            main(
                [
                    "plan",
                    "--suite",
                    str(suite),
                    "--target-root",
                    str(root / "target"),
                    "--output-dir",
                    str(out),
                    "--device",
                    source,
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
                    str(root / "work"),
                    "--record-file-hashes",
                    "--cross-verify-device",
                    verify,
                ]
            )
            == 0
        )
        assert main(["score", "--run-dir", str(out), "--allow-unverified-cold"]) == 0
    return engine, root


def test_cross_device_checks_and_comparison(device_runs, capsys):
    engine, root = device_runs
    for source, verify in [("meta", "cpu"), ("cpu", "meta")]:
        out = root / source
        raw = read(out / "raw/tiny_r0.json")
        logical = read(out / "plan.json")["cases"][0]["logical_bytes"]
        check = raw["cross_device_verify"]
        assert check["source_device"] == source and check["verify_device"] == verify
        assert (
            check["byte_verified"] is True
            and check["moved_bytes"] >= logical == check["logical_bytes"]
        )
        assert check["wall_s"] > 0 and check["verify_s"] >= 0
        assert raw["verification_mode"] == "performance_only"
        assert [p["operation"] for p in raw["phases"]] == ["save", "load", "reshard"]
        assert all(p["device"] == source for p in raw["phases"])
        assert raw["file_hashes"]["payload_file_count"] > 0
        assert raw["file_hashes"]["total_bytes"] == raw["checkpoint_bytes"]
        for name in ("summary", "scorecard"):
            report = read(out / f"{name}.json")
            assert report["file_hashes"]["tiny"] == raw["file_hashes"]
            assert report["cross_device_verify"]["tiny"] == check
            assert list(report["flow_summary"]["tiny"]) == ["save", "load", "reshard_0"]
        assert report["validity"] == "VALID"
        md = (out / "scorecard.md").read_text()
        assert (
            "## On-Disk File Hashes" in md and "## Cross-Device Load Verification" in md
        )
    assert (
        main(["compare", "--run-a", str(root / "meta"), "--run-b", str(root / "cpu")])
        == 0
    )
    assert "## On-Disk File Hash Comparison" in capsys.readouterr().out
    comparison = read(root / "cpu/compare.json")["file_hash_comparison"]["tiny"]
    if engine == "gdcp":
        assert comparison["payload_tree_match"] is True
        assert comparison["mismatched_payload_files"] == []
        assert (
            comparison["payload_files_matched"] == comparison["payload_files_total"] > 0
        )
    assert comparison["a_cross_device_verify"]["verify_device"] == "cpu"
    assert comparison["b_cross_device_verify"]["verify_device"] == "meta"


def test_one_byte_difference_and_raw_fallback(tmp_path, capsys):
    data = tmp_path / "checkpoint"
    data.mkdir()
    payload = data / "model.distcp"
    payload.write_bytes(b"abc")
    (data / "retired.json").write_bytes(b"1")
    args = ["compare"]
    for side in ("a", "b"):
        out = tmp_path / side
        args.extend([f"--run-{side}", str(out)])
        if side == "b":
            with payload.open("r+b") as f:
                f.seek(1)
                f.write(b"X")
            (data / "retired.json").rename(data / "new.json")
        case = {
            "case_id": side,
            "model": "tiny",
            "ranks": 1,
            "state": "model",
            "reshard_targets": [],
        }
        write(out / "plan.json", {"cases": [case], "division": "custom"})
        write(out / "system_profile.json", {"nodes": [], "software": {}})
        card = {"cases": {side: {}}, "metrics": {}, "validity": "VALID"}
        hashes = hash_checkpoint(data)
        if side == "a":
            card["file_hashes"] = {side: hashes}
        else:
            write(out / "raw/b_r0.json", {"file_hashes": hashes})
        write(out / "scorecard.json", card)
    assert main(args) == 0
    assert "## On-Disk File Hash Comparison" in capsys.readouterr().out
    h = read(tmp_path / "b/compare.json")["file_hash_comparison"]["a -> b"]
    assert h["payload_tree_match"] is False and h["all_tree_match"] is False
    assert h["payload_files_total"] == 1 and h["metadata_files_total"] == 2
    assert h["payload_files_matched"] == h["metadata_files_matched"] == 0
    assert h["mismatched_payload_files"] == ["model.distcp"]
    assert h["mismatched_metadata_files"] == ["new.json", "retired.json"]
    assert h["a_cross_device_verify"] is h["b_cross_device_verify"] is None


def test_repeat_consistency(tmp_path):
    manifest = hash_checkpoint(tmp_path)
    first = {"file_hashes": manifest}
    last = {"file_hashes": manifest | {"elapsed_s": 5}}
    case = {"repeats": 2}
    assert case_evidence(case, [first, last])["file_hashes"] == last["file_hashes"] | {
        "repeats_consistent": True
    }
    (tmp_path / ".metadata").write_bytes(b"x")
    last["file_hashes"] = hash_checkpoint(tmp_path)
    assert (
        case_evidence(case, [first, last])["file_hashes"]["repeats_consistent"] is False
    )
    assert case_evidence(case, [{}, last])["file_hashes"]["repeats_consistent"] is False


def test_score_without_optional_evidence_and_failed_checks(tmp_path, capsys):
    import shutil

    # Start with a legacy run to independently check score and phase invariance.
    out = tmp_path / "old"
    assert (
        main(
            [
                "plan",
                "--suite",
                "standard-v1-L0",
                "--target-root",
                str(tmp_path / "target"),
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
    summary = read(out / "summary.json")
    for key in ("file_hashes", "cross_device_verify"):
        summary.pop(key, None)
    write(out / "summary.json", summary)

    def score(root):
        assert main(["score", "--run-dir", str(root), "--allow-unverified-cold"]) == 0
        return read(root / "scorecard.json")

    original = score(out)
    assert original["validity"] == "VALID"
    del original["file_hashes"], original["cross_device_verify"]
    write(out / "scorecard.json", original)
    new = tmp_path / "new"
    shutil.copytree(out, new)
    path = new / "raw/tiny_r0.json"
    raw = read(path)
    assert "file_hashes" not in raw and "cross_device_verify" not in raw
    logical = read(out / "plan.json")["cases"][0]["logical_bytes"]
    for verified, moved in [(True, logical), (False, logical), (True, logical - 1)]:
        raw["cross_device_verify"] = {
            "source_device": "meta",
            "verify_device": "cpu",
            "byte_verified": verified,
            "moved_bytes": moved,
            "logical_bytes": logical,
            "wall_s": 1e6,
            "verify_s": 1e5,
        }
        write(path, raw)
        card = score(new)
        assert card["gates"]["byte_correctness"] is (verified and moved >= logical)
        assert card["flow_summary"] == original["flow_summary"]
        if card["gates"]["byte_correctness"]:
            assert card["metrics"] == original["metrics"]
            assert main(["compare", "--run-a", str(out), "--run-b", str(new)]) == 0
            assert "## On-Disk File Hash Comparison" not in capsys.readouterr().out
            assert read(new / "compare.json")["file_hash_comparison"] == {}
