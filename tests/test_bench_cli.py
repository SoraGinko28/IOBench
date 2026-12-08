import json
import tempfile

import pytest

from asb_ckpt.cli import main
from asb_ckpt.schemas import read


@pytest.mark.parametrize("engine", ["dcp", "gdcp"])
def test_bench_and_resume(tmp_path, engine, monkeypatch, capsys):
    if engine == "gdcp":
        pytest.importorskip("gdcp")
    target = tmp_path / "target"
    out = tmp_path / "report"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    args = [
        "bench",
        "--target-root",
        str(target),
        "--output-dir",
        str(out),
        "--record-file-hashes",
        "--allow-unverified-cold",
    ]
    if engine == "gdcp":
        args += ["--engine", engine, "--skip-doctor", "--local-work-dir", str(scratch)]
    else:
        args += ["--allow-same-fs"]
    assert main(args) == 0
    output = capsys.readouterr()
    card = read(out / "scorecard.json")
    assert json.loads(output.out) == card
    assert card["validity"] == "VALID"
    assert card["verification_mode"] == "content_verified"
    assert card["file_hashes"]["tiny"]["payload_file_count"] > 0
    for key in ("S_bw", "S_total", "VALID", "scorecard.json", "scorecard.md"):
        assert key in output.err
    assert (out / "scorecard.md").is_file()
    assert read(out / "system_profile.json")["software"]["engine"] == [engine]
    assert (out / "doctor.json").exists() == (engine == "dcp")
    assert not list(scratch.glob("asb-work-*"))
    assert not list(target.iterdir())
    (raw,) = (out / "raw").glob("*.json")
    original = raw.stat().st_mtime_ns
    assert main(args + ["--resume"]) == 0
    assert raw.stat().st_mtime_ns == original
    assert json.loads(capsys.readouterr().out)["run_id"] == card["run_id"]


def test_bench_fails_before_planning(tmp_path, capsys):
    out = tmp_path / "report"
    work = tmp_path / "work"
    assert (
        main(
            [
                "bench",
                "--target-root",
                str(tmp_path / "target"),
                "--output-dir",
                str(out),
                "--local-work-dir",
                str(work),
            ]
        )
        == 1
    )
    report = read(out / "doctor.json")
    assert not report["ok"]
    error = json.loads(capsys.readouterr().err)
    assert error["code"] == "preflight_failed" and "devices" in error["detail"]
    assert not (out / "plan.json").exists()
    assert work.is_dir()
