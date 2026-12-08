import pytest

from asb_ckpt.cli import main
from asb_ckpt.schemas import read


@pytest.mark.parametrize(
    "warm,after,passed", [(100, 0.1, True), (0, 0, False), (100, 100, False)]
)
def test_fincore_controls(tmp_path, monkeypatch, warm, after, passed):
    import os

    from asb_ckpt import cache_control, doctor

    def residency(directory):
        (file,) = cache_control.checkpoint_files(directory)
        assert file.stat().st_size == 1 << 20
        return {
            "files": [
                {
                    "path": file.name,
                    "data_file": True,
                    "size": 1 << 20,
                    "resident_percent": warm,
                    "resident_bytes": int(warm / 100 * (1 << 20)),
                }
            ]
        }

    monkeypatch.setattr(doctor.platform, "system", lambda: "Linux")
    monkeypatch.setattr(doctor.shutil, "which", lambda cmd: cmd)
    monkeypatch.setattr(doctor, "checkpoint_residency", residency)

    def evicted(directory):
        result = residency(directory)
        result["files"][0]["resident_percent"] = after
        return result

    monkeypatch.setattr(cache_control, "checkpoint_residency", evicted)
    calls = []
    monkeypatch.setattr(
        os, "posix_fadvise", lambda *args: calls.append(args), raising=False
    )
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    out = tmp_path / "report.json"
    result = main(
        [
            "doctor",
            "--target-root",
            str(tmp_path / "target"),
            "--local-work-dir",
            str(tmp_path / "work"),
            "--output",
            str(out),
            "--allow-same-fs",
        ]
    )
    assert result == (0 if passed else 1)
    (control,) = [c for c in read(out)["checks"] if c["name"] == "fincore_control"]
    assert control["status"] == ("pass" if passed else "fail")
    assert bool(calls) == bool(warm)


def test_dev_filesystem(tmp_path):
    args = [
        "doctor",
        "--target-root",
        str(tmp_path / "target"),
        "--local-work-dir",
        str(tmp_path / "work"),
        "--engine",
        "all",
    ]
    assert main(args) == 1
    assert main(args + ["--allow-same-fs"]) == 0
