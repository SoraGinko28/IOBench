from asb_ckpt.cli import main
from asb_ckpt.schemas import read


def test_plan(tmp_path):
    args = [
        "plan",
        "--suite",
        "standard-v1-L0",
        "--target-root",
        str(tmp_path / "target"),
        "--output-dir",
        str(tmp_path),
        "--ranks",
        "2",
    ]
    assert main(args) == 0
    result = read(tmp_path / "plan.json")
    c = result["cases"][0]
    assert result["division"] == "custom" and c["logical_bytes"] == 2 * c["param_count"]
    assert not (tmp_path / "target").exists()
    assert main(args + ["--storage-budget-gib", "0"]) == 1
