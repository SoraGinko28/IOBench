"""Run preflight, planning, checkpoint transfers and scoring as one command."""

import sys
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from .doctor import doctor
from .planner import plan
from .runner import run
from .schemas import read
from .scorer import score
from .suites import suite


def bench(a):
    out = Path(a.output_dir).resolve()
    plan_path = out / "plan.json"
    saved = read(plan_path) if a.resume and plan_path.exists() else None
    if saved and Path(saved["target_root"]) != Path(a.target_root).resolve():
        raise ValueError("resume target differs from saved plan")
    scratch = (
        nullcontext(a.local_work_dir)
        if a.local_work_dir is not None
        else TemporaryDirectory(prefix="asb-work-")
    )
    with scratch as work:
        args = Namespace(**vars(a), plan=plan_path, run_dir=out)
        args.local_work_dir = work
        if not a.skip_doctor:
            if saved:
                engines = {case["engine"] for case in saved["cases"]}
            elif a.engine:
                engines = {a.engine}
            else:
                cases, _ = suite(a.suite)
                engines = {case.get("engine", "dcp") for case in cases}
            preflight = Namespace(**vars(args), output=out / "doctor.json")
            preflight.engine = engines.pop() if len(engines) == 1 else "all"
            result = doctor(preflight)
            if not result["ok"]:
                failed = ", ".join(
                    f"{c['name']}: {c['detail']}"
                    for c in result["checks"]
                    if c["status"] == "fail"
                )
                raise ValueError(f"preflight_failed: {failed} (see {preflight.output})")
        if saved is None:
            plan(args)
        run(args)
        card = score(args)
    metrics = card["metrics"]
    print(
        f"{card['validity']}  S_bw={metrics.get('S_bw', 'N/A')}  "
        f"S_total={metrics.get('S_total', 'N/A')}\n"
        f"{out / 'scorecard.json'}  {out / 'scorecard.md'}",
        file=sys.stderr,
    )
    return card
