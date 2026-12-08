import argparse
import json
import sys
from importlib import import_module

from .schemas import CliError

MODULES = {
    "doctor": "doctor",
    "bench": "bench",
    "plan": "planner",
    "run": "runner",
    "score": "scorer",
    "compare": "comparator",
    "probe_rate": "telemetry",
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="asb-ckpt")
    subs = parser.add_subparsers(dest="command", required=True)
    for fn, required, optional, flags in [
        (
            "bench",
            "target-root output-dir",
            (
                "suite local-work-dir storage-budget-gib division engine ranks sink device "
                "hosts storage-adapter cross-verify-device baseline sla-config"
            ),
            (
                "resume keep-checkpoints record-file-hashes allow-same-fs "
                "allow-unverified-cold skip-doctor"
            ),
        ),
        (
            "doctor",
            "target-root local-work-dir",
            "hosts storage-adapter engine output",
            "allow-same-fs",
        ),
        (
            "plan",
            "suite target-root output-dir",
            "storage-budget-gib division engine ranks sink device",
            "",
        ),
        (
            "run",
            "plan local-work-dir",
            "hosts storage-adapter output-dir cross-verify-device",
            "resume keep-checkpoints record-file-hashes",
        ),
        ("score", "run-dir", "baseline sla-config", "allow-unverified-cold"),
        ("compare", "run-a run-b", "output", ""),
        ("probe_rate", "", "size-mib workers sink-dir", ""),
    ]:
        p = subs.add_parser(fn.replace("_", "-"))
        p.set_defaults(handler=fn)
        for name in (required + " " + optional).split():
            opts = {"required": name in required.split()}
            if name == "suite" and fn == "bench":
                opts["default"] = "standard-v1-L0"
            if name == "engine":
                opts.update(
                    choices=["dcp", "gdcp"] + (["all"] if fn == "doctor" else []),
                    default="dcp" if fn == "doctor" else None,
                )
            if name == "division":
                opts["choices"] = ["standard", "custom"]
            if name in ("device", "cross-verify-device"):
                opts["choices"] = ["meta", "cpu", "cuda"]
            if name == "sink":
                opts["choices"] = ["check", "ring"]
            if name == "storage-adapter":
                opts["default"] = "posix"
            if name in ("ranks", "size-mib", "workers", "storage-budget-gib"):
                opts.update(
                    type=float if name == "storage-budget-gib" else int,
                    default={"workers": 1, "size-mib": 256}.get(name),
                )
            p.add_argument("--" + name, **opts)
        for name in flags.split():
            p.add_argument("--" + name, action="store_true")
    a = parser.parse_args(argv)
    try:
        result = getattr(
            import_module("." + MODULES[a.handler], __package__), a.handler
        )(a)
        if a.handler != "compare":
            print(json.dumps(result, indent=2))
        if a.handler == "probe_rate":
            print(
                "  ".join(
                    f"{k} {v:.2f} GiB/s" if v is not None else f"{k} unavailable"
                    for k, v in result["rates_gib_s"].items()
                ),
                file=sys.stderr,
            )
        if a.handler == "doctor" and not result["ok"]:
            raise ValueError("preflight_failed")
        return 0
    except Exception as exc:  # noqa: BLE001 - translate extension failures at the API boundary
        msg = str(exc)
        print(
            json.dumps(
                CliError(
                    msg.partition(":")[0]
                    if msg.partition(":")[0] in ("preflight_failed", "budget_exceeded")
                    else "command_failed",
                    msg,
                ).json()
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
