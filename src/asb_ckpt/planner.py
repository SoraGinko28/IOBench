import re
from pathlib import Path
from uuid import uuid4

from .models import ModelSpec, estimate_checkpoint, resolved_model_config
from .schemas import PlanSpec, digest, write
from .suites import suite
from .worker import topology


def plan(a):
    cases, division = suite(a.suite)
    seen = set()
    for c in cases:
        key = c["case_id"]
        if not re.fullmatch(r"[\w-]+", key) or key in seen:
            raise ValueError("unsafe or duplicate case_id")
        seen.add(key)
        c.setdefault("ranks", 1)
        if a.ranks is not None:
            c["ranks"] = a.ranks
        if a.device is not None:
            c["device"] = a.device
        c.setdefault("device", "meta")
        if c["device"] not in ("meta", "cpu", "cuda"):
            raise ValueError(f"Unsupported device: {c['device']}")
        c.setdefault("state", "model")
        c.setdefault("model", "tiny")
        c.setdefault("repeats", 1)
        c.setdefault("reshard_targets", [])
        if getattr(a, "sink", None) is not None:
            c["sink"] = a.sink
        else:
            c.setdefault("sink", "check")
        if c["sink"] not in ("check", "ring"):
            raise ValueError(f"Unsupported sink mode: {c['sink']}")
        if c["repeats"] < 1:
            raise ValueError("repeats must be positive")
        c["engine"] = a.engine or c.get("engine", "dcp")
        fmt = c.setdefault("format", "dcp" if c["engine"] == "dcp" else "safetensors")
        if c["engine"] not in ("dcp", "gdcp") or (
            c["engine"] == "dcp" and fmt != "dcp"
        ):
            raise ValueError("select --engine gdcp for safetensors or hf")
        mesh = topology(c)
        for target in c["reshard_targets"]:
            if set(target) - {
                "ranks",
                "layout",
                "tp",
                "dp_replicate",
                "dp_shard",
                "placement_policy",
                "tp_style",
                "mesh",
            }:
                raise ValueError("reshard_targets can override only topology fields")
            topology(c | target)
        model = ModelSpec(c["model"], **c.get("overrides", {}))
        est = estimate_checkpoint(
            model,
            state=c["state"],
            world_size=c["ranks"],
            checkpoint_format=fmt,
            dp_replicate=mesh.dp_replicate,
            tp=mesh.tp,
            tp_style=mesh.tp_style,
            placement_policy=mesh.placement_policy,
        )
        logical = est["total_logical_bytes"] + (
            4 * est["model_tensor_count"] if c["state"].startswith("adamw") else 0
        )
        c.update(
            param_count=est["parameter_count"],
            tensor_count=est["total_tensor_count"],
            logical_bytes=logical,
            required_disk_bytes=(3 * logical + 1) // 2,
            max_entry_bytes=est["max_entry_bytes"],
            warnings=est["warnings"],
            config_fingerprint=digest(resolved_model_config(model)),
        )
        c["step_hash"] = digest(c)
    peak = max(c["required_disk_bytes"] for c in cases)
    if a.storage_budget_gib is not None and peak > a.storage_budget_gib * (1 << 30):
        raise ValueError("budget_exceeded")
    report = PlanSpec(
        uuid4().hex,
        a.suite,
        "custom"
        if any(v is not None for v in (a.ranks, a.sink, a.device))
        else a.division or division,
        str(Path(a.target_root).resolve()),
        cases,
        peak,
        True,
    ).json()
    write(Path(a.output_dir) / "plan.json", report)
    return report
