import re
from math import isclose, prod, sqrt
from pathlib import Path
from statistics import median

from .file_hashes import case_evidence
from .flow_reporting import phase_flow, summarize_case
from .schemas import (
    PlanSpec,
    RawCaseReport,
    ScorecardReport,
    SlaPolicy,
    SummaryReport,
    SystemProfile,
    digest,
    read,
    write,
)

_TIER_RE = re.compile(r"^\s*([^\s/]+)\s*/\s*(\d+)\s*ranks?\s*$", re.IGNORECASE)


def _match_tier_rows(tier_spec, rows):
    case_id = tier_spec.get("case_id")
    if case_id is not None:
        return [(c, r) for c, r in rows if c["case_id"] == case_id]
    model = tier_spec.get("model")
    ranks = tier_spec.get("ranks")
    if model is None or ranks is None:
        match = _TIER_RE.match(str(tier_spec["tier"]))
        if not match:
            raise ValueError(
                f"SLA tier {tier_spec['tier']!r} must specify model/ranks or match '<model> / <N> ranks'"
            )
        model = model or match.group(1)
        ranks = int(match.group(2)) if ranks is None else ranks
    model_norm = str(model).strip().lower()
    return [
        (c, r)
        for c, r in rows
        if str(c["model"]).strip().lower() == model_norm and c["ranks"] >= int(ranks)
    ]


def evaluate_sla(tiers, rows, s_total):
    """Evaluate L_SLA per Appendix B/C latency caps (or legacy S_total dict)."""
    if isinstance(tiers, dict):
        return max(
            (k for k, v in tiers.items() if s_total >= v),
            key=tiers.get,
            default=None,
        )
    if not isinstance(tiers, list):
        raise TypeError("SLA policy tiers must be a list of tier specs or a dict")
    highest = None
    for spec in tiers:
        if not isinstance(spec, dict) or "tier" not in spec:
            raise ValueError("each SLA tier must be an object with a 'tier' field")
        for cap_key in (
            "max_save_s",
            "max_cold_load_s",
            "max_reshard_s",
            "max_delete_s",
        ):
            cap = spec.get(cap_key)
            if not isinstance(cap, (int, float)) or isinstance(cap, bool) or cap <= 0:
                raise ValueError(
                    f"SLA tier {spec['tier']!r} requires positive {cap_key}"
                )
        matched = _match_tier_rows(spec, rows)
        if not matched:
            continue
        save_s = max(r["phases"][0]["wall_s"] for _, r in matched)
        cold_load_s = max(r["phases"][1]["wall_s"] for _, r in matched)
        reshard_times = [p["wall_s"] for _, r in matched for p in r["phases"][2:]]
        delete_times = [r["delete_s"] for _, r in matched if r["delete_s"] is not None]
        if save_s > spec["max_save_s"] or cold_load_s > spec["max_cold_load_s"]:
            continue
        if reshard_times:
            if max(reshard_times) > spec["max_reshard_s"]:
                continue
        elif spec.get("require_reshard"):
            continue
        if not delete_times or max(delete_times) > spec["max_delete_s"]:
            continue
        highest = f"PASS @ {spec['tier']}"
    return highest


def scorecard_markdown(report):
    def row(*values):
        cells = (
            "N/A" if v is None else f"{v:.5g}" if isinstance(v, float) else str(v)
            for v in values
        )
        return "| " + " | ".join(cells) + " |"

    def header(*labels):
        return [row(*labels), row(*("---" for _ in labels))]

    def gib(value):
        return value / 2**30 if value is not None else None

    fields = (
        "validity",
        "verification_mode",
        "sla_highest_tier",
        "allow_unverified_cold",
    )
    values = {k: report[k] for k in fields} | report["gates"] | report["metrics"]
    lines = [
        "# Checkpoint scorecard",
        "",
        "## Validity & Gates + Overall Scores",
        "",
        *header("Metric", "Value"),
        *(row(k, v) for k, v in values.items()),
    ]
    lines += [
        "",
        "## Performance & 7-Bucket Stage Breakdown",
        "",
        "Times are in seconds. Delete is once per repeat, outside the phase wall time.",
        "",
        *header(
            "Case",
            "Op",
            "Device/Engine/Fmt",
            "Ranks",
            "Wall (s)",
            "Logical (GiB/s)",
            "cpu_plan",
            "payload_io",
            "metadata_io",
            "commit",
            "accessor",
            "collective",
            "unattr",
            "Client%",
            "Delete (s)",
        ),
    ]
    flow_rows = []
    for case, phases in report["flow_summary"].items():
        for op, p in phases.items():
            logical, api, io = p["logical_delivery"], p["engine_api"], p["posix_io"]
            ratios = p["reconciliation"]
            overhead = p["client_overhead_ratio"]
            lines.append(
                row(
                    case,
                    op,
                    f"{p['device']}/{p['engine']}/{p['format']}",
                    p["ranks"],
                    p["wall_s_median"],
                    logical["logical_gib_s"],
                    *(
                        p["stages"][k]
                        for k in (
                            "cpu_plan_s",
                            "payload_io_s",
                            "metadata_io_s",
                            "commit_s",
                            "accessor_s",
                            "collective_s",
                            "unattributed_s",
                        )
                    ),
                    100 * overhead if overhead is not None else None,
                    p["delete_s_median"],
                )
            )
            flow_rows.append(
                row(
                    case,
                    op,
                    gib(logical["logical_bytes"]),
                    gib(api["bytes"]),
                    gib(io["vfs_bytes"]),
                    gib(io["storage_bytes"]),
                    gib(p["on_disk_footprint"]["total_bytes"]),
                    gib(p["block_device"]["bytes"]),
                    ratios["engine_to_logical"],
                    ratios["posix_vfs_to_engine"],
                    ratios["device_to_logical"],
                    p["max_resident_percent"],
                    p["verification_mode"],
                )
            )
    lines += [
        "",
        "## Multi-Point Flow Telemetry & Reconciliation",
        "",
        *header(
            "Case",
            "Op",
            "Logical GiB",
            "Engine GiB",
            "POSIX VFS GiB",
            "POSIX Storage GiB",
            "On-Disk GiB",
            "BlockDev GiB",
            "Eng/Log",
            "VFS/Eng",
            "Dev/Log",
            "Cold Res%",
            "Mode",
        ),
        *flow_rows,
    ]
    if hashes := report.get("file_hashes"):
        lines += [
            "",
            "## On-Disk File Hashes",
            "",
            *header(
                "Case",
                "Payload files",
                "Metadata files",
                "Payload SHA-256 (prefix)",
                "Repeats consistent",
            ),
        ]
        for case, h in hashes.items():
            lines.append(
                row(
                    case,
                    h["payload_file_count"],
                    h["metadata_file_count"],
                    h["payload_tree_sha256"][:16],
                    h.get("repeats_consistent"),
                )
            )
    if checks := report.get("cross_device_verify"):
        lines += [
            "",
            "## Cross-Device Load Verification",
            "",
            *header(
                "Case",
                "Source",
                "Verify device",
                "Byte verified",
                "Moved bytes",
                "Logical bytes",
                "Wall (s)",
                "Verify (s)",
            ),
        ]
        for case, v in checks.items():
            lines.append(
                row(
                    case,
                    v["source_device"],
                    v["verify_device"],
                    v["byte_verified"],
                    v["moved_bytes"],
                    v["logical_bytes"],
                    v["wall_s"],
                    v["verify_s"],
                )
            )
    return "\n".join(lines) + "\n"


def score(a):
    root = Path(a.run_dir)
    plan, summary, profile = [
        read(root / n) for n in ("plan.json", "summary.json", "system_profile.json")
    ]
    PlanSpec.parse(plan)
    SummaryReport.parse(summary)
    SystemProfile.parse(profile)
    expected = {
        f"{c['case_id']}_r{i}.json": (c, i)
        for c in plan["cases"]
        for i in range(c["repeats"])
    }
    actual = {p.name for p in (root / "raw").glob("*.json")}
    gates = {
        "byte_correctness": True,
        "cold_read_residency": True,
        "run_continuity": plan["run_id"] == summary["run_id"] == profile["run_id"],
        "suite_completeness": actual == set(expected) == set(summary["reports"]),
    }
    rows = []
    warnings = set()
    ram = {n["hostname"]: n.get("ram_gib") for n in profile["nodes"]}
    for name, (c, i) in expected.items():
        if name not in actual:
            continue
        r = read(root / "raw" / name)
        RawCaseReport.parse(r)
        gates["run_continuity"] &= (
            r["run_id"] == plan["run_id"]
            and r["case_id"] == c["case_id"]
            and r.get("device", "meta") == c.get("device", "meta")
            and all(
                p.get("device", "meta") == c.get("device", "meta") for p in r["phases"]
            )
            and r["repeat"] == i
            and r["step_hash"]
            == summary["reports"].get(name)
            == c["step_hash"]
            == digest({k: v for k, v in c.items() if k != "step_hash"})
        )
        if (check := r.get("cross_device_verify")) is not None:
            gates["byte_correctness"] &= (
                check["byte_verified"] and check["moved_bytes"] >= c["logical_bytes"]
            )
        phases = r["phases"]
        gates["suite_completeness"] &= [
            (p["operation"], p["ranks"]) for p in phases
        ] == [("save", c["ranks"]), ("load", c["ranks"])] + [
            ("reshard", (c | t)["ranks"]) for t in c["reshard_targets"]
        ]
        if c.get("sink", "check") == "check":
            gates["byte_correctness"] &= (
                r["verification_mode"] == "content_verified"
                and r["byte_verified"]
                and all(
                    p["byte_verified"] and p["verification_mode"] == "content_verified"
                    for p in phases
                    if p["operation"] != "save"
                )
            )
        else:
            gates["byte_correctness"] &= (
                r["verification_mode"] == "performance_only"
                and not r["byte_verified"]
                and all(
                    not p["byte_verified"]
                    and p["verification_mode"] == "performance_only"
                    for p in phases
                    if p["operation"] != "save"
                )
            )
            warnings.add("Ring sink used (byte verification skipped on ring cases)")
        for p in phases:
            st = p["stages"]
            wall = p["wall_s"]
            for timing in [p, *p["per_rank"]]:
                buckets = timing["stages"].values()
                gates["run_continuity"] &= (
                    timing["wall_s"] > 0
                    and all(v >= -1e-6 for v in buckets)
                    and isclose(sum(buckets), timing["wall_s"], abs_tol=1e-7)
                )
            footprint = p["flow_telemetry"]["on_disk_footprint"]
            ranks = p["per_rank"]
            gates["run_continuity"] &= (
                len(ranks) == p["ranks"]
                and bool(ranks)
                and {r["rank"] for r in ranks} == set(range(p["ranks"]))
                and wall == max(r["wall_s"] for r in ranks)
                and wall > 0
                and p["moved_bytes"] == sum(r["bytes"] for r in ranks)
                and footprint["file_count"] == r["file_count"]
                and footprint["total_bytes"]
                == r["checkpoint_bytes"]
                == footprint["payload_bytes"] + footprint["metadata_bytes"]
                and p["flow_telemetry"]
                == phase_flow(
                    p["operation"], ranks, c["logical_bytes"], footprint, wall
                )
            )
            if p["operation"] != "save":
                cold = p["cold_evidence"] or {}
                by_node = p.get("node_bytes", {})
                large = bool(by_node) and all(
                    ram.get(host) and size >= 3 * ram[host] * 2**30
                    for host, size in by_node.items()
                )
                verified = (
                    cold.get("client_cold_verified")
                    and not cold.get("error")
                    and cold.get("max_resident_percent", 100) <= 0.1
                    and bool(
                        payload := [f for f in cold.get("files", []) if f["data_file"]]
                    )
                    and all(
                        f["resident_percent"] is not None
                        and f["resident_percent"] <= 0.1
                        for f in payload
                    )
                )
                gates["cold_read_residency"] &= bool(
                    a.allow_unverified_cold or large or verified
                )
                gates["byte_correctness"] &= p["moved_bytes"] >= c["logical_bytes"]
            if wall and (st["cpu_plan_s"] + st["accessor_s"]) / wall > 0.25:
                warnings.add("High client overhead")
            if wall and st["unattributed_s"] / wall > 0.05:
                warnings.add("Unattributed time exceeds 5%")
        if len(phases) >= 2:
            rows.append((c, r))
    metrics = {}
    per_case = {}
    case_reports = {}
    for c, r in rows:
        case_reports.setdefault(c["case_id"], []).append(r)
    flow_summary = {
        c["case_id"]: summarize_case(c, case_reports[c["case_id"]])
        for c in plan["cases"]
        if c["case_id"] in case_reports
    }
    valid = all(gates.values()) and bool(rows)
    for c, r in rows if valid else []:
        save, load, *reshard = r["phases"]

        def bw(p):
            return p["end_to_end_gib_s"]

        m = {"S_bw": sqrt(bw(save) * bw(load))}
        md = save["stages"]["metadata_io_s"]
        if r["delete_s"] is not None:
            m["S_meta"] = sqrt(
                c["tensor_count"]
                / max(md, 1e-9)
                * r["file_count"]
                / max(r["delete_s"], 1e-9)
            )
        if reshard:
            m["S_reshard"] = median(bw(p) for p in reshard)
            m["eta_reshard"] = m["S_reshard"] / bw(load)
        peers = [
            (cc, rr["phases"][0])
            for cc, rr in rows
            if cc.get("device", "meta") == c.get("device", "meta")
            and all(
                cc[k] == c[k]
                for k in ("config_fingerprint", "state", "engine", "format")
            )
        ]
        w0 = min(cc["ranks"] for cc, p in peers)
        base = median(bw(p) for cc, p in peers if cc["ranks"] == w0)
        rates = [bw(p) for cc, p in peers if cc["ranks"] == c["ranks"]]
        m["S_scale"] = (
            min(1, bw(save) / (base * c["ranks"] / w0))
            * save["rank_p50_s"]
            / save["rank_max_s"]
            * min(rates)
            / median(rates)
        ) ** (1 / 3)
        per_case.setdefault(c["case_id"], []).append(m)
    per_case = {
        key: {
            k: median(m[k] for m in ms if k in m)
            for k in set.union(*(set(m) for m in ms))
        }
        for key, ms in per_case.items()
    }
    for k in sorted({k for m in per_case.values() for k in m}):
        metrics[k] = median(m[k] for m in per_case.values() if k in m)
    if valid:
        refs = read(a.baseline) if a.baseline else {}
        keys = [k for k in metrics if k.startswith("S_")]
        weights = refs.get("weights", {k: 1 / len(keys) for k in keys})
        if (
            not weights
            or set(weights) - set(keys)
            or min(weights.values()) < 0
            or not isclose(sum(weights.values()), 1.0)
        ):
            raise ValueError(
                "baseline weights must sum to one over measured components"
            )
        if any(refs.get("metrics", refs).get(k, 1) <= 0 for k in weights):
            raise ValueError("baseline references must be positive")
        metrics["S_total"] = prod(
            (metrics[k] / refs.get("metrics", refs).get(k, 1)) ** w
            for k, w in weights.items()
        )
        if a.sla_config:
            sla_data = read(a.sla_config)
            SlaPolicy.parse(sla_data)
            tiers = sla_data["tiers"]
        else:
            tiers = SlaPolicy().tiers
        metrics["L_SLA"] = evaluate_sla(tiers, rows, metrics["S_total"])
    evidence_by_case = {}
    for c in plan["cases"]:
        for key, value in case_evidence(c, case_reports.get(c["case_id"], [])).items():
            evidence_by_case.setdefault(key, {})[c["case_id"]] = value
    report = ScorecardReport(
        plan["run_id"],
        "VALID" if valid else "INVALID",
        gates,
        metrics,
        sorted(warnings),
        flow_summary=flow_summary,
        **evidence_by_case,
    ).json()
    report.update(
        verification_mode=(
            "performance_only"
            if any(c["sink"] == "ring" for c in plan["cases"])
            else "content_verified"
            if gates["byte_correctness"] and gates["suite_completeness"] and rows
            else "unverified"
        ),
        cases=per_case,
        sla_highest_tier=metrics.get("L_SLA"),
        allow_unverified_cold=a.allow_unverified_cold,
    )
    write(root / "scorecard.json", report)
    (root / "scorecard.md").write_text(scorecard_markdown(report))
    return report
