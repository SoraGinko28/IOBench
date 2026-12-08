import re
from collections import defaultdict
from pathlib import Path

from .schemas import CompareReport, digest, read, write


def delta(a, b):
    return {
        "a": a,
        "b": b,
        "delta_percent": 100 * (b / a - 1) if a and b is not None else None,
    }


def deltas(a, b):
    return {
        k: delta(a[k], b[k])
        for k in sorted(a.keys() & b.keys())
        if isinstance(a[k], (float, int)) and isinstance(b[k], (float, int))
    }


def phase_metrics(p):
    return {
        "wall_s": p["wall_s_median"],
        "logical_gib_s": p["logical_delivery"]["logical_gib_s"],
        "engine_api_gib_s": p["engine_api"]["gib_s"],
        "block_device_gib_s": p["block_device"]["gib_s"],
        "engine_bytes": p["engine_api"]["bytes"],
        "posix_vfs_bytes": p["posix_io"]["vfs_bytes"],
        "block_device_bytes": p["block_device"]["bytes"],
        "client_overhead_ratio": p["client_overhead_ratio"],
        "peak_vm_pss_gib": p["peak_vm_pss_gib"],
    }


def workload(c):
    identity = {k: c[k] for k in ("model", "state", "ranks", "reshard_targets")}
    identity.update(
        overrides=c.get("overrides", {}),
        layout=c.get("layout", "fsdp"),
        sink=c.get("sink", "check"),
    )
    identity.update(
        {
            k: c[k]
            for k in (
                "tp",
                "dp_shard",
                "dp_replicate",
                "mesh",
                "tp_style",
                "placement_policy",
                "config_fingerprint",
            )
            if k in c
        }
    )
    return identity


def checkpoint_evidence(root, scorecard, case_id):
    hashes = scorecard.get("file_hashes", {}).get(case_id)
    verification = scorecard.get("cross_device_verify", {}).get(case_id)
    if (hashes is None or verification is None) and re.fullmatch(r"[\w-]+", case_id):
        raw = root / "raw" / f"{case_id}_r0.json"
        if raw.is_file():
            report = read(raw)
            if hashes is None:
                hashes = report.get("file_hashes")
            if verification is None:
                verification = report.get("cross_device_verify")
    return hashes, verification


def compare_file_hashes(a, b):
    result = {
        "payload_tree_match": a["payload_tree_sha256"] == b["payload_tree_sha256"],
        "all_tree_match": a["all_tree_sha256"] == b["all_tree_sha256"],
        "a_payload_tree_sha256": a["payload_tree_sha256"],
        "b_payload_tree_sha256": b["payload_tree_sha256"],
    }
    for kind in ("payload", "metadata"):
        left, right = (
            {
                f["path"]: (f["size"], f["sha256"])
                for f in h["files"]
                if f["kind"] == kind
            }
            for h in (a, b)
        )
        paths = left.keys() | right.keys()
        different = sorted(path for path in paths if left.get(path) != right.get(path))
        result[f"{kind}_files_total"] = len(paths)
        result[f"{kind}_files_matched"] = len(paths) - len(different)
        result[f"mismatched_{kind}_files"] = different
    return result


def compare(a):
    left, right = Path(a.run_a), Path(a.run_b)
    sa, sb = (read(p / "scorecard.json") for p in (left, right))
    pa, pb = (read(p / "plan.json") for p in (left, right))
    cases, differences, phase_deltas = {}, {}, {}
    file_hash_comparison = {}
    groups = defaultdict(lambda: [[], []])
    for side, (plan, score) in enumerate(((pa, sa), (pb, sb))):
        ids = {c["case_id"] for c in plan["cases"]}
        if ids != score["cases"].keys():
            differences.setdefault("scorecard_cases", {})["ab"[side]] = sorted(
                ids ^ score["cases"].keys()
            )
        for c in plan["cases"]:
            groups[digest(workload(c))][side].append(c)
    for left_cases, right_cases in groups.values():
        a_ids, b_ids = (
            {c["case_id"] for c in items} for items in (left_cases, right_cases)
        )
        shared = sorted(a_ids & b_ids)
        pairs = [
            *zip(shared, shared),
            *zip(sorted(a_ids - b_ids), sorted(b_ids - a_ids)),
        ]
        if len(left_cases) != len(right_cases):
            differences.setdefault("workloads", []).append(
                {
                    "workload": workload((left_cases or right_cases)[0]),
                    "a": sorted(a_ids),
                    "b": sorted(b_ids),
                }
            )
        for ka, kb in pairs:
            label = ka if ka == kb else f"{ka} -> {kb}"
            if ka in sa["cases"] and kb in sb["cases"]:
                cases[label] = deltas(sa["cases"][ka], sb["cases"][kb])
            ha, va = checkpoint_evidence(left, sa, ka)
            hb, vb = checkpoint_evidence(right, sb, kb)
            if ha is not None and hb is not None:
                file_hash_comparison[label] = compare_file_hashes(ha, hb) | {
                    "a_cross_device_verify": va,
                    "b_cross_device_verify": vb,
                }
            phases_b = sb.get("flow_summary", {}).get(kb, {})
            for op, pa_phase in sa.get("flow_summary", {}).get(ka, {}).items():
                if op in phases_b and pa_phase["ranks"] == phases_b[op]["ranks"]:
                    ma, mb = phase_metrics(pa_phase), phase_metrics(phases_b[op])
                    phase_deltas.setdefault(label, {})[op] = {
                        k: delta(v, mb[k]) for k, v in ma.items()
                    }
    profiles = [read(p / "system_profile.json") for p in (left, right)]
    if pa["division"] != pb["division"]:
        differences["division"] = [pa["division"], pb["division"]]
    for key, values in {
        "devices": [
            sorted({c.get("device", "meta") for c in p["cases"]}) for p in (pa, pb)
        ],
        "software": [p["software"] for p in profiles],
        "mount": [[n["target_mount"] for n in p["nodes"]] for p in profiles],
    }.items():
        if values[0] != values[1]:
            differences[key] = values
    result = CompareReport(
        bool(
            cases
            and sa["validity"] == sb["validity"] == "VALID"
            and not {"workloads", "scorecard_cases"}.intersection(differences)
            and ("division" not in differences or "devices" in differences)
        ),
        deltas(sa["metrics"], sb["metrics"]),
        cases,
        differences,
        phase_deltas,
        file_hash_comparison,
    ).json()
    write(a.output or right / "compare.json", result)
    print("| Scope | Metric | A | B | Change (%) |\n|---|---|---:|---:|---:|")
    for scope, entries in {"Overall": result["overall"], **cases}.items():
        for key, m in entries.items():
            print(
                f"| {scope} | {key} | {m['a']:.5g} | {m['b']:.5g} | {m['delta_percent']} |"
            )
    print("\n## Phase Timing & Flow Reconciliation\n")
    print(
        "| Case | Op | Wall (s) | Logical (GiB/s) | Engine (GiB/s) | Block device (GiB/s) |"
    )
    print("|---|---|---:|---:|---:|---:|")
    for case, phases in phase_deltas.items():
        for op, entries in phases.items():
            cells = []
            for key in (
                "wall_s",
                "logical_gib_s",
                "engine_api_gib_s",
                "block_device_gib_s",
            ):
                m = entries[key]
                values = [
                    f"{m[k]:.5g}" if m[k] is not None else "N/A" for k in ("a", "b")
                ]
                change = m["delta_percent"]
                percent = f"{change:+.2f}%" if change is not None else "N/A"
                cells.append(f"{values[0]} → {values[1]} ({percent})")
            print(f"| {case} | {op} | " + " | ".join(cells) + " |")
    if file_hash_comparison:
        print("\n## On-Disk File Hash Comparison\n")
        print(
            "| Case | Payload tree match | All files tree match | Payload files matched/total | Metadata files matched/total |"
        )
        print("|---|---|---|---:|---:|")
        for label, h in file_hash_comparison.items():
            print(
                f"| {label} | {h['payload_tree_match']} | {h['all_tree_match']} | "
                f"{h['payload_files_matched']}/{h['payload_files_total']} | "
                f"{h['metadata_files_matched']}/{h['metadata_files_total']} |"
            )
    return result
