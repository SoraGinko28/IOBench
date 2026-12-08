from statistics import median

STAGES = (
    "cpu_plan_s",
    "collective_s",
    "metadata_io_s",
    "payload_io_s",
    "accessor_s",
    "commit_s",
    "unattributed_s",
)
FLOW_FIELDS = {
    "logical_delivery": (
        "logical_bytes",
        "delivered_bytes",
        "delivery_ratio",
        "logical_gib_s",
    ),
    "engine_api": ("bytes", "format_amplification", "gib_s"),
    "posix_io": ("vfs_bytes", "storage_bytes", "vfs_gib_s", "storage_gib_s"),
    "on_disk_footprint": (
        "total_bytes",
        "payload_bytes",
        "metadata_bytes",
        "file_count",
    ),
    "block_device": ("bytes", "gib_s"),
    "reconciliation": (
        "engine_to_logical",
        "posix_vfs_to_engine",
        "disk_to_logical",
        "device_to_logical",
    ),
}


def ratio(n, d):
    return n / d if n is not None and d else None


def phase_flow(mode, ranks, logical, footprint, wall):
    delivered = sum(r["bytes"] for r in ranks)
    api = sum(r["engine_bytes"] for r in ranks)
    vfs = storage = block = device = None
    if all(r["posix_io"] is not None for r in ranks):
        write = mode == "save"
        vfs = sum(r["posix_io"]["wchar" if write else "rchar"] for r in ranks)
        storage = sum(
            r["posix_io"]["write_bytes" if write else "read_bytes"] for r in ranks
        )
    samples = {
        r["hostname"]: r["block_device"] for r in ranks if r["block_device"] is not None
    }
    if samples and samples.keys() == {r["hostname"] for r in ranks}:
        names = {h: b["device"] for h, b in samples.items()}
        block = sum(b["bytes"] for b in samples.values())
        device = {
            "device": next(iter(names.values())) if len(names) == 1 else names,
            "bytes": block,
            "gib_s": block / wall / 2**30,
        }
    return {
        "logical_delivery": {
            "logical_bytes": logical,
            "delivered_bytes": delivered,
            "delivery_ratio": ratio(delivered, logical),
            "logical_gib_s": logical / wall / 2**30,
        },
        "engine_api": {
            "bytes": api,
            "format_amplification": ratio(api, delivered),
            "gib_s": api / wall / 2**30,
        },
        "posix_io": None
        if vfs is None
        else {
            "vfs_bytes": vfs,
            "storage_bytes": storage,
            "vfs_gib_s": vfs / wall / 2**30,
            "storage_gib_s": storage / wall / 2**30,
        },
        "on_disk_footprint": footprint,
        "block_device": device,
        "reconciliation": {
            "engine_to_logical": ratio(api, logical),
            "posix_vfs_to_engine": ratio(vfs, api),
            "disk_to_logical": ratio(footprint["total_bytes"], logical),
            "device_to_logical": ratio(block, logical),
        },
    }


def measured_median(values):
    samples = list(values)
    return median(samples) if samples and None not in samples else None


def summarize_case(case, reports):
    result = {}
    targets = [("save", case), ("load", case)] + [
        ("reshard", case | target) for target in case["reshard_targets"]
    ]
    for index, (op, target) in enumerate(targets):
        repeats = [
            (r, p)
            for r in reports
            if index < len(r["phases"])
            and (p := r["phases"][index])["operation"] == op
            and p["ranks"] == target["ranks"]
        ]
        if not repeats:
            continue
        phases = [p for _, p in repeats]
        walls = [p["wall_s"] for p in phases]
        modes = {p.get("verification_mode", r["verification_mode"]) for r, p in repeats}
        cold = [p.get("cold_evidence") or {} for p in phases]
        summary = {
            "case_id": case["case_id"],
            "operation": op,
            "ranks": target["ranks"],
            "device": case.get("device", "meta"),
            "engine": case["engine"],
            "format": case["format"],
            "sink": case.get("sink", "check"),
            "verification_mode": modes.pop() if len(modes) == 1 else "unverified",
            "repeats": len(phases),
            "wall_s_min": min(walls),
            "wall_s_max": max(walls),
            **{
                f"{key}_median": measured_median(p.get(key) for p in phases)
                for key in ("wall_s", "rank_p50_s", "rank_max_s", "verify_s")
            },
            **{
                f"{key}_max_median": measured_median(
                    max((r[key] for r in p["per_rank"]), default=None) for p in phases
                )
                for key in ("engine_return_s", "external_fsync_s", "barrier_s")
            },
            "delete_s_median": measured_median(r["delete_s"] for r, _ in repeats),
            "stages": {
                k: measured_median(p["stages"][k] for p in phases) for k in STAGES
            },
            "client_overhead_ratio": measured_median(
                (p["stages"]["cpu_plan_s"] + p["stages"]["accessor_s"]) / p["wall_s"]
                if p["wall_s"] > 0
                else None
                for p in phases
            ),
            "peak_vm_pss_gib": measured_median(p["peak_vm_pss_gib"] for p in phases),
            "cold_verified": all(c.get("client_cold_verified") is True for c in cold)
            if op != "save"
            else None,
            **{
                key: measured_median(c.get(key) for c in cold)
                for key in ("max_resident_percent", "metadata_max_resident_percent")
            },
        }
        for group, keys in FLOW_FIELDS.items():
            samples = [p["flow_telemetry"].get(group) or {} for p in phases]
            summary[group] = {
                k: measured_median(s.get(k) for s in samples) for k in keys
            }
        devices = [
            (p["flow_telemetry"].get("block_device") or {}).get("device")
            for p in phases
        ]
        summary["block_device"]["device"] = (
            devices[0] if all(d == devices[0] for d in devices) else None
        )
        result[op if op != "reshard" else f"reshard_{index - 2}"] = summary
    return result
