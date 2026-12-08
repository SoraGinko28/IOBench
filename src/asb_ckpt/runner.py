import platform
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import __version__
from .cache_control import DATA_SUFFIXES, checkpoint_files
from .doctor import load_hosts, node
from .file_hashes import case_evidence, hash_checkpoint
from .flow_reporting import phase_flow, ratio, summarize_case
from .models import ModelSpec, resolved_model_config
from .schemas import (
    PlanSpec,
    RawCaseReport,
    SummaryReport,
    SystemProfile,
    digest,
    now,
    read,
    write,
)
from .storage_adapters import StorageHookContext, load_storage_hook


def launch(case, mode, path, work, hosts_cfg=None):
    cfg = work / "case.json"
    out = work / "ranks.json"
    write(cfg, case)
    n = case["ranks"]
    cmd = [sys.executable, "-m", "torch.distributed.run"]
    args = ["-m", "asb_ckpt.worker", str(cfg), mode, str(path), str(out)]
    if hosts_cfg:
        node_entries = hosts_cfg["nodes"]
        if n % len(node_entries):
            raise ValueError("ranks must divide evenly among hosts")
        nproc = n // len(node_entries)
        for entry in node_entries:
            cap = entry.get("max_local_ranks")
            if cap is not None and nproc > cap:
                raise ValueError(
                    f"nproc_per_node {nproc} exceeds max_local_ranks {cap} on {entry['hostname']}"
                )
        master_addr = hosts_cfg["master_addr"]
        master_port = hosts_cfg["rdzv_port_range"]["min"]
        procs = []
        try:
            for i, entry in enumerate(node_entries):
                remote = (
                    cmd
                    + [
                        f"--nnodes={len(node_entries)}",
                        f"--node-rank={i}",
                        f"--master-addr={master_addr}",
                        f"--master-port={master_port}",
                        f"--nproc-per-node={nproc}",
                    ]
                    + args
                )
                if entry.get("ifname"):
                    remote = ["env", f"GLOO_SOCKET_IFNAME={entry['ifname']}"] + remote
                ssh_target = entry["ip"] or entry["hostname"]
                procs.append(
                    subprocess.Popen(
                        ["ssh", "-oBatchMode=yes", ssh_target, shlex.join(remote)],
                        stdout=2,
                    )
                )
            for p in procs:
                if p.wait():
                    raise ValueError("worker_failed")
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
    elif n == 1:
        subprocess.run([sys.executable] + args + ["--single"], check=True, stdout=2)
    else:
        if sys.platform == "darwin":
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            rendezvous = ["--master-addr=127.0.0.1", f"--master-port={port}"]
        else:
            rendezvous = ["--standalone"]
        subprocess.run(
            cmd + rendezvous + [f"--nproc-per-node={n}"] + args, check=True, stdout=2
        )
    return read(out)


def phase(mode, rows, logical, footprint):
    per_rank = []
    for r in rows:
        stages = {
            k: r.get(k, 0.0)
            for k in (
                "cpu_plan_s",
                "collective_s",
                "metadata_io_s",
                "payload_io_s",
                "accessor_s",
                "commit_s",
            )
        }
        stages["unattributed_s"] = r["wall_s"] - sum(stages.values())
        per_rank.append(
            dict(
                hostname=r["node"]["hostname"],
                verify_s=r.get("verify_s", 0.0),
                stages=stages,
                **{
                    k: r[k]
                    for k in (
                        "rank",
                        "wall_s",
                        "engine_return_s",
                        "external_fsync_s",
                        "barrier_s",
                        "bytes",
                        "engine_bytes",
                        "posix_io",
                        "block_device",
                    )
                },
            )
        )
    worst = max(per_rank, key=lambda r: r["wall_s"])
    wall = worst["wall_s"]
    size = sum(r["bytes"] for r in rows)
    p50, p95 = np.percentile([r["wall_s"] for r in rows], [50, 95])
    io_span = max(
        r["stages"]["payload_io_s"] + (r["stages"]["commit_s"] if mode == "save" else 0)
        for r in per_rank
    )
    return {
        "operation": mode,
        "device": rows[0].get("device", "meta"),
        "verify_s": max(r["verify_s"] for r in per_rank),
        "wall_s": wall,
        "rank_p50_s": p50,
        "rank_p95_s": p95,
        "rank_max_s": wall,
        "moved_bytes": size,
        "end_to_end_gib_s": size / wall / 2**30,
        "storage_payload_gib_s": ratio(size / 2**30, io_span),
        "stages": worst["stages"],
        "per_rank": per_rank,
        "byte_verified": (
            mode != "save" and all(r.get("byte_verified", False) for r in rows)
        ),
        "flow_telemetry": phase_flow(mode, per_rank, logical, footprint, wall),
    }


def cross_verify(case, device, path, scratch, hosts):
    start = perf_counter()
    try:
        rows = launch(
            case | {"device": device, "sink": "check"}, "load", path, scratch, hosts
        )
    except (subprocess.CalledProcessError, ValueError) as exc:
        # Distributed and local worker exits leave no usable rank measurements.
        if isinstance(exc, ValueError) and str(exc) != "worker_failed":
            raise
        rows = []
    return {
        "source_device": case.get("device", "meta"),
        "verify_device": device,
        "byte_verified": len(rows) == case["ranks"]
        and all(r["byte_verified"] for r in rows),
        "moved_bytes": sum(r["bytes"] for r in rows),
        "logical_bytes": case["logical_bytes"],
        "wall_s": max((r["wall_s"] for r in rows), default=perf_counter() - start),
        "verify_s": max((r.get("verify_s", 0.0) for r in rows), default=0.0),
    }


def disk_footprint(path):
    total = payload = 0
    files = checkpoint_files(path)
    for file in files:
        size = file.stat().st_size
        total += size
        if file.name.endswith(DATA_SUFFIXES):
            payload += size
    return {
        "total_bytes": total,
        "payload_bytes": payload,
        "metadata_bytes": total - payload,
        "file_count": len(files),
    }


def cold_evidence(rows):
    nodes = {r["node"]["hostname"]: r["cold"] for r in rows if r["node_leader"]}
    files = [
        dict(f, hostname=h) for h, sample in nodes.items() for f in sample["files"]
    ]
    errors = [f"{h}: {s['error']}" for h, s in nodes.items() if s["error"]]
    verified = bool(nodes) and all(s["client_cold_verified"] for s in nodes.values())
    methods = sorted({s["eviction_method"] for s in nodes.values()})
    return dict(
        nodes=nodes,
        files=files,
        error="; ".join(errors) or None,
        checked_at=max(s["checked_at"] for s in nodes.values()),
        eviction_method=", ".join(methods),
        client_cold_verified=verified,
        cold_scope="client_only" if verified else "unverified",
        **{
            k: max((s[k] for s in nodes.values() if s[k] is not None), default=None)
            for k in ("max_resident_percent", "metadata_max_resident_percent")
        },
    )


def run(a):
    plan = read(a.plan)
    PlanSpec.parse(plan)
    out = Path(a.output_dir or Path(a.plan).parent).resolve()
    target = Path(plan["target_root"])
    target.mkdir(parents=True, exist_ok=True)
    work = Path(a.local_work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    hosts_cfg = load_hosts(a.hosts) if a.hosts else None
    nodes = hosts_cfg["nodes"] if hosts_cfg else None
    software = {
        "asb_ckpt": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "engine": sorted({c["engine"] for c in plan["cases"]}),
        "gdcp_commit": None,
        "gdcp_dirty": None,
    }
    if "gdcp" in software["engine"]:
        import gdcp

        repo = Path(gdcp.__file__).resolve().parents[1]
        if (repo / ".git").exists():
            software.update(
                gdcp_commit=subprocess.check_output(
                    ["git", "-C", repo, "rev-parse", "HEAD"], text=True
                ).strip(),
                gdcp_dirty=bool(
                    subprocess.check_output(
                        ["git", "-C", repo, "status", "--porcelain"]
                    )
                ),
            )
    profile = SystemProfile(
        plan["run_id"], now(), a.storage_adapter, software, [node(target)]
    ).json()
    profile_path = out / "system_profile.json"
    if a.resume and profile_path.exists():
        profile = read(profile_path)
        if (
            profile["run_id"] != plan["run_id"]
            or profile["software"] != software
            or profile["storage_adapter"] != a.storage_adapter
        ):
            raise ValueError("resume system profile mismatch")
    else:
        write(profile_path, profile)
    reports = {}
    flow_summary = {}
    evidence_by_case = {}
    hook = load_storage_hook(a.storage_adapter)
    for c in plan["cases"]:
        if not re.fullmatch(r"[\w-]+", c["case_id"]):
            raise ValueError("invalid case_id")
        if (
            digest(
                resolved_model_config(ModelSpec(c["model"], **c.get("overrides", {})))
            )
            != c["config_fingerprint"]
        ):
            raise ValueError("model configuration changed since planning")
        if digest({k: v for k, v in c.items() if k != "step_hash"}) != c["step_hash"]:
            raise ValueError("plan step_hash mismatch")
        case_reports = []
        for i in range(c["repeats"]):
            name = f"{c['case_id']}_r{i}.json"
            raw = out / "raw" / name
            reports[name] = c["step_hash"]
            if a.resume and raw.exists():
                prev = read(raw)
                RawCaseReport.parse(prev)
                if (
                    prev["step_hash"] != c["step_hash"]
                    or prev["run_id"] != plan["run_id"]
                    or prev["case_id"] != c["case_id"]
                    or prev["repeat"] != i
                ):
                    raise ValueError("resume identity mismatch")
                has_hashes = (
                    not a.record_file_hashes or prev.get("file_hashes") is not None
                )
                has_verify = (
                    not a.cross_verify_device
                    or (prev.get("cross_device_verify") or {}).get("verify_device")
                    == a.cross_verify_device
                )
                if has_hashes and has_verify:
                    case_reports.append(prev)
                    continue
            path = Path(tempfile.mkdtemp(prefix="asb-", dir=target)) / "checkpoint"
            phases = []
            extra = {}
            ctx = StorageHookContext(
                plan["run_id"],
                path,
                out,
                case_id=c["case_id"],
                repeat_index=i,
                role="controller",
                model=c["model"],
                state=c["state"],
                layout=c.get("layout", "fsdp"),
                world_size=c["ranks"],
                nnodes=len(nodes) if nodes else 1,
                checkpoint_format=c["format"],
                expected_bytes=c["logical_bytes"],
            )
            metrics = {}
            try:
                preflight = hook.preflight(ctx)
                if preflight and preflight.get("status") in ("fail", "error"):
                    raise ValueError(f"storage preflight failed: {preflight}")
                metrics["preflight"] = preflight
                metrics["start"] = hook.on_case_start(ctx)
                with tempfile.TemporaryDirectory(
                    dir=work if not nodes else out
                ) as scratch:
                    for op, t in [("save", {}), ("load", {})] + [
                        ("reshard", t) for t in c["reshard_targets"]
                    ]:
                        ctx.step = op
                        window = f"{op}_{len(phases)}"
                        metrics[f"{window}_start"] = hook.on_step_start(ctx)
                        if op != "save":
                            metrics[f"{window}_eviction"] = hook.evict_cache(ctx)
                        rows = launch(
                            c | t,
                            "save" if op == "save" else "load",
                            path,
                            Path(scratch),
                            hosts_cfg,
                        )
                        if op == "save":
                            metrics["published"] = hook.on_checkpoint_published(ctx)
                        metrics[f"{window}_end"] = hook.on_step_end(ctx)
                        if op == "save":
                            footprint = disk_footprint(path)
                            if a.record_file_hashes:
                                extra["file_hashes"] = hash_checkpoint(path)
                        evidence = cold_evidence(rows) if op != "save" else None
                        if (
                            evidence
                            and evidence["client_cold_verified"]
                            and (metrics[f"{window}_eviction"] or {})
                            .get("metrics", {})
                            .get("server_cold_verified")
                            is True
                        ):
                            evidence["cold_scope"] = "client_and_server"
                        profile["nodes"] = list(
                            {r["node"]["hostname"]: r["node"] for r in rows}.values()
                        )
                        write(out / "system_profile.json", profile)
                        p = phase(op, rows, c["logical_bytes"], footprint)
                        p["node_bytes"] = {
                            host: sum(
                                r["bytes"]
                                for r in rows
                                if r["node"]["hostname"] == host
                            )
                            for host in {r["node"]["hostname"] for r in rows}
                        }
                        p["peak_vm_pss_gib"] = (
                            max(
                                (
                                    sum(
                                        r["pss"]
                                        for r in rows
                                        if r["node"]["hostname"] == host
                                    )
                                    / 2**30
                                    for host in p["node_bytes"]
                                ),
                                default=None,
                            )
                            if all(r["pss"] is not None for r in rows)
                            else None
                        )
                        if op != "save":
                            p["verification_mode"] = (
                                "performance_only"
                                if c["sink"] == "ring"
                                else "content_verified"
                                if p["byte_verified"]
                                else "unverified"
                            )
                        p.update(ranks=(c | t)["ranks"], cold_evidence=evidence)
                        phases.append(p)
                    if a.cross_verify_device:
                        extra["cross_device_verify"] = cross_verify(
                            c, a.cross_verify_device, path, Path(scratch), hosts_cfg
                        )
                verified = all(
                    p["byte_verified"] and p["moved_bytes"] >= c["logical_bytes"]
                    for p in phases[1:]
                )
                result = {
                    "schema_version": "1.0",
                    "run_id": plan["run_id"],
                    "case_id": c["case_id"],
                    "repeat": i,
                    "step_hash": c["step_hash"],
                    **extra,
                    "phases": phases,
                    "byte_verified": verified,
                }
                result.update(
                    phases[1],
                    byte_verified=verified,
                    cold_evidence=phases[1]["cold_evidence"],
                    verification_mode=(
                        "performance_only"
                        if c["sink"] == "ring"
                        else "content_verified"
                        if verified
                        else "unverified"
                    ),
                    checkpoint_bytes=footprint["total_bytes"],
                    file_count=footprint["file_count"],
                    peak_vm_pss_gib=max(
                        (
                            p["peak_vm_pss_gib"]
                            for p in phases
                            if p["peak_vm_pss_gib"] is not None
                        ),
                        default=None,
                    ),
                    storage_hook_metrics=metrics,
                )
            finally:
                elapsed = None
                if not a.keep_checkpoints:
                    try:
                        metrics["before_delete"] = hook.before_delete(ctx)
                    finally:
                        start = perf_counter()
                        shutil.rmtree(path.parent)
                        elapsed = perf_counter() - start
                    metrics["after_delete"] = hook.after_delete(ctx)
            metrics["end"] = hook.on_case_end(ctx)
            result.update(
                delete_s=None if a.keep_checkpoints else elapsed,
                checkpoint_path=str(path) if a.keep_checkpoints else None,
            )
            RawCaseReport.parse(result)
            write(raw, result)
            case_reports.append(result)
        flow_summary[c["case_id"]] = summarize_case(c, case_reports)
        for key, value in case_evidence(c, case_reports).items():
            evidence_by_case.setdefault(key, {})[c["case_id"]] = value
    summary = SummaryReport(
        plan["run_id"], reports, flow_summary, **evidence_by_case
    ).json()
    write(out / "summary.json", summary)
    if out != Path(a.plan).resolve().parent:
        write(out / "plan.json", plan)
    return summary
