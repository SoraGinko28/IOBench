"""Client page-cache eviction, fincore residency probes, and process timing."""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import sys
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, TypeVar

DATA_SUFFIXES = (".distcp", ".safetensors")
T = TypeVar("T")


def checkpoint_files(path: str | Path) -> list[Path]:
    """Regular checkpoint payload and metadata files (symlinks excluded)."""
    root = Path(path)
    if not root.exists():
        return []
    return sorted(
        file for file in root.rglob("*") if not file.is_symlink() and file.is_file()
    )


def proc_io() -> dict[str, int]:
    proc_path = Path("/proc/self/io")
    if not proc_path.is_file():
        return {}
    out: dict[str, int] = {}
    for line in proc_path.read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            out[key.strip()] = int(value.strip())
    return out


def block_device_stat(path):
    if not sys.platform.startswith("linux"):
        return None
    try:
        target = Path(path).resolve()
        mounts = []
        for line in Path("/proc/mounts").read_text().splitlines():
            source, mount = (
                re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), s)
                for s in line.split()[:2]
            )
            if target.is_relative_to(mount):
                mounts.append((Path(mount), source))
        if mounts:
            mountpoint, source = max(reversed(mounts), key=lambda m: len(m[0].parts))
            if source.startswith("/dev/"):
                stat = Path("/sys/class/block") / Path(source).resolve().name / "stat"
                if stat.is_file():
                    return stat
                dev = mountpoint.stat().st_dev
                stat = (
                    Path("/sys/dev/block") / f"{os.major(dev)}:{os.minor(dev)}"
                ).resolve() / "stat"
                if stat.is_file():
                    return stat
    except (OSError, ValueError):
        pass
    return None


def block_device_io_bytes(path):
    stat = block_device_stat(path)
    if stat is not None:
        try:
            fields = stat.read_text().split()
            return int(fields[2]) * 512, int(fields[6]) * 512
        except (IndexError, OSError, ValueError):
            pass
    return None


def rss_bytes() -> int:
    statm = Path("/proc/self/statm")
    if statm.is_file():
        return int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage if sys.platform == "darwin" else usage * 1024


def memory_evidence() -> dict[str, int]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return {}
    fields = {
        "MemTotal",
        "MemFree",
        "MemAvailable",
        "Buffers",
        "Cached",
        "Dirty",
        "Writeback",
    }
    out: dict[str, int] = {}
    for line in meminfo.read_text().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key in fields:
            out[key] = int(value.split()[0]) * 1024
    return out


def checkpoint_residency(checkpoint: str | Path) -> dict[str, Any]:
    """Probe client guest page-cache residency via fincore/mincore without faulting data."""
    root = Path(checkpoint)
    files = checkpoint_files(root)
    command = ["fincore", "--json", "--bytes", "--output", "PAGES,SIZE,RES,FILE"]
    rows: list[dict[str, Any]] = []
    if files:
        command += [str(file.resolve()) for file in files]
        result = subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=60
        )
        raw = json.loads(result.stdout)["fincore"]
        if len(raw) != len(files):
            raise RuntimeError("fincore did not report every checkpoint file")
        page_size = os.sysconf("SC_PAGE_SIZE")
        for file, row in zip(files, raw, strict=True):
            if Path(row["file"]).resolve() != file.resolve():
                raise RuntimeError(
                    "fincore file order differs from checkpoint inventory"
                )
            size = int(row["size"])
            pages = (size + page_size - 1) // page_size
            resident = int(row["pages"])
            rows.append(
                {
                    "path": file.relative_to(root).as_posix(),
                    "size": size,
                    "pages": pages,
                    "resident_pages": resident,
                    "resident_bytes": int(row["res"]),
                    "resident_percent": 100 * resident / pages if pages else 0.0,
                    "data_file": file.name.endswith(DATA_SUFFIXES),
                }
            )
    data = [row for row in rows if row["data_file"]]
    data_pages = sum(int(row["pages"]) for row in data)
    data_resident_pages = sum(int(row["resident_pages"]) for row in data)
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "method": "fincore/mincore",
        "checkpoint": str(root.resolve()),
        "directory_exists": root.exists(),
        "empty": not files,
        "files": rows,
        "command": command if files else None,
        "near_zero_data_residency": (
            all(float(row["resident_percent"]) <= 0.1 for row in data) if data else None
        ),
        "near_zero_threshold_percent": 0.1,
        "memory_bytes": memory_evidence(),
        "data_resident_percent": (
            100 * data_resident_pages / data_pages if data_pages else None
        ),
        "fully_warm_data_residency": (
            all(float(row["resident_percent"]) >= 99 for row in data)
            if data_pages
            else False
        ),
        "warm_threshold_percent": 99,
        "limitation": "Guest page cache only; server-side caching is neither controlled nor observed",
    }


def advise_evict_checkpoint(path: str | Path) -> dict[str, Any]:
    """Best-effort POSIX_FADV_DONTNEED eviction scoped to this checkpoint directory."""
    files: list[str] = []
    root = Path(path)
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        raise OSError("POSIX_FADV_DONTNEED unavailable")
    for file in checkpoint_files(root):
        with file.open("rb") as stream:
            os.fsync(stream.fileno())
            fadvise(stream.fileno(), 0, 0, dontneed)
        files.append(file.relative_to(root).as_posix())
    return {"method": "POSIX_FADV_DONTNEED", "files": files, "guaranteed_cold": False}


def measure_call(
    call: Callable[[], T], checkpoint_bytes: int | None = None
) -> tuple[T, dict[str, Any]]:
    """Time a callable while sampling process RSS at 10 ms and collecting rusage deltas."""
    del checkpoint_bytes
    stop = threading.Event()
    peak = [rss_bytes()]

    def sample() -> None:
        while not stop.wait(0.01):
            peak[0] = max(peak[0], rss_bytes())

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    before_usage = resource.getrusage(resource.RUSAGE_SELF)
    before_io = proc_io()
    before_rss = rss_bytes()
    started = perf_counter()
    try:
        value = call()
    finally:
        seconds = max(perf_counter() - started, 1e-9)
        after_usage = resource.getrusage(resource.RUSAGE_SELF)
        after_io = proc_io()
        after_rss = rss_bytes()
        stop.set()
        sampler.join()
    peak[0] = max(peak[0], before_rss, after_rss)
    fields = (
        "ru_utime",
        "ru_stime",
        "ru_minflt",
        "ru_majflt",
        "ru_nvcsw",
        "ru_nivcsw",
        "ru_inblock",
        "ru_oublock",
    )
    counters = {
        key: getattr(after_usage, key) - getattr(before_usage, key) for key in fields
    }
    maxrss_bytes = (
        after_usage.ru_maxrss
        if sys.platform == "darwin"
        else after_usage.ru_maxrss * 1024
    )
    return value, {
        "seconds": seconds,
        "resource_delta": counters,
        "cpu_seconds": counters["ru_utime"] + counters["ru_stime"],
        "average_cpu_cores": (counters["ru_utime"] + counters["ru_stime"]) / seconds,
        "proc_io_delta": {
            key: after_io.get(key, 0) - before_io[key] for key in before_io
        },
        "rss_start_bytes": before_rss,
        "rss_end_bytes": after_rss,
        "sampled_peak_rss_bytes": peak[0],
        "rss_sample_interval_ms": 10,
        "process_high_water_rss_bytes": maxrss_bytes,
    }


def sample_pss(fd):
    import select

    peak = 0
    with os.fdopen(fd) as rollup:
        while True:
            rollup.seek(0)
            for line in rollup:
                if line.startswith("Pss:"):
                    peak = max(peak, int(line.split()[1]) * 1024)
                    break
            if select.select([sys.stdin], [], [], 0.05)[0]:
                break
    print(peak)


def cold(path):
    method = "unavailable"
    rows = []
    error = None
    try:
        for file in checkpoint_files(path):
            rows.append(
                {
                    "path": str(file.relative_to(path)),
                    "size": file.stat().st_size,
                    "resident_bytes": None,
                    "resident_percent": None,
                    "data_file": file.name.endswith(DATA_SUFFIXES),
                }
            )
        method = advise_evict_checkpoint(path)["method"]
        rows = checkpoint_residency(path)["files"]
        if not any(r["data_file"] for r in rows):
            raise ValueError("no checkpoint payload files")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        error = f"{type(exc).__name__}: {exc}"

    def maximum(payload):
        return max(
            (
                r["resident_percent"]
                for r in rows
                if r["data_file"] == payload and r["resident_percent"] is not None
            ),
            default=None,
        )

    payload_max = maximum(True)
    verified = (
        error is None
        and payload_max is not None
        and all(
            r["resident_percent"] is not None and 0 <= r["resident_percent"] <= 0.1
            for r in rows
            if r["data_file"]
        )
    )
    return {
        "cold_scope": "client_only" if verified else "unverified",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "eviction_method": method,
        "files": rows,
        "error": error,
        "max_resident_percent": payload_max,
        "metadata_max_resident_percent": maximum(False),
        "client_cold_verified": verified,
    }


if __name__ == "__main__":
    sample_pss(int(sys.argv[1]))
