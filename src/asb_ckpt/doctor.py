import json
import os
import platform
import re
import shutil
import socket
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import torch

from .cache_control import checkpoint_residency, cold
from .engines import engine
from .schemas import DoctorReport, HostsConfig, now, write
from .storage_adapters import load_storage_hook

_HOST_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.:@_-]*")
_IFNAME_RE = re.compile(r"[A-Za-z0-9._:-]+")


def load_hosts(value):
    """Parse HostsConfig JSON (Appendix B) or legacy comma/whitespace host lists."""
    path = Path(value)
    if path.is_file():
        raw_text = path.read_text().strip()
        if path.suffix == ".json" or raw_text.startswith("{"):
            data = json.loads(raw_text)
            HostsConfig.parse(data)
            port_range = data["rdzv_port_range"]
            if (
                not isinstance(port_range, dict)
                or set(port_range) != {"min", "max"}
                or not all(isinstance(v, int) for v in port_range.values())
                or not (1 <= port_range["min"] <= port_range["max"] <= 65535)
            ):
                raise ValueError("invalid rdzv_port_range in hosts.json")
            if not _HOST_RE.fullmatch(data["master_addr"]):
                raise ValueError("invalid master_addr in hosts.json")
            nodes = data["nodes"]
            if not nodes:
                raise ValueError("hosts.json must contain at least one node")
            for entry in nodes:
                if not isinstance(entry, dict):
                    raise TypeError("each node in hosts.json must be an object")
                for key in ("hostname", "ip", "ifname", "local_work_dir"):
                    if not isinstance(entry.get(key), str) or not entry[key]:
                        raise ValueError(f"node.{key} must be a nonempty string")
                if not _HOST_RE.fullmatch(entry["hostname"]) or not _HOST_RE.fullmatch(
                    entry["ip"]
                ):
                    raise ValueError("invalid node hostname or ip in hosts.json")
                if not _IFNAME_RE.fullmatch(entry["ifname"]):
                    raise ValueError("invalid node ifname in hosts.json")
                cap = entry.get("max_local_ranks")
                if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
                    raise ValueError("node.max_local_ranks must be a positive integer")
            return data
        values = raw_text.split()
    else:
        values = [v.strip() for v in str(value).split(",") if v.strip()]
    if not values or not all(_HOST_RE.fullmatch(v) for v in values):
        raise ValueError("invalid host list")
    return {
        "schema_version": "1.0",
        "master_addr": values[0],
        "rdzv_port_range": {"min": 29500, "max": 29600},
        "nodes": [
            {
                "hostname": h,
                "ip": h,
                "ifname": "",
                "max_local_ranks": None,
                "local_work_dir": "",
            }
            for h in values
        ],
    }


def hosts(value):
    return [entry["ip"] for entry in load_hosts(value)["nodes"]]


def doctor(a):
    checks = []

    def check(name, fn):
        try:
            detail = fn()
            checks.append({"name": name, "status": "pass", "detail": str(detail)})
        except Exception as exc:  # noqa: BLE001 - translate extension failures at the API boundary
            checks.append({"name": name, "status": "fail", "detail": str(exc)})

    def require(v, msg):
        if not v:
            raise ValueError(msg)
        return msg

    target, work = Path(a.target_root).resolve(), Path(a.local_work_dir).resolve()
    check("python", platform.python_version)
    check("torch", lambda: torch.__version__)

    def engine_version(name):
        impl = engine(name)
        if name == "dcp":
            return f"{type(impl).__name__} (torch {torch.__version__})"
        from importlib.metadata import PackageNotFoundError, version

        import gdcp

        try:
            revision = version("gdtensor")
        except PackageNotFoundError:
            revision = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(Path(gdcp.__file__).parent),
                    "rev-parse",
                    "--short",
                    "HEAD",
                ],
                text=True,
            ).strip()
        return f"{type(impl).__name__} {revision}"

    for name in ("dcp", "gdcp") if a.engine == "all" else (a.engine,):
        check(name, lambda name=name: engine_version(name))
    check("adapter", lambda: load_storage_hook(a.storage_adapter).name)
    check(
        "target_root",
        lambda: require(not target.is_mount(), "target must be below mount root"),
    )
    for d in (work, target):
        check("directory", lambda d=d: d.mkdir(parents=True, exist_ok=True))
    check(
        "devices",
        lambda: require(
            a.allow_same_fs or target.stat().st_dev != work.stat().st_dev,
            "separate devices required unless --allow-same-fs",
        ),
    )

    def probe():
        data = os.urandom(1 << 20)
        with TemporaryFile(dir=target) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.seek(0)
            require(f.read() == data, "1 MiB verification")
        return "1 MiB verified"

    check("target_io", probe)
    checks.append(
        {
            "name": "fincore",
            "status": "pass" if shutil.which("fincore") else "warn",
            "detail": str(shutil.which("fincore")),
        }
    )
    if platform.system() == "Linux" and shutil.which("fincore"):

        def fincore_control():
            with TemporaryDirectory(dir=target) as directory:
                file = Path(directory) / "control.distcp"
                with file.open("wb") as stream:
                    stream.write(os.urandom(1 << 20))
                    stream.flush()
                    os.fsync(stream.fileno())
                warm = checkpoint_residency(directory)["files"][0]["resident_percent"]
                require(warm > 0, f"warm control failed: {warm}% resident")
                result = cold(directory)
                require(
                    result["client_cold_verified"], f"cold control failed: {result}"
                )
                return f"warm={warm}%, cold={result['max_resident_percent']}%"

        check("fincore_control", fincore_control)
    if a.hosts:
        cfg = None

        def parse_hosts():
            nonlocal cfg
            cfg = load_hosts(a.hosts)
            return f"{len(cfg['nodes'])} nodes (master {cfg['master_addr']})"

        check("hosts_config", parse_hosts)
        if cfg is not None:
            for entry in cfg["nodes"]:
                target_host = entry["ip"] or entry["hostname"]
                label = entry["hostname"]
                check(
                    label,
                    lambda target_host=target_host: subprocess.check_output(
                        [
                            "ssh",
                            "-oBatchMode=yes",
                            "-oConnectTimeout=5",
                            target_host,
                            "hostname",
                        ],
                        text=True,
                        timeout=10,
                    ).strip(),
                )
    report = DoctorReport(
        now(), all(c["status"] != "fail" for c in checks), checks
    ).json()
    if a.output:
        write(a.output, report)
    return report


def node(path):
    from .cache_control import memory_evidence
    from .storage_adapters import mount_profile

    ram = memory_evidence().get("MemTotal")
    if ram is None and platform.system() == "Darwin":
        ram = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
    return {
        "hostname": socket.gethostname(),
        "os": platform.system(),
        "kernel": platform.release(),
        "cpu_cores": os.cpu_count(),
        "ram_gib": ram / (1 << 30) if ram else None,
        "nic": [n for _, n in socket.if_nameindex()],
        "fincore_available": bool(shutil.which("fincore")),
        "target_mount": mount_profile(path),
    }
