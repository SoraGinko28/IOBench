import hashlib
import json
import os
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import get_args, get_origin


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(obj):
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            json.dump(obj, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(kw_only=True)
class Contract:
    schema_version: str = "1.0"

    def __post_init__(self):
        if self.schema_version != "1.0":
            raise ValueError("Unsupported schema_version")

        for spec in fields(self):
            value = getattr(self, spec.name)
            types = get_args(spec.type) if get_origin(spec.type) else spec.type
            if not isinstance(value, types):
                raise TypeError(
                    f"{type(self).__name__}.{spec.name} has an invalid type"
                )

    @classmethod
    def parse(cls, data):
        if data.get("schema_version") != "1.0":
            raise ValueError("Unsupported or missing schema_version")
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})

    def json(self):
        return asdict(self)


@dataclass
class DoctorReport(Contract):
    checked_at: str
    ok: bool
    checks: list


@dataclass
class PlanSpec(Contract):
    run_id: str
    suite: str
    division: str
    target_root: str
    cases: list
    estimated_peak_bytes: int
    budget_ok: bool


@dataclass
class SystemProfile(Contract):
    run_id: str
    captured_at: str
    storage_adapter: str
    software: dict
    nodes: list


@dataclass
class SummaryReport(Contract):
    run_id: str
    reports: dict
    flow_summary: dict = field(default_factory=dict)
    file_hashes: dict = field(default_factory=dict)
    cross_device_verify: dict = field(default_factory=dict)


@dataclass
class RawCaseReport(Contract):
    run_id: str
    case_id: str
    repeat: int
    step_hash: str
    phases: list
    byte_verified: bool
    verification_mode: str
    wall_s: float
    rank_p50_s: float
    rank_p95_s: float
    rank_max_s: float
    moved_bytes: int
    end_to_end_gib_s: float
    storage_payload_gib_s: float | None
    stages: dict
    cold_evidence: dict
    checkpoint_bytes: int
    file_count: int
    peak_vm_pss_gib: float | None
    delete_s: float | None
    storage_hook_metrics: dict
    flow_telemetry: dict
    device: str = "meta"
    file_hashes: dict | None = None
    cross_device_verify: dict | None = None


@dataclass
class ScorecardReport(Contract):
    run_id: str
    validity: str
    gates: dict
    metrics: dict
    warnings: list
    flow_summary: dict = field(default_factory=dict)
    file_hashes: dict = field(default_factory=dict)
    cross_device_verify: dict = field(default_factory=dict)


@dataclass
class CompareReport(Contract):
    comparable: bool
    overall: dict
    cases: dict
    differences: dict
    phase_deltas: dict = field(default_factory=dict)
    file_hash_comparison: dict = field(default_factory=dict)


@dataclass
class HostsConfig(Contract):
    master_addr: str
    rdzv_port_range: dict
    nodes: list


@dataclass
class SlaPolicy(Contract):
    tiers: list | dict = field(
        default_factory=lambda: [
            {
                "tier": "tiny / 1 ranks",
                "max_save_s": 30.0,
                "max_cold_load_s": 30.0,
                "max_reshard_s": 60.0,
                "max_delete_s": 15.0,
            },
            {
                "tier": "tiny / 2 ranks",
                "max_save_s": 30.0,
                "max_cold_load_s": 30.0,
                "max_reshard_s": 60.0,
                "max_delete_s": 15.0,
            },
            {
                "tier": "7b / 4 ranks",
                "max_save_s": 120.0,
                "max_cold_load_s": 120.0,
                "max_reshard_s": 180.0,
                "max_delete_s": 30.0,
            },
            {
                "tier": "8b / 8 ranks",
                "max_save_s": 120.0,
                "max_cold_load_s": 120.0,
                "max_reshard_s": 180.0,
                "max_delete_s": 30.0,
            },
            {
                "tier": "32b / 8 ranks",
                "max_save_s": 240.0,
                "max_cold_load_s": 240.0,
                "max_reshard_s": 360.0,
                "max_delete_s": 60.0,
            },
            {
                "tier": "70b / 64 ranks",
                "max_save_s": 300.0,
                "max_cold_load_s": 300.0,
                "max_reshard_s": 450.0,
                "max_delete_s": 60.0,
            },
            {
                "tier": "110b / 64 ranks",
                "max_save_s": 450.0,
                "max_cold_load_s": 450.0,
                "max_reshard_s": 600.0,
                "max_delete_s": 90.0,
            },
            {
                "tier": "kimi-k2 / 64 ranks",
                "max_save_s": 600.0,
                "max_cold_load_s": 600.0,
                "max_reshard_s": 900.0,
                "max_delete_s": 120.0,
            },
        ]
    )


@dataclass
class CliError(Contract):
    code: str
    detail: str


@dataclass
class MetricDelta:
    a: float
    b: float
    delta_percent: float | None
