from dataclasses import dataclass
from inspect import signature
from typing import Any

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    parallelize_module,
)

try:
    from torch.distributed.fsdp import fully_shard
except ImportError:  # PyTorch 2.5
    from torch.distributed._composable.fsdp import fully_shard

from .model_builder import DTYPES, model_from_config
from .models import load_model_config

# Newer PyTorch can build the meta optimizer layout without source-rank traffic.
_LOCAL_SOURCE = (
    {"src_data_rank": None}
    if "src_data_rank" in signature(distribute_tensor).parameters
    else {}
)


@dataclass(frozen=True)
class ParallelSpec:
    """Resolved 1D/2D/3D mesh dimensions and sharding policies."""

    layout: str
    world_size: int
    dp_replicate: int
    dp_shard: int
    tp: int
    tp_style: str | None
    placement_policy: str

    @property
    def mesh_shape(self) -> tuple[int, ...]:
        dims = []
        if self.dp_replicate > 1:
            dims.append(self.dp_replicate)
        dims.append(self.dp_shard)
        if self.tp > 1:
            dims.append(self.tp)
        return tuple(dims)

    @property
    def mesh_dim_names(self) -> tuple[str, ...]:
        names = []
        if self.dp_replicate > 1:
            names.append("replica")
        names.append("dp")
        if self.tp > 1:
            names.append("tp")
        return tuple(names)


def parse_mesh_arg(text: str) -> tuple[int | None, int | None, int | None]:
    """Parse `--mesh` in `RxDxT`, `DxT`, or `dp_replicate=R,dp_shard=D,tp=T` form."""
    raw = text.strip()
    if "=" in raw:
        dp_rep = dp_shd = tp = None
        for part in raw.split(","):
            key, _, val = part.partition("=")
            key, val = key.strip().lower(), val.strip()
            if not val:
                raise ValueError(f"Invalid --mesh segment: {part!r}")
            num = int(val)
            if key in ("r", "rep", "replica", "dp_replicate"):
                dp_rep = num
            elif key in ("d", "dp", "shard", "dp_shard"):
                dp_shd = num
            elif key in ("t", "tp"):
                tp = num
            else:
                raise ValueError(f"Unknown --mesh dimension name: {key!r}")
        return dp_rep, dp_shd, tp
    parts = [
        int(p.strip()) for p in raw.lower().replace(",", "x").split("x") if p.strip()
    ]
    if len(parts) == 1:
        return 1, parts[0], 1
    if len(parts) == 2:
        return 1, parts[0], parts[1]
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    raise ValueError(
        f"Invalid --mesh value {text!r}; expected 1 to 3 integer dimensions"
    )


def resolve_parallel_spec(
    layout: str,
    world: int,
    *,
    dp_replicate: int | None = None,
    dp_shard: int | None = None,
    tp: int | None = None,
    mesh: str | None = None,
    tp_style: str = "auto",
    placement_policy: str = "auto",
) -> ParallelSpec:
    """Resolve explicit or layout-default mesh dimensions and validate divisibility."""
    if world < 1:
        raise ValueError("ranks/world_size must be positive")
    if mesh:
        m_rep, m_dp, m_tp = parse_mesh_arg(mesh)
        if dp_replicate is None:
            dp_replicate = m_rep
        if dp_shard is None:
            dp_shard = m_dp
        if tp is None:
            tp = m_tp

    if any(value is not None and value < 1 for value in (dp_replicate, dp_shard, tp)):
        raise ValueError("Mesh dimensions must be positive")
    explicit = any(v is not None for v in (dp_replicate, dp_shard, tp))
    if not explicit:
        if layout in ("fsdp", "placement"):
            r, d, t = 1, world, 1
        elif layout == "hsdp":
            if world % 2:
                raise ValueError(
                    "hsdp requires an even rank count (or specify --dp-replicate)"
                )
            r, d, t = 2, world // 2, 1
        elif layout in ("dp-tp-same", "dp-tp-different", "dp-tp-mixed"):
            if world % 2:
                raise ValueError(
                    f"{layout} requires ranks divisible by 2 (or specify --tp)"
                )
            r, d, t = 1, world // 2, 2
        elif layout in ("hsdp-tp", "hsdp-tp-mixed"):
            if world % 4:
                raise ValueError(
                    f"{layout} requires ranks divisible by 4 (or specify --dp-replicate/--tp)"
                )
            r, d, t = 2, world // 4, 2
        else:
            raise ValueError(f"Unknown layout: {layout!r}")
    else:
        default_rep = 2 if layout in ("hsdp", "hsdp-tp", "hsdp-tp-mixed") else 1
        default_tp = (
            2
            if layout
            in (
                "dp-tp-same",
                "dp-tp-different",
                "dp-tp-mixed",
                "hsdp-tp",
                "hsdp-tp-mixed",
            )
            else 1
        )
        r = dp_replicate if dp_replicate is not None else default_rep
        t = tp if tp is not None else default_tp
        if dp_shard is not None:
            d = dp_shard
            if (
                dp_replicate is None
                and tp is None
                and r * d * t != world
                and world % d == 0
            ):
                r, t = 1, world // d if default_tp > 1 else 1
                if r * d * t != world:
                    r, t = world // d, 1
        else:
            if world % (r * t) != 0:
                raise ValueError(
                    f"world_size ({world}) is not divisible by dp_replicate ({r}) * tp ({t})"
                )
            d = world // (r * t)

    if r < 1 or d < 1 or t < 1:
        raise ValueError(
            f"Mesh dimensions must be positive: (replica={r}, dp={d}, tp={t})"
        )
    if r * d * t != world:
        raise ValueError(
            f"Mesh product dp_replicate({r}) * dp_shard({d}) * tp({t}) = {r * d * t} "
            f"does not match world_size ({world})"
        )

    if tp_style == "auto":
        if t == 1:
            resolved_tp_style = None
        elif layout == "dp-tp-different":
            resolved_tp_style = "rowwise"
        elif layout in ("dp-tp-mixed", "hsdp-tp-mixed"):
            resolved_tp_style = "mixed"
        else:
            resolved_tp_style = "colwise"
    else:
        resolved_tp_style = tp_style if t > 1 else None

    if placement_policy == "auto":
        resolved_placement = "shard1" if layout == "placement" else "default"
    else:
        resolved_placement = placement_policy

    return ParallelSpec(
        layout=layout,
        world_size=world,
        dp_replicate=r,
        dp_shard=d,
        tp=t,
        tp_style=resolved_tp_style,
        placement_policy=resolved_placement,
    )


def _tp_plan(model: torch.nn.Module, tp_size: int, style: str) -> dict:
    """Build a safe PyTorch TP plan skipping tied weights and non-divisible dims."""
    aliases: dict[int, list[str]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    tied = {name for names in aliases.values() if len(names) > 1 for name in names}
    plan: dict[str, Any] = {}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if f"{name}.weight" in tied:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if style == "rowwise":
            use_rowwise = True
        elif style == "mixed":
            use_rowwise = leaf in ("o_proj", "down_proj")
        else:
            use_rowwise = False
        if use_rowwise:
            if module.in_features % tp_size == 0:
                plan[name] = RowwiseParallel()
        else:
            if module.out_features % tp_size == 0:
                plan[name] = ColwiseParallel()
    return plan


def _placement_fn(model: torch.nn.Module, policy: str, dp_shard: int):
    if policy == "default":
        return None
    if policy == "shard1":

        def placement(parameter):
            if parameter.ndim > 1 and parameter.shape[1] % dp_shard == 0:
                return Shard(1)
            return None

        return placement
    if policy == "mixed-o-proj":
        o_proj_ids = {
            id(param)
            for name, param in model.named_parameters()
            if name.endswith("o_proj.weight")
        }

        def placement(parameter):
            if (
                id(parameter) in o_proj_ids
                and parameter.ndim > 1
                and parameter.shape[1] % dp_shard == 0
            ):
                return Shard(1)
            return None

        return placement
    raise ValueError(f"Unknown placement policy: {policy!r}")


def _build_model(model_spec, pspec, device, state):
    """Shard on meta before materializing local storage on the target device."""
    if device not in ("meta", "cpu", "cuda"):
        raise ValueError(f"Unsupported device: {device}")
    configuration = load_model_config(model_spec)
    world = pspec.world_size

    with torch.device("meta"):
        model = model_from_config(configuration, DTYPES[model_spec.dtype])
    model.eval()

    mesh = DeviceMesh(
        "cuda" if device == "cuda" else "cpu",
        torch.arange(world).reshape(pspec.mesh_shape),
        mesh_dim_names=pspec.mesh_dim_names,
    )
    if pspec.tp > 1:
        plan = _tp_plan(model, pspec.tp, pspec.tp_style or "colwise")
        if plan:
            parallelize_module(model, mesh["tp"], plan)
        dp_mesh = mesh["replica", "dp"] if pspec.dp_replicate > 1 else mesh["dp"]
    else:
        dp_mesh = mesh

    placement = _placement_fn(model, pspec.placement_policy, pspec.dp_shard)
    shard_options = {}
    if placement is not None:
        if "shard_placement_fn" not in signature(fully_shard).parameters:
            raise ValueError(
                "This placement policy requires FSDP2 shard_placement_fn support"
            )
        shard_options["shard_placement_fn"] = placement
    fully_shard(model, mesh=dp_mesh, **shard_options)

    if device != "meta":
        target = (
            torch.device("cuda", torch.cuda.current_device())
            if device == "cuda"
            else torch.device("cpu")
        )
        model.to_empty(device=target)
    optimizer = None
    if state != "model":
        optimizer = (
            torch.optim.AdamW(model.parameters(), lr=0.001)
            if state in ("adamw", "adamw-master")
            else torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        )
        for parameter in model.parameters():
            if state == "adamw":
                optimizer.state[parameter] = {
                    "step": torch.tensor(7.0, device="cpu"),
                    "exp_avg": torch.empty_like(parameter, dtype=torch.float32),
                    "exp_avg_sq": torch.empty_like(parameter, dtype=torch.float32),
                }
            elif state == "adamw-master":
                optimizer.state[parameter] = {
                    "step": torch.tensor(7.0, device="cpu"),
                    "master_param": torch.empty_like(parameter, dtype=torch.float32),
                    "exp_avg": torch.empty_like(parameter, dtype=torch.float32),
                    "exp_avg_sq": torch.empty_like(parameter, dtype=torch.float32),
                }
            else:
                if state == "flat":
                    # Flattening a column shard yields disjoint global intervals.
                    # Give the 1-D optimizer slot an explicit contiguous layout.
                    flat = torch.empty(
                        parameter.numel(), dtype=parameter.dtype, device="meta"
                    )
                    placements = [
                        Replicate() if name == "replica" else Shard(0)
                        for name in mesh.mesh_dim_names
                    ]
                    value = distribute_tensor(flat, mesh, placements, **_LOCAL_SOURCE)
                    if device != "meta":
                        value = DTensor.from_local(
                            torch.empty_like(value.to_local(), device=target),
                            mesh,
                            placements,
                            shape=value.shape,
                            stride=value.stride(),
                            run_check=False,
                        )
                else:
                    value = torch.empty_like(parameter)
                optimizer.state[parameter] = {"momentum_buffer": value}
    return model, optimizer


def checkpoint_state(model, optimizer, *, extra_state=None):
    state = {"model": model}
    if optimizer is not None:
        state["optimizer"] = optimizer
    if extra_state is not None:
        state["extra_state"] = extra_state
    return state
