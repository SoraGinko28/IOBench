from contextlib import ExitStack
from importlib import import_module
from unittest.mock import patch

import torch
from gdcp import FSDP2Checkpointer
from gdcp.adapters.torch_access import TorchAccessor
from gdtensor_conn.iobackend import FileIO

from ..accessor import MetaAccessor, scalar_record
from ..sharding import checkpoint_state
from ..telemetry import ExclusiveTimer

_STAGE_HOOKS = (
    # The final staged H2D copy can happen after rank_load returns.
    ("gdcp.adapters.torch_access", "TorchAccessor.finish", "accessor_s"),
    ("gdcp.adapters.fsdp2", "_component", "cpu_plan_s"),
    ("gdcp.adapters.fsdp2", "_collective", "collective_s"),
    ("gdcp.adapters.fsdp2", "_select_submesh_writers", "collective_s"),
    ("gdcp.core", "_agree", "collective_s"),
    ("gdcp.core", "_collective", "collective_s"),
    ("gdcp.core", "_prepare_save", "cpu_plan_s"),
    ("gdcp.core", "_prepare_load", "cpu_plan_s"),
    ("gdcp.core", "_prepare_load_view", "cpu_plan_s"),
    ("gdcp.core", "validate_single_writer_save", "cpu_plan_s"),
    ("gdcp.core", "rank_load_files", "cpu_plan_s"),
    ("gdcp.core", "prepare_rank_load", "cpu_plan_s"),
    ("gdcp.core", "rank_save", "cpu_plan_s"),
    ("gdcp.core", "rank_load", "cpu_plan_s"),
    ("gdcp.hf", "_save_prepare", "cpu_plan_s"),
    ("gdcp.hf", "_load_prepare", "cpu_plan_s"),
    ("gdcp.hf", "read_headers", "metadata_io_s"),
    ("gdcp.desc", "read_manifest", "metadata_io_s"),
    ("gdcp.desc", "write_manifest", "metadata_io_s"),
    ("gdcp.desc", "read_checkpoint_objects", "metadata_io_s"),
    ("gdcp.desc", "write_checkpoint_objects", "metadata_io_s"),
    ("gdcp.policy", "PerRankPolicy.plan", "cpu_plan_s"),
    ("gdcp._transaction", "DirectoryTransaction.begin", "metadata_io_s"),
    ("gdcp._transaction", "DirectoryTransaction.publish", "commit_s"),
)


def _resolve_target(module_name, attr_path):
    try:
        obj = import_module(module_name)
    except ModuleNotFoundError:
        return None, None
    parts = attr_path.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part, None)
        if obj is None:
            return None, None
    name = parts[-1]
    return (obj, name) if hasattr(obj, name) else (None, None)


class GDCP:
    def transfer(self, mode, path, model, optimizer, fmt, *, sink="check"):
        if sink not in ("check", "ring"):
            raise ValueError(f"Unsupported sink mode: {sink}")
        device = next(model.parameters()).device.type
        active = []
        timer = ExclusiveTimer()

        def factory(request):
            scalars = {
                k: scalar_record(torch.full_like(v, 7.0))
                for k, v in request.tensors.items()
                if not v.is_meta and v.ndim == 0 and k.endswith(".step")
            }
            acc = MetaAccessor(
                request,
                pattern="prng",
                sink=sink,
                scalar_values=scalars,
                timer=timer,
            )
            active.append(acc)
            return acc

        try:
            args = {"data_accessor": factory} if device == "meta" else {}
            if mode == "save":
                args["checkpoint_format"] = fmt
            engine_bytes = 0

            def timed_io(fn, key):
                def call(*call_args, **call_kwargs):
                    nonlocal engine_bytes
                    with timer.track(key):
                        result = fn(*call_args, **call_kwargs)
                        if fn.__name__ == "pread":
                            engine_bytes += len(result)
                        elif fn.__name__ == "pwrite":
                            engine_bytes += memoryview(call_args[-1]).nbytes
                        return result

                return call

            moved = 0
            accessor_method = (
                "read_to_buffer" if mode == "save" else "write_from_buffer"
            )
            transfer = getattr(TorchAccessor, accessor_method)

            def count_transfer(accessor, rng, callback):
                nonlocal moved
                moved += rng.size

                def dispatch(*args):
                    with timer.pause():
                        return callback(*args)

                with timer.track("accessor_s"):
                    return transfer(accessor, rng, dispatch)

            def timed_stage(fn, key, attr):
                def call(*call_args, **call_kwargs):
                    with timer.track(key):
                        # Count executor traffic only, not GDCP's replica digest reads.
                        if device != "meta" and attr == f"rank_{mode}":
                            with patch.object(
                                TorchAccessor, accessor_method, count_transfer
                            ):
                                return fn(*call_args, **call_kwargs)
                        return fn(*call_args, **call_kwargs)

                return call

            with ExitStack() as scope:
                for key, methods in {
                    "payload_io_s": ("pread", "pwrite"),
                    "metadata_io_s": ("identity", "create_staging"),
                    "commit_s": ("sync", "publish"),
                }.items():
                    for method in methods:
                        if hasattr(FileIO, method):
                            scope.enter_context(
                                patch.object(
                                    FileIO,
                                    method,
                                    timed_io(getattr(FileIO, method), key),
                                )
                            )
                for module_name, attr_path, bucket in _STAGE_HOOKS:
                    owner, attr = _resolve_target(module_name, attr_path)
                    if owner is not None and attr is not None:
                        scope.enter_context(
                            patch.object(
                                owner,
                                attr,
                                timed_stage(getattr(owner, attr), bucket, attr),
                            )
                        )
                getattr(FSDP2Checkpointer, mode)(
                    str(path), checkpoint_state(model, optimizer), **args
                )
            if device == "cuda":
                torch.cuda.synchronize()
            totals = dict(timer.totals)
            totals.setdefault(
                "accessor_s",
                sum(a.accessor_gen_seconds + a.accessor_check_seconds for a in active),
            )
            if mode == "load" and sink == "check":
                for accessor in active:
                    accessor.verify_coverage()
            if device == "meta":
                moved = sum(
                    a.generated_bytes if mode == "save" else a.loaded_bytes
                    for a in active
                )
            return dict(
                **totals,
                engine_bytes=engine_bytes,
                bytes=moved,
                byte_verified=(device == "meta" and mode == "load" and sink == "check"),
            )
        finally:
            for a in active:
                a.close()
