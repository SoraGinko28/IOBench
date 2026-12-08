import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter

import numpy as np

from .patterns import fill_prng


class ExclusiveTimer:
    """Nested exclusive-time stack timer guaranteeing sum(totals) <= wall time."""

    def __init__(self):
        self._stack: list[list] = []
        self.totals: dict[str, float] = {}

    @contextmanager
    def track(self, bucket: str):
        now = perf_counter()
        if self._stack:
            parent_bucket, started = self._stack[-1]
            if parent_bucket is not None:
                self.totals[parent_bucket] = (
                    self.totals.get(parent_bucket, 0.0) + now - started
                )
        frame = [bucket, now]
        self._stack.append(frame)
        try:
            yield
        finally:
            done = perf_counter()
            self._stack.pop()
            self.totals[bucket] = self.totals.get(bucket, 0.0) + done - frame[1]
            if self._stack:
                self._stack[-1][1] = done

    @contextmanager
    def pause(self):
        """Temporarily suspend the innermost bucket (e.g. during an accessor callback)."""
        if not self._stack:
            yield
            return
        now = perf_counter()
        frame = self._stack.pop()
        top_bucket, started = frame
        if top_bucket is not None:
            self.totals[top_bucket] = self.totals.get(top_bucket, 0.0) + now - started
        if self._stack:
            self._stack[-1][1] = now
        try:
            yield
        finally:
            done = perf_counter()
            if self._stack:
                parent_bucket, parent_started = self._stack[-1]
                if parent_bucket is not None:
                    self.totals[parent_bucket] = (
                        self.totals.get(parent_bucket, 0.0) + done - parent_started
                    )
            frame[1] = done
            self._stack.append(frame)


def instrument(obj, method, totals, key):
    original = getattr(obj, method)

    @wraps(original)
    def measured(*args, **kwargs):
        start = perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            totals[key] = totals.get(key, 0.0) + perf_counter() - start

    setattr(obj, method, measured)


def _init_probe(barrier):
    global _aligned
    _aligned = barrier


def _probe_worker(index, size, sink_dir):
    from .cache_control import cold

    data = memoryview(bytearray(size))
    # First-touch faults are not part of the PRNG generation ceiling.
    np.frombuffer(data, np.uint8).fill(0)
    block = min(size, 4 << 20)
    reference = memoryview(bytearray(block))
    key = str(index)
    fill_prng(reference, key)
    times = {}
    evidence = {}

    @contextmanager
    def timed(label):
        _aligned.wait()
        start = perf_counter()
        yield
        times[label] = (start, perf_counter())

    def chunks():
        for pos in range(0, size, block):
            yield pos, data[pos : pos + block]

    def emit(stream):
        for _, buf in chunks():
            if stream.write(buf) != len(buf):
                raise OSError("short probe write")

    def receive(stream):
        for _, buf in chunks():
            if stream.readinto(buf) != len(buf):
                raise OSError("short probe read")

    try:
        with timed("prng_generate"):
            for pos, buf in chunks():
                fill_prng(buf, key, pos)
        with timed("prng_verify"):
            for pos, buf in chunks():
                ref = reference[: len(buf)]
                fill_prng(ref, key, pos)
                if not np.array_equal(
                    np.frombuffer(buf, np.uint8), np.frombuffer(ref, np.uint8)
                ):
                    raise ValueError(f"probe mismatch at {pos}")
        with open(os.devnull, "wb", buffering=0) as stream, timed("devnull_emit"):
            emit(stream)
        if sink_dir:
            with (
                tempfile.TemporaryDirectory(dir=sink_dir) as directory,
                (Path(directory) / "probe.distcp").open("w+b", buffering=0) as stream,
            ):
                with timed("file_write_durable"):
                    emit(stream)
                    os.fsync(stream.fileno())
                stream.seek(0)
                with timed("file_read_warm"):
                    receive(stream)
                evidence = cold(directory)
                stream.seek(0)
                with timed("file_read_cold"):
                    if evidence["client_cold_verified"]:
                        receive(stream)
    except BaseException:
        _aligned.abort()
        raise
    return os.getpid(), times, evidence


def probe_rate(a):
    if min(a.size_mib, a.workers) < 1:
        raise ValueError("workers and size must be positive")
    n = a.size_mib << 20
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        a.workers,
        mp_context=ctx,
        initializer=_init_probe,
        initargs=(ctx.Barrier(a.workers, timeout=300),),
    ) as pool:
        futures = [
            pool.submit(_probe_worker, i, n, a.sink_dir) for i in range(a.workers)
        ]
        rows = [f.result() for f in futures]
    verified = bool(a.sink_dir) and all(e["client_cold_verified"] for _, _, e in rows)
    maxima = [e.get("max_resident_percent") for _, _, e in rows]
    rates = {}
    for k in rows[0][1]:
        span = max(t[k][1] for _, t, _ in rows) - min(t[k][0] for _, t, _ in rows)
        rates[k] = (
            n * a.workers / span / 2**30 if k != "file_read_cold" or verified else None
        )
    return {
        "size_mib_per_worker": a.size_mib,
        "workers": a.workers,
        "worker_pids": [pid for pid, _, _ in rows],
        "rates_gib_s": rates,
        "cold_verified": verified,
        "max_resident_percent": max(maxima) if None not in maxima else None,
    }
