import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from .cache_control import DATA_SUFFIXES, checkpoint_files


def hash_checkpoint(path):
    start = perf_counter()
    files = sorted(checkpoint_files(path), key=lambda f: f.relative_to(path).as_posix())

    def hash_file(file):
        sha = hashlib.sha256()
        size = 0
        with file.open("rb") as stream:
            while chunk := stream.read(8 * 2**20):
                sha.update(chunk)
                size += len(chunk)
        return {
            "path": file.relative_to(path).as_posix(),
            "kind": "payload" if file.name.endswith(DATA_SUFFIXES) else "metadata",
            "size": size,
            "sha256": sha.hexdigest(),
        }

    workers = min(16, max(1, os.cpu_count() or 1), max(1, len(files)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        entries = list(pool.map(hash_file, files))
    all_tree = hashlib.sha256()
    payload_tree = hashlib.sha256()
    payload_count = payload_bytes = 0
    for entry in entries:
        line = f"{entry['path']}\0{entry['size']}\0{entry['sha256']}\n".encode()
        all_tree.update(line)
        if entry["kind"] == "payload":
            payload_tree.update(line)
            payload_count += 1
            payload_bytes += entry["size"]
    return {
        "algorithm": "sha256",
        "elapsed_s": perf_counter() - start,
        "file_count": len(entries),
        "payload_file_count": payload_count,
        "metadata_file_count": len(entries) - payload_count,
        "total_bytes": sum(e["size"] for e in entries),
        "payload_bytes": payload_bytes,
        "payload_tree_sha256": payload_tree.hexdigest(),
        "all_tree_sha256": all_tree.hexdigest(),
        "files": entries,
    }


def case_evidence(case, reports):
    """Reports are in repeat order. Preserve the latest available evidence of each kind."""
    evidence = {}
    manifests = [r["file_hashes"] for r in reports if r.get("file_hashes") is not None]
    if manifests:
        latest = manifests[-1].copy()
        if case["repeats"] > 1:
            latest["repeats_consistent"] = len(manifests) == case["repeats"] and all(
                m["all_tree_sha256"] == latest["all_tree_sha256"] for m in manifests
            )
        evidence["file_hashes"] = latest
    for r in reversed(reports):
        if r.get("cross_device_verify") is not None:
            evidence["cross_device_verify"] = r["cross_device_verify"]
            break
    return evidence
