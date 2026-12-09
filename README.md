# AI Storage Bench — Checkpoint

## Quickstart (Out-of-the-Box)

Install IOBench with Python 3.10+ for the default native PyTorch DCP engine.

```sh
pip install git+https://github.com/SoraGinko28/IOBench.git
asb-ckpt bench --target-root /mnt/target/ckpt --output-dir ./out
```

To benchmark optimized GDCP, install the optional engine and select it on the command line.

```sh
pip install "asb-ckpt[gdcp] @ git+https://github.com/SoraGinko28/IOBench.git"
asb-ckpt bench --engine gdcp --target-root /mnt/target/ckpt --output-dir ./out
```

From a checkout, `pip install ".[gdcp]"` installs both engines. The GDCP extra pins `v0.2.0`, which includes FSDP2 and Megatron checkpoint adapters. The runtime includes the Phase 1 and Phase 2 planning optimizations, O(1) optimizer mesh indexing, and reuse of validated load plans. The DCP backend supports zero-copy reads and parallel streaming writes (upstream PRs #17 and #18).

To run in Docker from the checkout, mount your storage device and a report directory.

```sh
docker build -t iobench . && docker run --rm -v /mnt/target:/target -v "$PWD/out:/out" iobench bench --target-root /target/ckpt --output-dir /out
```

The default suite writes and reads a tiny checkpoint with one rank and verifies its bytes. Use a target below a storage mount on a different filesystem from the system temp directory. For a laptop smoke test, add `--allow-same-fs --allow-unverified-cold`. Production scores require cold-read evidence by default.

The command prints the JSON scorecard to stdout. Open `out/scorecard.md` for a human-readable report or use `out/scorecard.json` for scores and validity gates. `out/summary.json` aggregates the cases, and `out/raw/*.json` contains the per-repeat measurements. Preflight, the plan and the system profile are also saved in `out/`.

IOBench measures durable checkpoint saves, cold reads and distributed resharding with synthetic model and optimizer tensors. Model construction and capacity planning work offline. See the [operator manual](docs/MANUAL.md) for layouts, measurements and scoring.
