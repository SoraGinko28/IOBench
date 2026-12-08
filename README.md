# AI Storage Bench — Checkpoint

Measure durable checkpoint saves, cold reads and distributed resharding with synthetic model and optimizer tensors. Model construction and capacity planning work offline. Each load checks the received bytes at their global tensor coordinates.

Install with Python 3.12 and PyTorch 2.14 or newer.

```sh
python -m pip install .
asb-ckpt plan --suite standard-v1-L0 --target-root ./checkpoints --output-dir ./results
asb-ckpt run --plan ./results/plan.json --local-work-dir ./scratch
asb-ckpt score --run-dir ./results
```

Native PyTorch DCP is the default. To enable GDCP, install the gdtensor distribution from the compatible FSDP2 branch (tested revision `de63793`) and install `.[gdcp]`. Select it with `plan --engine gdcp` or in a suite file.

See the [operator manual](docs/MANUAL.md) for preflight, layouts, measurements and scoring.
