# Checkpoint benchmark manual

## Quickstart

Install with `pip install git+https://github.com/SoraGinko28/IOBench.git` and run the default native DCP suite.

```sh
asb-ckpt bench --target-root /mnt/target/ckpt --output-dir ./out
```

For GDCP, install `pip install "asb-ckpt[gdcp] @ git+https://github.com/SoraGinko28/IOBench.git"` and add `--engine gdcp`. The extra pins GDCP `v0.2.0`, which packages the FSDP2 and Megatron adapters. This benchmark uses the FSDP2 adapter. The runtime includes Phase 1 and Phase 2 planning optimizations, indexes optimizer meshes in O(1) time, and reuses validated rank load plans between preflight and execution. For DCP-format checkpoints, upstream PR #17 adds zero-copy reads for supported layouts and PR #18 adds parallel streaming writes.

Bench runs doctor, plan, run and score. It defaults to the one-rank `standard-v1-L0` suite, the POSIX storage adapter and a temporary local work directory. Pass `--local-work-dir` to use a directory of your own. Use `--resume` with the same output directory and target to reuse the saved plan and completed repeats. The saved plan determines the workloads on resume. Doctor runs again unless you pass `--skip-doctor`. Inspect `doctor.json` if preflight fails.

The same steps can also be run individually.

Choose a target directory below the storage mount and a local work directory for worker control files. Run from the installed Python environment.

```sh
asb-ckpt doctor --target-root ./checkpoints --local-work-dir ./scratch --allow-same-fs
asb-ckpt plan --suite standard-v1-L0 --target-root ./checkpoints --output-dir ./results
asb-ckpt run --plan ./results/plan.json --local-work-dir ./scratch
asb-ckpt score --run-dir ./results
```

The same-filesystem override is useful for a laptop. If the OS cannot verify cold residency, the scorecard records INVALID for small reads. For an explicitly labeled development score, pass `--allow-unverified-cold`.

## Commands

| Command | Required arguments | Optional arguments |
|---|---|---|
| bench | --target-root, --output-dir | Options from doctor, plan, run and score, plus --skip-doctor |
| doctor | --target-root, --local-work-dir | --engine dcp/gdcp/all, --hosts, --storage-adapter, --allow-same-fs, --output |
| plan | --suite, --target-root, --output-dir | --engine dcp/gdcp, --ranks, --device meta/cpu/cuda, --sink check/ring, --division standard/custom, --storage-budget-gib |
| run | --plan, --local-work-dir | --hosts, --storage-adapter, --resume, --keep-checkpoints, --output-dir, --record-file-hashes, --cross-verify-device |
| score | --run-dir | --baseline, --sla-config, --allow-unverified-cold |
| compare | --run-a, --run-b | --output |
| probe-rate | | --size-mib (256), --workers (1), --sink-dir |

Doctor performs a one-MiB sync and readback on the target. Plan writes estimates without creating checkpoints. Its disk budget assumes sequential deletion. Keeping checkpoints requires capacity for the sum of all retained repeats. Run writes a profile, per-repeat raw records and a summary. A resume uses the run ID and step hash to match completed repeats. Score can run on a copied report directory after payloads have been deleted. Compare defaults to writing compare.json under run B. It requires matching workloads and complete scorecards, not matching case labels; engine, format and storage can differ. Checked loads must verify each local tensor's bytes; ring cases and scorecards containing them are labeled `performance_only` even when their performance gates pass.

Use `run --record-file-hashes` to read the saved files in parallel before load eviction. Each raw report records the relative path, size and SHA-256 of every file, plus separate tree hashes for payloads and for all files. Metadata can vary between saves. `compare` shows how many files match and lists differing paths in `compare.json`.

Use `run --cross-verify-device cpu` (also accepts `meta` or `cuda`) to load the same checkpoint once more with the checked sink after all benchmark phases. Hashing and the extra load are outside the scored phases. A failed or short verification load fails the byte correctness gate. If the worker exits without rank measurements, the raw record reports zero verified bytes and the elapsed launch time.

Both options work independently or together. The summary and scorecard show the latest recorded evidence per case. For multiple repeats, `repeats_consistent` indicates whether every repeat recorded the same all-files tree hash. Scoring checks the cross-device result of every recorded repeat. With `--resume`, repeats missing the requested hashes or verification device run again.

For multi-node operation supply a `hosts.json` file (`schema_version: "1.0"`, `master_addr`, `rdzv_port_range`, and `nodes` with `hostname`, `ip`, `ifname`, `max_local_ranks`, `local_work_dir`), or a legacy comma-separated / whitespace-separated host list. All hosts need the same Python executable and package installation, shared absolute target and report paths, and an equal number of ranks not exceeding `max_local_ranks`. Each node binds `GLOO_SOCKET_IFNAME` to `ifname` when provided and uses `master_addr` + `rdzv_port_range.min` for rendezvous. Named adapters (posix, nfs, lustre, vepfs and gpfs) sample free space and inode capacity through the mounted filesystem. For additional backend counters use module.path:ClassName implementing StorageMetricsHook.

## Cases

The built-in suites range from a one-rank tiny model (L0), through dense and MoE functional cases (L1), to larger dense (L2) and dense/MoE (L3) workloads. Review plan.json for space requirements before a large run. A custom suite looks like this.

```json
{"schema_version":"1.0","cases":[
  {"case_id":"train","model":"tiny","overrides":{"num_layers":3},
   "engine":"gdcp","format":"safetensors","layout":"fsdp","state":"adamw",
   "ranks":2,"repeats":2,"reshard_targets":[{"ranks":3,"layout":"fsdp"}]}
]}
```

Other states are model, sgd, adamw-master and flat. Layouts include hsdp, placement, dp-tp-mixed and hsdp-tp-mixed. Custom shard placement requires a PyTorch build whose FSDP2 supports `shard_placement_fn`. The built-in suites use default shard placement and run on PyTorch 2.5+. Supply mesh as replica × shard × tensor-parallel dimensions using ASCII x, for example 2x2x2. Each target inherits case settings and may override layout and mesh dimensions. Overrides include hidden_size, intermediate_size, num_experts and tie_word_embeddings.

## Engines and memory

| Engine | Formats | Source and sink |
|---|---|---|
| dcp | dcp | DefaultSavePlanner splits each owned tensor region into rectangles of at most 4 MiB. The stock filesystem writer requests each rectangle on demand. The loader uses DCP's shard intersections and either compares each received slice against regenerated global bytes (`sink=check`, default) or consumes directly into the 4 MiB ring buffer (`sink=ring`) for pure read throughput. |
| gdcp | safetensors, dcp, hf | FSDP2Checkpointer supplies ownership and packed offsets to the public accessor factory (`sink=check` or `sink=ring`). An exclusive-time stack timer attributes GDCP planning (`cpu_plan_s`), collectives, metadata I/O, payload I/O, commit, and accessor work without double-counting. |

Native checkpoints preserve PyTorch metadata and distcp serialization. A shape, key and offset determine the expected PRNG bytes independently of rank count. Planner metadata grows with the number of tensor chunks. These bounded source/sink paths are used for `device=meta` (the default).

Set `"device":"cpu"` or `"device":"cuda"` in a suite case, or override every case with `plan --device meta|cpu|cuda`. The override marks the plan custom. Real runs shard on meta first, then materialize only local model and optimizer shards; budget RAM or GPU memory for those shards and the engine's staging buffers. CPU and meta use Gloo. CUDA uses NCCL for the device mesh and Gloo for CPU collectives; use one rank per visible GPU (e.g. `--ranks 8` on an 8×H20 node).

Real runs use stock DCP planners or GDCP's native tensor accessor. They fill the same global-coordinate PRNG bytes before save, clear destinations before load, and synchronize CUDA before the transfer timer stops. With `--sink check`, restored tensors are verified after the wall timer (`verify_s` is separate); `--sink ring` skips verification but still loads real tensors. Meta checks run inline. When a meta reader consumes a stock DCP checkpoint, PyTorch deserializes entire source records; a shard over 4 MiB can be read more than once to keep the destination ring bounded. To compare devices, plan the same suite twice with explicit `--device meta` and `--device cuda` (or `cpu`) in separate output directories, run and score each, then use `asb-ckpt compare --run-a ./results-meta --run-b ./results-cuda`. Device differences are reported without changing workload identity.

## Reading the seven timing buckets

Each phase reports the maximum rank wall time and that rank's exclusive buckets, alongside every rank's buckets, engine return time, external file/directory sync time, and barrier time. Rank launch, synthetic model construction, cache eviction and checkpoint deletion are outside that window.

| Bucket | Measurement |
|---|---|
| cpu_plan_s | Instrumented planner calls |
| collective_s | Timed end-of-operation synchronization |
| metadata_io_s | Instrumented metadata access and publication |
| payload_io_s | Native filesystem data transfer including serialization, excluding accessor work, or GDCP connector range calls |
| accessor_s | Generating or checking synthetic bytes, or staging real tensors through GDCP’s TorchAccessor; excludes its storage callback |
| commit_s | Timed sync and publication operations |
| unattributed_s | Remaining wall time including uninstrumented engine work |

Uninstrumented stages may be zero. Inspect the unattributed fraction when comparing engines. `logical_delivery` distinguishes planned logical bytes from bytes actually delivered (including replicas). `engine_api` counts native distcp stream traffic or GDCP connector range traffic; format amplification is API bytes per delivered byte. `posix_io` separates syscall bytes from storage-accounted process bytes. `block_device` counts all I/O in the phase direction on the backing device, including unrelated traffic; use an idle, dedicated device for reconciliation. `on_disk_footprint` counts file lengths, not bandwidth or allocated blocks. A null measurement indicates unavailable evidence. Linux per-node memory estimates sum sampled per-rank PSS peaks, which can occur at different instants.

`summary.json` and `scorecard.json` expose `flow_summary[case_id][phase]`. `save` and `load` use the source rank count; `reshard_0`, `reshard_1`, etc. follow the plan's target order even when targets have the same rank count. `run --resume` includes skipped repeats; `score` rebuilds the aggregates from the raw reports, not the summary's values. The raw files remain the evidence of record (the step hash identifies the plan, not a signature on the measurements).

The scorecard's first table lists validity gates, verification mode and SLA; the second shows wall time, seven exclusive buckets and client overhead; the third reconciles logical, engine, POSIX, footprint and device bytes. Values are medians across repeats, including per-repeat rates and ratios. Wall time also has min/max; milestone maxima are taken across ranks *before* the repeat median. Independently aggregated bucket medians need not sum to the median wall. Delete is a case-level cost shown on each phase, not a cost to sum. Save inherits the repeat's verification mode; cold verification applies only to reads and requires evidence from every repeat. Missing counters stay null (`N/A`), including when only some repeats have measurements. `compare.json` adds `phase_deltas` (A, B and percent change); a missing measurement or zero baseline gives no percentage. Re-score older runs to enable phase comparison.

## Scoring and FAQ

**What establishes a cold read?** Node leaders request client eviction and inspect payload residency with fincore. The allowed maximum is 0.1%. Every load and reshard retains a timestamped per-node file inventory, payload and metadata maxima, eviction method, and any error. Metadata residency is reported but does not gate cold verification. The capacity alternative requires each node to read at least three times its RAM. Remote server caches require separate evidence.

**How are scores combined?** S_bw is the geometric mean of save and same-layout load GiB/s. S_meta uses the geometric mean of tensor count per second of save metadata time and deleted files per second, with a one-nanosecond denominator floor. Keeping checkpoints omits deletion scoring. S_reshard uses the median reshard bandwidth and eta divides that by same-layout bandwidth. S_scale combines capped scaling efficiency against the smallest matched world, median/max rank time, and minimum/median repeat bandwidth using a cube root. Single-world cases have no observed cross-world scaling factor. Aggregation uses medians across repeats and then cases.

**How do I set a baseline or SLA policy?** Supply baseline JSON with positive references under `metrics` and fractional exponents under `weights`, for example `{"metrics":{"S_bw":2},"weights":{"S_bw":1}}`. Without a baseline the geometric mean uses unit references and equal weights on available score components. SLA JSON follows Appendix B (`{"schema_version":"1.0","tiers":[{"tier":"70B / 64 ranks","max_save_s":300,"max_cold_load_s":300,"max_reshard_s":450,"max_delete_s":60}]}`) and reports the highest passing tier as `PASS @ <tier>` under `sla_highest_tier` (legacy `{tier: min_s_total}` dicts remain accepted). Compare runs using the same baseline, available components and SLA policy.

**How can I measure harness overhead?** Run probe-rate with the same number of workers as ranks per node. Each process generates and checks `--size-mib` of distinct in-memory data (budget this memory per worker). `devnull_emit` measures emission of generated buffers. A sink directory adds durable write and immediate warm-read rates. The cold-read rate is null unless every worker's eviction and payload residency check passes. On Linux, doctor also tests fincore against a warm and then evicted one-MiB control file on the target.
