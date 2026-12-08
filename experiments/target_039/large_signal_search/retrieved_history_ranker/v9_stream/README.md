# Streaming v9_e10

This branch initializes an independent instance of the published 867,306-parameter v9 transformer. The pinned original model and native `SplitData.gather` operate on one complete local shard. Training uses the author's 20 within-feed competition values from its Numba kernels, eight chronological project co-visitation and popularity values, five raw candidate columns, embedding tables, latest 256 history events and the auxiliary production-order objective. The model never receives another ranker's logits. The official test inputs contain no targets.

## Source training

From the repository root in the project's Python environment with NumPy 2.2.6, Numba 0.61.2, Polars and PyTorch:

```bash
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2
pkg=experiments.target_039.large_signal_search.retrieved_history_ranker.v9_stream
python -m "$pkg.learn" --name v9-cpu-two23 --seed 23 --epochs 10 --stop 2 --device cpu --threads 2 --fetch-source
python -m "$pkg.predict" --name v9-cpu-two23 --at 2 --split val --device cpu --threads 2 --compare
```

`--stop` counts total native source shards since initialization. The pilot processes 264 and 335, each once. Increasing it with the same model name resumes from the last completed shard, with the same optimizer state, order, learning-rate horizon, physical split limits and deterministic per-shard dropout seed. To run the full ten-epoch schedule use `--stop 5120`. A new model uses its own `--name`. A CUDA invocation takes `--device cuda`; the CPU proof does not establish timings or numerical equivalence across devices. A separate `--build-missing` opt-in runs the existing `train_collab` exporter for missing training shards. The raw competition data and chronological source indices must be staged in the normal project locations. The training code writes no all-shard dense cache.

The effective training update is a published length bucket with candidate width rounded to 16, at most 512 feeds or 32,768 padded candidate slots. The native batches are formed independently on each resident shard. Residual buckets therefore produce more small updates than the published global sampler. Each individual feed appears exactly once per pass after excluding buyers in official validation. The default physical forward limit is 32 feeds/3,072 padded candidate slots, with gradient accumulation and a single AdamW update and gradient clip per logical bucket. The main loss always uses denominator 512; the auxiliary target is normalized over the production mass of all logical feeds. Different dropout draws and shard-local packing change the trajectory relative to the archived training. Dense statistics are initialized from a fixed 512 eligible feeds of the first shard rather than the original 40 global batches. They persist in the original ranker buffers.

The learning rate uses a 500-update warmup followed by cosine decay to 3% of 0.001 over the configured full schedule. The two-shard pilot only sees the beginning of that warmup. It can catch integration errors and measure throughput. Its validation score measures the partially trained model.

## Output

Outputs go under `/tmp/avito-retrieved-history-ranker/v9-stream/<name>/`. Training atomically publishes `resume.pt` with AdamW state after each shard, `<milestone>.pt` for inference and `progress.json` with every completed shard's counts and feature/key digests. `working.json` records diagnostics within the in-progress shard. An interrupt before publication replays that shard from the previous checkpoint. A per-run file lock prevents overlapping writers. The inference CLI emits all candidate scores and a SHA receipt. With `--split test`, it checks uniqueness and validates every row in sample-submission order. With `--split val --compare`, it reports standalone full NDCG against the fixed, SHA-checked graph42/128 checkpoint on all validation feeds and on each previously defined slice.

The eight project donor columns use strictly prior train histories, unlike the original multi-split donor counts. The published 0.38786 also combines four source members with their five-fold validation fine-tunes and a small encoder component. This branch covers one member's source training and inference. [Original members and recipe](https://github.com/hivaze/avito-personal-ranking-2026/blob/aeb69b77d3c23fc5ce05d126a0899a65fe4e7027/lab/reports/nn_report.md#L371-L400)

## Completed CPU pilot

The separate seed-23 run processed 12,283 eligible feeds, 962,197 real candidates and 53 optimizer steps in 516 physical forward/backward batches. Pure training on two CPU threads took 146.91 and 155.56 seconds on shards 264 and 335; warmed preparation of the second shard took 5.29 seconds. Under the same CPU conditions, one seed across 5,120 shards extrapolates to 222.6 hours, before validation or building missing donor columns. The 512-shard inventory gives 13,936 logical updates per epoch, compared with 9,963 for the original global buckets on the identical eligible feeds.

| Validation slice | Feeds | v9 after 53 updates | Graph seed 42 at shard 128 | Δ full NDCG |
| --- | ---: | ---: | ---: | ---: |
| All official validation | 14,423 | 0.328777 | 0.382222 | −0.053445 |
| Calibration | 2,524 | 0.326289 | 0.370646 | −0.044357 |
| Early | 2,069 | 0.320214 | 0.380919 | −0.060705 |
| Late | 4,811 | 0.328474 | 0.382476 | −0.054002 |

The official scorer verified the values on all 1,389,971 candidates. The v9 checkpoint is still in warmup. On each train shard, an independent reconstruction of one optimizer update from the saved parameters and AdamW state produced bit-identical parameters and optimizer tensors. Across both shards the check verified all 7,721,880 stored collaborative values, and 494 real test rows had matching sample keys with no labels. Resuming the first shard's checkpoint and replaying the entire second shard (6,124 feeds, 477,567 candidates and 26 updates) also reproduced every model parameter, AdamW tensor and recorded count bit for bit.

For a separate GPU timing run on this machine, `run_local.sh` resolves the staged Python 3.12, CUDA PyTorch 2.8.0, Numba and NumPy dependencies. The CUDA training path records elapsed shard preparation, training, peak allocated and reserved memory. A 10 GiB optional allocator limit and 128 feeds/14,000 padded positions per physical forward bound the new job. CUDA runtime and kernel timings require an actual CUDA run.

The seed-23 CUDA continuation at source shards 128 and 512 uses a four-shard disk-backed window to overlap feed-context calculation with training. Exact input and CPU forecast parity, compressed sizes, measured timings and CLI overrides are recorded in the [context prefetch audit](context-cache.md).

```bash
v9=experiments/target_039/large_signal_search/retrieved_history_ranker/v9_stream/run_local.sh
bash "$v9" learn --name v9-adam23-gpu --seed 23 --epochs 10 --stop 16 --device cuda --threads 2 --micro-feeds 128 --micro-slots 14000 --cuda-memory-gib 10
bash "$v9" predict --name v9-adam23-gpu --at 16 --split val --device cuda --threads 2 --micro-feeds 128 --micro-slots 14000 --cuda-memory-gib 10 --compare
```
