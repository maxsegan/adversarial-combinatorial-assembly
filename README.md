# Adversarial Combinatorial Assembly: Diagnosing and Repairing Out-of-Distribution Failure in MOBA Draft Policies

**Authors:** Max Segan, Ernest Pysher, James Frankel

Code release for the paper. This repository contains the training, evaluation, and
reproduction scripts for the win-probability models, behavioral-cloning draft models,
offline-RL (CQL / MCQ / BC-CQL) draft agents, and the CUDA MCTS draft-policy training
pipeline studied in the paper, plus exported ONNX models used for browser inference.

## Layout

```
training/                     Model + experiment scripts (PyTorch)
  shared.py                   Data loading, hero/map vocabularies, splits
  sweep_enriched_wp.py        Enriched win-probability model + feature-group sweep
  train_draft_policy.py       AlphaZero-style draft policy (self-play MCTS)
  train_mcts_worker.py        MCTS training worker (CUDA kernel)
  train_generic_draft.py      Generic draft behavioral-cloning model
  train_partial_wp.py         Step-conditioned (partial-draft) win probability
  train_win_probability.py    Baseline win-probability models
  experiment_*.py             CQL / MCQ / synthetic-augmentation / evaluation experiments
  archive/                    Earlier baselines still imported by rerun2026
  cuda_mcts/                  CUDA MCTS kernel (C++/CUDA source + weight extraction)
  rerun2026/                  Standardized reproduction pipeline (see MANIFEST.md)
    results/                  Small result JSON/CSV files from the reproduction runs
paper/cql_followup/
  gen_fig_scatter.py          Figure generator (safety vs. context-awareness scatter)
public/models/                ONNX exports (win probability, generic draft, draft policy)
```

## Reproducing the paper's tables and figures

`training/rerun2026/MANIFEST.md` is the authoritative map from every paper element
(tables, figures, in-text statistics) to the script that regenerates it and the output
file it writes. Summary:

| Paper element | Script (in `training/`) |
|---|---|
| Table I (WP model comparison) | `rerun2026/phase1_models.py` |
| Tables II–III, pick divergence, top-50 gap analysis | `rerun2026/phase3_benchmarks.py --task crosseval` |
| Feature sweep + marginals (Sec. IV-C) | `rerun2026/phase2_sweep.py` |
| Table IV (scope/sanity suite) | `rerun2026/phase3_benchmarks.py --task sanity` |
| Table V + WR sweep figure | `rerun2026/phase3_benchmarks.py --task wr-sweep` |
| Table VII (rich evaluation) + scatter figures | `rerun2026/phase3_benchmarks.py --task rich-eval`, then `paper/cql_followup/gen_fig_scatter.py` |
| CQL tables (basic, robustness) | `rerun2026/phase3_benchmarks.py --task cql-basic / cql-hp-eval` |
| MCQ / BC-CQL sweeps | `rerun2026/phase3_benchmarks.py --task mcq-eval` |
| Leakage claim (Sec. VI-C) | `rerun2026/phase1_models.py` (partial-WP jobs) |
| Head-to-head tournament | `rerun2026/phase3b_roundrobin.py` |
| Table VI (MCTS) | `rerun2026/phase4_mcts.py` (see MANIFEST for cost estimates) |

Pipeline order: `phase0_features.py` → `phase1_models.py` → `phase2_sweep.py` →
`phase3_benchmarks.py` → `phase3b_roundrobin.py` (→ `phase4_mcts.py`). Every entry point
accepts `--dry-run`. Run the rerun2026 scripts from the `training/` directory (they add
it to `sys.path` and import sibling modules flat, e.g. `from shared import ...`).

Small result files from our reproduction runs are included under
`training/rerun2026/results/` so figures and summary statistics can be regenerated
without re-training.

## Data access

Replay data is obtained via the [Heroes Profile API](https://api.heroesprofile.com/)
and is **NOT redistributed** in this repository. To run the training scripts you must
build your own replay dataset (a Postgres table `replay_draft_data`, or the pinned JSON
snapshot format read by `training/shared.py`) and point `DATABASE_URL` at your database.
The following pinned data files referenced by the reproduction pipeline are therefore
not included:

- `training/snapshots/replay_snapshot_2026-05-22_1956753.json` (raw replay snapshot)
- `training/frozen_stats_2026-05-19.json` (aggregate hero/map/pairwise stats derived
  from the replay database; regenerate via `StatsCache` in `sweep_enriched_wp.py`)
- `training/rerun2026/feature_cache/`, `models/`, `logs/`, `mcts_runs/` (large derived
  artifacts)

`training/rerun2026/gourdeau_crossval.py` additionally evaluates against a third-party
GAN checkpoint and dataset (`paper/GAN_heroes/`) that we cannot redistribute.

## Requirements

Python 3.10+; see `requirements.txt` (PyTorch, NumPy, psycopg2, ONNX/onnxruntime,
matplotlib; wandb and filelock optional). The CUDA MCTS kernel in `training/cuda_mcts/`
builds with `python setup.py build_ext --inplace` and requires a CUDA toolkit.

## Known caveats

- `training/rerun2026/*.py` must be run from `training/` (flat sibling imports).
- The `rerun2026` phase scripts hard-fail at startup (by design) if the pinned snapshot
  and frozen-stats files listed above are missing — see `rerun2026/common.py:setup()`.
- `training/rerun2026/gourdeau_crossval.py` and parts of `train_gourdeau_discriminator.py`
  require the third-party `paper/GAN_heroes/` data, which is not included.
- Figure generators in `paper/cql_followup/` embed the paper's historical values as
  literals (see MANIFEST.md, "Claims with no runnable script").
- `training/cuda_mcts/` ships source only; compiled `.so` files are not included.
  `training/train_mcts_worker.py` and `rerun2026/phase4_mcts.py` raise
  `RuntimeError: cuda_mcts_kernel not built` until you build the kernel
  (`cd training/cuda_mcts && python setup.py build_ext --inplace`).

## License

MIT — see [LICENSE](LICENSE).
