"""
Phase 2: the feature-group sweep behind the paper's "4,100 configurations"
claim: 2^10 subsets of the first 10 feature groups x 2 architectures x 2
learning rates = 4096, plus 4 explicit base-only variants = 4100.

Reuses sweep_enriched_wp.train_worker verbatim; only the feature cache paths
(phase0, pinned snapshot + frozen stats + replay-level split) and the results
CSV location differ from the historical run.

Notes vs. the historical sweep (win_prob_sweep_results.csv):
  - The historical sweep ran when FEATURE_GROUPS had exactly 10 entries.
    FEATURE_GROUPS now has 15 (capabilities/meta_strength/draft_diversity/
    avg_mmr/comp_wr were added later), so this wrapper pads each 10-bit mask
    with False for the trailing 5 groups. The swept groups are identical to
    the historical CSV: map_type ... synergy_detail.
  - Consequence (flagged in MANIFEST.md): the paper's claim that comp_wr adds
    "+0.2% accuracy" is NOT derivable from this sweep — comp_wr was never one
    of the 10 swept groups.

GPU sharding: the worker queue already spans all GPUs (each worker pins
CUDA_VISIBLE_DEVICES to its assigned GPU). NUM_GPUS env (default 4) controls
the GPU count; --workers-per-gpu controls concurrency. Per-worker GPU memory
is ~(n_train x input_dim x 4B) ≈ 5-6 GB on the full snapshot, so the default
of 8 workers/GPU stays well inside 96 GB.

Usage:
    python rerun2026/phase2_sweep.py --dry-run
    python rerun2026/phase2_sweep.py --variants 8 --workers-per-gpu 2   # smoke
    python rerun2026/phase2_sweep.py
"""
import os
import sys
import csv
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rerun2026 import common
from rerun2026.common import FULL_TRAIN_NPZ, FULL_TEST_NPZ, RESULTS_DIR

CSV_PATH = os.path.join(RESULTS_DIR, "win_prob_sweep_results.csv")
N_SWEPT_GROUPS = 10  # the historical sweep's group set = FEATURE_GROUPS[:10]


def build_variants():
    from sweep_enriched_wp import FEATURE_GROUPS
    pad = [False] * (len(FEATURE_GROUPS) - N_SWEPT_GROUPS)
    mlp_sizes = [[256, 128], [512, 256, 128]]
    lrs = [1e-3, 5e-4]
    variants = []
    vid = 0
    for mask_int in range(2 ** N_SWEPT_GROUPS):
        mask = [(mask_int >> i) & 1 == 1 for i in range(N_SWEPT_GROUPS)] + pad
        for hidden_dims in mlp_sizes:
            for lr in lrs:
                variants.append({"id": vid, "groups_mask": mask,
                                 "hidden_dims": hidden_dims, "lr": lr})
                vid += 1
    for hidden_dims in mlp_sizes:  # explicit base-only rows (4100 total)
        for lr in lrs:
            variants.append({"id": vid,
                             "groups_mask": [False] * len(FEATURE_GROUPS),
                             "hidden_dims": hidden_dims, "lr": lr})
            vid += 1
    return variants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--variants", type=int, default=None)
    parser.add_argument("--workers-per-gpu", type=int, default=8)
    parser.add_argument("--num-gpus", type=int, default=None)
    args = parser.parse_args()

    common.setup()
    num_gpus = args.num_gpus or common.NUM_GPUS

    variants = build_variants()
    total = len(variants)
    if args.variants:
        variants = variants[:args.variants]

    if args.dry_run:
        print(f"Phase 2 dry run: {total} variants total, would run {len(variants)}")
        print(f"GPUs: {num_gpus} x {args.workers_per_gpu} workers")
        print(f"Caches: {FULL_TRAIN_NPZ} (exists={os.path.exists(FULL_TRAIN_NPZ)}), "
              f"{FULL_TEST_NPZ} (exists={os.path.exists(FULL_TEST_NPZ)})")
        print(f"CSV: {CSV_PATH}")
        print("Wall-time estimate (see MANIFEST.md): ~4-10 h on 4x RTX Pro 6000 "
              "for the full 4,100 (3.9M swap-augmented samples, early stopping).")
        return

    import numpy as np
    import torch
    import torch.multiprocessing as mp
    from sweep_enriched_wp import train_worker, compute_group_indices, FEATURE_GROUPS

    for p in (FULL_TRAIN_NPZ, FULL_TEST_NPZ):
        if not os.path.exists(p):
            print(f"Missing phase0 cache: {p} — run phase0_features.py first")
            sys.exit(1)

    print("Loading phase0 feature caches...")
    tr = np.load(FULL_TRAIN_NPZ)
    te = np.load(FULL_TEST_NPZ)
    train_base = torch.tensor(tr["bases"])
    train_enriched = torch.tensor(tr["enricheds"])
    train_labels = torch.tensor(tr["labels"])
    test_base = torch.tensor(te["bases"])
    test_enriched = torch.tensor(te["enricheds"])
    test_labels = torch.tensor(te["labels"])
    print(f"  Train: {train_base.shape} base + {train_enriched.shape} enriched")
    print(f"  Test:  {test_base.shape} base + {test_enriched.shape} enriched")

    group_indices = compute_group_indices()

    for t in (train_base, train_enriched, train_labels,
              test_base, test_enriched, test_labels):
        t.share_memory_()

    if os.path.exists(CSV_PATH):
        os.remove(CSV_PATH)

    mp.set_start_method("spawn", force=True)
    queue = mp.Queue()
    for v in variants:
        queue.put(v)

    total_workers = num_gpus * args.workers_per_gpu
    print(f"Launching {total_workers} workers "
          f"({args.workers_per_gpu} per GPU x {num_gpus} GPUs), "
          f"{len(variants)} variants...")
    t0 = time.time()
    procs = []
    for gpu_id in range(num_gpus):
        for _ in range(args.workers_per_gpu):
            p = mp.Process(target=train_worker, args=(
                queue, train_base, train_enriched, train_labels,
                test_base, test_enriched, test_labels,
                group_indices, CSV_PATH, gpu_id))
            p.start()
            procs.append(p)
    for p in procs:
        p.join()
    print(f"Sweep complete in {(time.time()-t0)/60:.1f} min")

    # ── Analysis (marginal impacts, top-30) — same as sweep_enriched_wp ──
    if not os.path.exists(CSV_PATH):
        print("No results!")
        return
    with open(CSV_PATH) as f:
        results = list(csv.DictReader(f))
    results.sort(key=lambda r: -float(r["best_test_acc"]))

    print(f"\nTOP 15 of {len(results)}")
    for i, r in enumerate(results[:15]):
        groups = json.loads(r["groups"])
        g_str = "+".join(g[:8] for g in groups) if groups else "base_only"
        print(f"{i+1:<4} {float(r['best_test_acc']):>6.2f}%  {g_str}")

    print("\nFEATURE GROUP MARGINAL ANALYSIS")
    deltas = []
    for group in FEATURE_GROUPS[:N_SWEPT_GROUPS]:
        w = [float(r["best_test_acc"]) for r in results
             if group in json.loads(r["groups"])]
        wo = [float(r["best_test_acc"]) for r in results
              if group not in json.loads(r["groups"])]
        deltas.append((group, float(np.mean(w)) if w else 0.0,
                       float(np.mean(wo)) if wo else 0.0))
    deltas.sort(key=lambda x: -(x[1] - x[2]))
    summary = []
    for group, aw, awo in deltas:
        print(f"  {group:<22} with={aw:.2f}% without={awo:.2f}% delta={aw-awo:+.3f}%")
        summary.append({"group": group, "with": aw, "without": awo,
                        "delta": aw - awo})
    with open(os.path.join(RESULTS_DIR, "sweep_marginals.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
