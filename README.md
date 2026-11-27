# MOBA draft policies: code release

Code, result files and browser models for two papers on drafting in Heroes of the Storm (HotS):

1. **Searching Beyond the Data: Value-Function Exploitation and the Cost of Staying on Support in MOBA Drafting.** Search over a learned win-probability model, how far it leaves the data, whether the model is more wrong there, ground-truth worlds, support floors and floor-trained priors, and offline-RL baselines (CQL, IQL, MCQ).
2. **Drafting for the Players: Player-Aware Values and Proposals for MOBA Draft Search.** A player model added to the value function, player-aware proposals for the search, the search ladder and its controls, support on the composition and player axes, party drafting, and keeping the models current.

## Data

Raw replays cannot be redistributed under the Heroes Profile terms of service, so none are included. `data/` holds the ids that define every dataset in paper 1; with them, the replays can be fetched again from Heroes Profile's public replay endpoint and every statistic rebuilt by the code here.

| File | Contents |
|---|---|
| `data/replay_ids_snapshot.csv.gz` | The 1,949,087 patch-2.55 replays of the pinned 2026-05-22 snapshot: `replay_id`, `split` (train 1,866,369; val 38,100; test 38,869; unknown_tier 5,749, dropped), `fold` (0 to 4, for out-of-fold statistics) |
| `data/replay_ids_post.csv.gz` | The 260,539 post-snapshot games (`replay_id`, `tier`) that no agent, value function or agent statistic used |

Paper 2's player data (per-player histories) are public match records from the same source; the player model is rebuilt from them by `training/personalization/` (see below). Player identities appear in the code only as numeric account ids.

## Layout

```
data/                       replay-id lists and splits (above)
public/models/              ONNX exports used by the in-browser draft tool
training/
  shared.py                 heroes, maps, tiers, data loading, encoding
  sweep_enriched_wp.py      the 283-input win-probability (WP) model and its statistics
  train_*.py, experiment_*  base models (WP, imitation drafter, MCTS policy) and offline-RL baselines
  cuda_mcts/                CUDA MCTS kernel (self-play training and decision-time search)
  rerun2026/                pinned-snapshot pipeline for the base models (MANIFEST.md)
  overfit2026/              out-of-fold statistics, search-vs-value studies, composition audit
  paper1_revision/          paper 1: support measures, floors, tournament, judges, CQL/IQL/MCQ, expert study analysis
  worlds/                   ground-truth worlds (both papers)
  personalization/          paper 2: player model, drafters, tournament, controls, party study
  drift2026/, drift_rebuild/  paper 2: model aging and retraining schedules
  ngs2026/                  paper 1 supplement: organized-league (NGS) evaluation
```

## Paper 1: where things are

| Paper | Code |
|---|---|
| Value function, out-of-fold statistics | `sweep_enriched_wp.py`, `paper1_revision/oct2026_wp.py`, `overfit2026/` |
| Search and the MCTS policy | `cuda_mcts/`, `train_mcts_worker.py`, `paper1_revision/floor_search.py`, `paper1_revision/floor_kernel.py` |
| Support measures, floor, Table of support | `paper1_revision/core.py`, `paper1_revision/support_*.py`, `paper1_revision/ood_frontier.py` |
| Is the value function wrong off support? (calibration slope by support, backtest) | `paper1_revision/overrating.py`, `paper1_revision/overrating_measures.py`, `paper1_revision/judge_ood_calibration.py` |
| Judges and the composition correction | `overfit2026/comp_*.py`, `paper1_revision/oct2026_pool_judges.py`, `paper1_revision/oct2026_struct_correction.py` |
| Ground-truth worlds, truth-leaf regret, floor costs, eight-seed analysis | `worlds/` (`world.py`, `families.py`, `rescore.py`, `truthleaf.py`, `report.py --paper1`) |
| Offline-RL baselines | `experiment_cql_*.py`, `experiment_mcq_draft.py`, `paper1_revision/mcq_*.py` |
| Selection controls (player MMR) | `overfit2026/comp_causal_mmr_data.py`, `overfit2026/comp_causal.py`, `paper1_revision/support_audit.py` (`CC_VARIANT=mmr`) |
| Expert study analysis | `paper1_revision/expert_analysis/` |
| Replay-id export | `paper1_revision/export_replay_ids.py` |

## Paper 2: where things are

| Paper | Code |
|---|---|
| Player model (estimates, trust curve, recency, related play, combiner) | `personalization/p3_hs_core.py`, `p3_hs_fit.py`, `p3_x_*.py`, `p3_rcf*.py` |
| Drafters (greedy, population and player-aware search, priors, opponent model) | `personalization/p3t_systems.py`, `p3t_pprior.py`, `p3t_rprior.py`, `p3t_oppdr.py`, `p3_dr_*.py`, `cuda_*` kernels under `personalization/` |
| Tournament lobbies, paired record, judges | `personalization/p3t_tourney.py`, `p3t_judge.py`, `p3t_report.py` |
| Support floor and calibration (final drafter) | `personalization/p3t_support.py` |
| Controls: root-held, budget, candidates, bans, prior only | `personalization/p3t_matched.py`, `p3t_split.py` (`P3T_SPLIT_ROUND=2,3`) |
| Player support (familiarity) | `personalization/p3t_familiarity.py` |
| Backtest | `personalization/p3t_backtest.py` |
| Ground-truth worlds with players, truth-leaf | `worlds/player.py`, `worlds/tl_p2.py`, `worlds/rescore_cal.py` |
| Party drafting | `personalization/p3t_party.py`, `p3t_party_report.py` |
| Keeping it current | `drift2026/`, `drift_rebuild/` |

Result files (JSON) sit next to the code in each module's `results/` or `site/results/` directory. Scripts that ran on remote GPU workers have launchers under `*/remote/` and `*/jobs/`; host names in them are local and can be replaced.

## Requirements

Python 3.11+, PyTorch 2.x with CUDA for the kernels (built with `setup.py` in each `cuda_*` directory), and `requirements.txt`. A PostgreSQL replay store was used for collection; the analyses read the cached arrays that the data scripts build from it.

## License

MIT (see `LICENSE`). Heroes of the Storm is a trademark of Blizzard Entertainment.
