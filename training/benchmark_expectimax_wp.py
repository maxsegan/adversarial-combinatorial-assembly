#!/usr/bin/env python3
"""
Benchmark: Stats greedy vs 6-ply expectimax, evaluated with enriched WP model.

The expectimax tree is traversed to collect all leaf states, then feature
extraction and WP inference are batched for efficiency.

Usage:
    set -a && source .env && set +a
    python3 -u training/benchmark_expectimax_wp.py
"""

import os, sys, json, random, time
from collections import Counter
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import (NUM_HEROES, HEROES, HERO_TO_IDX, MAPS, MAP_TO_IDX,
                    SKILL_TIERS, TIER_TO_IDX, HERO_ROLE_FINE,
                    heroes_to_multi_hot, map_to_one_hot, tier_to_one_hot,
                    is_degenerate)
from sweep_enriched_wp import (StatsCache, WinProbEnrichedModel, FEATURE_GROUPS,
                                compute_group_indices, extract_features, FEATURE_GROUP_DIMS)
from train_draft_policy import DraftState, DRAFT_ORDER
from train_generic_draft import GenericDraftModel
from experiment_draft_quality import (counter_delta, synergy_delta,
                                       draft_resilience, draft_counter_quality,
                                       incremental_synergy)

# ── Config ──
N_DRAFTS = 500
TIER = 'mid'
MAX_DEPTH = 6
OUR_PICK_WIDTH = 8
OUR_BAN_WIDTH = 4
OPP_PICK_WIDTH = 6
OPP_BAN_WIDTH = 3

# ── Load models ──
print("Loading models...")
stats = StatsCache()
gi = compute_group_indices()
WP_GROUPS = ['role_counts', 'team_avg_wr', 'map_delta', 'pairwise_counters',
             'pairwise_synergies', 'counter_detail', 'meta_strength',
             'draft_diversity', 'comp_wr']
wp_cols = []
for g in WP_GROUPS:
    s, e = gi[g]
    wp_cols.extend(range(s, e))
all_mask = [True] * len(FEATURE_GROUPS)
wp_input_dim = 197 + sum(FEATURE_GROUP_DIMS[g] for g in WP_GROUPS)

wp_model = WinProbEnrichedModel(wp_input_dim, [256, 128], dropout=0.3)
wp_model.load_state_dict(torch.load(
    os.path.join(os.path.dirname(__file__), "wp_experiment_enriched.pt"),
    weights_only=True, map_location="cpu"))
wp_model.eval()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
wp_model = wp_model.to(device)
print(f"  WP model on {device}")

gd_models = []
for i in range(5):
    gd = GenericDraftModel()
    gd.load_state_dict(torch.load(
        os.path.join(os.path.dirname(__file__), f"generic_draft_{i}.pt"),
        weights_only=True, map_location="cpu"))
    gd.eval()
    gd_models.append(gd)
print(f"  {len(gd_models)} GD models loaded")

# Composition data
HERO_TO_BLIZZ = {}
_RM = {"tank": "Tank", "bruiser": "Bruiser", "healer": "Healer",
       "ranged_aa": "Ranged Assassin", "ranged_mage": "Ranged Assassin",
       "melee_assassin": "Melee Assassin", "support_utility": "Support",
       "varian": "Bruiser", "pusher": "Ranged Assassin"}
for h, fr in HERO_ROLE_FINE.items():
    HERO_TO_BLIZZ[h] = _RM.get(fr, "Ranged Assassin")

comp_path = os.path.join(os.path.dirname(__file__), "..", "src", "lib", "data", "compositions.json")
COMP_DATA, BASELINE_WR = {}, {}
if os.path.exists(comp_path):
    for tn, comps in json.load(open(comp_path)).items():
        parsed = [{"roles": sorted(c["roles"]), "winRate": c["winRate"],
                    "games": c["games"], "popularity": c.get("popularity", c["games"])} for c in comps]
        COMP_DATA[tn] = parsed
        tw = sum(c["popularity"] for c in parsed)
        BASELINE_WR[tn] = sum(c["winRate"] * c["popularity"] for c in parsed) / tw if tw > 0 else 50.0
    print(f"  Comp data for {len(COMP_DATA)} tiers")


# ── Scoring (matches engine.ts) ──

def _subset(sub, sup):
    counts = {}
    for r in sup: counts[r] = counts.get(r, 0) + 1
    for r in sub:
        if counts.get(r, 0) <= 0: return False
        counts[r] -= 1
    return True

def score_pick(hero, our_picks, opp_picks, game_map, tier):
    wr = stats.get_hero_wr(hero, tier)
    md = stats.hero_map_wr.get(tier, {}).get(game_map, {}).get(hero)
    use_wr = md[0] if md and md[1] >= 50 else wr
    score = use_wr - 50.0
    # Counter
    cs, cn = 0.0, 0
    for opp in opp_picks:
        raw = stats.get_counter(hero, opp, tier)
        if raw is None: continue
        cs += raw - (use_wr + (100 - stats.get_hero_wr(opp, tier)) - 50)
        cn += 1
    if cn > 0: score += cs / cn
    # Synergy
    ss, sn = 0.0, 0
    for ally in our_picks:
        raw = stats.get_synergy(hero, ally, tier)
        if raw is None: continue
        ss += raw - (50 + (use_wr - 50) + (stats.get_hero_wr(ally, tier) - 50))
        sn += 1
    if sn > 0: score += ss / sn
    # Composition
    comps = COMP_DATA.get(tier, [])
    bl = BASELINE_WR.get(tier, 50.0)
    cr = HERO_TO_BLIZZ.get(hero)
    if cr and comps:
        combined = sorted([HERO_TO_BLIZZ.get(h, "Ranged Assassin") for h in our_picks if HERO_TO_BLIZZ.get(h)] + [cr])
        achievable = [c for c in comps if c["games"] >= 100 and _subset(combined, c["roles"])]
        sf = min(len(our_picks) / 4, 1.0)
        if not achievable:
            score += round(-15 * sf * 10) / 10
        else:
            bwr = max((min(c["winRate"], 50 + (c["winRate"]-50)*(min(c["games"],200)/200)) for c in achievable))
            score += round((bwr - bl) * sf * 10) / 10
    return round(score * 10) / 10


# ── GD opponent ──

def gd_predict_topn(state, game_map, tier, top_n):
    st, sty = DRAFT_ORDER[state.step]
    s = np.concatenate([state.team0_picks, state.team1_picks, state.bans,
                        map_to_one_hot(game_map), tier_to_one_hot(tier),
                        [state.step / 15.0, 0.0 if sty == 'ban' else 1.0]])
    mask = state.valid_mask_np()
    gd = random.choice(gd_models)
    with torch.no_grad():
        logits = gd(torch.tensor(s, dtype=torch.float32).unsqueeze(0),
                     torch.tensor(mask, dtype=torch.float32).unsqueeze(0))
        probs = torch.nn.functional.softmax(logits, dim=1).squeeze(0).numpy()
    scored = [(HEROES[i], float(probs[i])) for i in range(NUM_HEROES) if mask[i] > 0.5 and probs[i] > 0.001]
    scored.sort(key=lambda x: -x[1])
    return scored[:top_n]

def gd_sample(state, game_map, tier):
    st, sty = DRAFT_ORDER[state.step]
    s = np.concatenate([state.team0_picks, state.team1_picks, state.bans,
                        map_to_one_hot(game_map), tier_to_one_hot(tier),
                        [state.step / 15.0, 0.0 if sty == 'ban' else 1.0]])
    mask = state.valid_mask_np()
    gd = random.choice(gd_models)
    with torch.no_grad():
        logits = gd(torch.tensor(s, dtype=torch.float32).unsqueeze(0),
                     torch.tensor(mask, dtype=torch.float32).unsqueeze(0))
        probs = torch.nn.functional.softmax(logits, dim=1)
        return torch.multinomial(probs, 1).item()


# ── Batched WP evaluation ──

def evaluate_wp_batch(drafts, tier):
    """Evaluate batch of (t0h, t1h, map) with symmetrized enriched WP. Returns P(t0 wins)."""
    feats_n, feats_s = [], []
    for t0h, t1h, gm in drafts:
        dn = {'team0_heroes': t0h, 'team1_heroes': t1h, 'game_map': gm, 'skill_tier': tier, 'winner': 0}
        ds = {'team0_heroes': t1h, 'team1_heroes': t0h, 'game_map': gm, 'skill_tier': tier, 'winner': 0}
        bn, en = extract_features(dn, stats, all_mask)
        bs, es = extract_features(ds, stats, all_mask)
        feats_n.append(np.concatenate([bn, en[wp_cols]]))
        feats_s.append(np.concatenate([bs, es[wp_cols]]))
    xn = torch.tensor(np.array(feats_n), dtype=torch.float32).to(device)
    xs = torch.tensor(np.array(feats_s), dtype=torch.float32).to(device)
    with torch.no_grad():
        wn = wp_model(xn).cpu().numpy()
        ws = wp_model(xs).cpu().numpy()
    return (wn + (1.0 - ws)) / 2.0


# ── 6-ply Expectimax (collect leaves, batch evaluate) ──

def expectimax_pick(state, our_team, game_map, tier):
    """6-ply expectimax. Collects all leaf states, batch-evaluates with WP."""
    step_team, step_type = DRAFT_ORDER[state.step]
    is_ban = step_type == 'ban'
    width = OUR_BAN_WIDTH if is_ban else OUR_PICK_WIDTH

    # Prefilter root candidates
    mask = state.valid_mask_np()
    valid = [HEROES[i] for i in range(NUM_HEROES) if mask[i] > 0.5]
    our = [HEROES[i] for i in range(NUM_HEROES) if (state.team0_picks if our_team == 0 else state.team1_picks)[i] > 0.5]
    opp = [HEROES[i] for i in range(NUM_HEROES) if (state.team1_picks if our_team == 0 else state.team0_picks)[i] > 0.5]
    scored = [(h, score_pick(h, our, opp, game_map, tier)) for h in valid]
    scored.sort(key=lambda x: -x[1])
    candidates = [h for h, _ in scored[:width]]

    # For each root candidate, build the expectimax tree and collect leaves
    best_hero = candidates[0]
    best_value = -1e9

    for hero in candidates:
        child = state.clone()
        child.apply_action(HERO_TO_IDX[hero], step_team, step_type)

        # Collect all leaves from this subtree
        leaves = []  # list of (state, weight) tuples
        _collect_leaves(child, our_team, game_map, tier, MAX_DEPTH - 1, 1.0, leaves)

        if not leaves:
            continue

        # Batch evaluate all leaves
        drafts = []
        for leaf_state, _ in leaves:
            t0h = [HEROES[j] for j in range(NUM_HEROES) if leaf_state.team0_picks[j] > 0.5]
            t1h = [HEROES[j] for j in range(NUM_HEROES) if leaf_state.team1_picks[j] > 0.5]
            drafts.append((t0h, t1h, game_map))

        wp_t0_batch = evaluate_wp_batch(drafts, tier)

        # Compute weighted expected value
        total_value = 0.0
        total_weight = 0.0
        for i, (_, weight) in enumerate(leaves):
            wp_ours = float(wp_t0_batch[i]) if our_team == 0 else 1.0 - float(wp_t0_batch[i])
            total_value += weight * wp_ours
            total_weight += weight

        value = total_value / total_weight if total_weight > 0 else 0.5
        if value > best_value:
            best_value = value
            best_hero = hero

    return HERO_TO_IDX[best_hero]


def _collect_leaves(state, our_team, game_map, tier, depth, weight, leaves):
    """Recursively collect (state, weight) leaf nodes for batched evaluation."""
    if state.is_terminal() or depth <= 0:
        leaves.append((state, weight))
        return

    step_team, step_type = DRAFT_ORDER[state.step]
    is_ours = step_team == our_team
    is_ban = step_type == 'ban'

    if is_ours:
        # MAX node — only follow the single best candidate (greedy pruning)
        # This is an approximation: true expectimax would evaluate all candidates
        # and pick the best. We follow the greedy-best to keep leaf count bounded.
        w = OUR_BAN_WIDTH if is_ban else OUR_PICK_WIDTH
        mask = state.valid_mask_np()
        valid = [HEROES[i] for i in range(NUM_HEROES) if mask[i] > 0.5]
        our = [HEROES[i] for i in range(NUM_HEROES) if (state.team0_picks if our_team == 0 else state.team1_picks)[i] > 0.5]
        opp = [HEROES[i] for i in range(NUM_HEROES) if (state.team1_picks if our_team == 0 else state.team0_picks)[i] > 0.5]
        scored = [(h, score_pick(h, our, opp, game_map, tier)) for h in valid]
        scored.sort(key=lambda x: -x[1])
        # Follow top candidate only (to keep tree bounded)
        for h, _ in scored[:1]:
            child = state.clone()
            child.apply_action(HERO_TO_IDX[h], step_team, step_type)
            _collect_leaves(child, our_team, game_map, tier, depth - 1, weight, leaves)
    else:
        # CHANCE node — branch on GD predictions, weight by probability
        w = OPP_BAN_WIDTH if is_ban else OPP_PICK_WIDTH
        preds = gd_predict_topn(state, game_map, tier, w)
        preds = [(h, p) for h, p in preds if state.valid_mask_np()[HERO_TO_IDX[h]] > 0.5]
        if not preds:
            leaves.append((state, weight))
            return
        total_prob = sum(p for _, p in preds)
        for hero, prob in preds:
            child = state.clone()
            child.apply_action(HERO_TO_IDX[hero], step_team, step_type)
            _collect_leaves(child, our_team, game_map, tier, depth - 1,
                           weight * (prob / total_prob), leaves)


# ── Greedy strategy ──

def greedy_pick(state, our_team, game_map, tier):
    mask = state.valid_mask_np()
    valid = [HEROES[i] for i in range(NUM_HEROES) if mask[i] > 0.5]
    our = [HEROES[i] for i in range(NUM_HEROES) if (state.team0_picks if our_team == 0 else state.team1_picks)[i] > 0.5]
    opp = [HEROES[i] for i in range(NUM_HEROES) if (state.team1_picks if our_team == 0 else state.team0_picks)[i] > 0.5]
    return HERO_TO_IDX[max(valid, key=lambda h: score_pick(h, our, opp, game_map, tier))]

def greedy_ban(state, our_team, game_map, tier):
    mask = state.valid_mask_np()
    valid = [HEROES[i] for i in range(NUM_HEROES) if mask[i] > 0.5]
    return HERO_TO_IDX[max(valid, key=lambda h: stats.get_hero_wr(h, tier))]


# ── Draft simulation ──

def simulate_draft(game_map, tier, our_team, strategy='greedy'):
    state = DraftState(game_map, tier, our_team=our_team)
    pick_steps = []
    while not state.is_terminal():
        step_team, step_type = DRAFT_ORDER[state.step]
        step_num = state.step
        if step_team == our_team:
            if step_type == 'ban':
                hero_idx = greedy_ban(state, our_team, game_map, tier)
            elif strategy == 'search':
                hero_idx = expectimax_pick(state, our_team, game_map, tier)
            else:
                hero_idx = greedy_pick(state, our_team, game_map, tier)
        else:
            hero_idx = gd_sample(state, game_map, tier)
        if step_type == 'pick':
            pick_steps.append((HEROES[hero_idx], 'ours' if step_team == our_team else 'theirs', step_num))
        state.apply_action(hero_idx, step_team, step_type)
    return pick_steps


def compute_metrics(pick_steps, game_map, tier):
    res = draft_resilience(pick_steps, stats, tier)
    ctr = draft_counter_quality(pick_steps, stats, tier)
    syn = incremental_synergy(pick_steps, stats, tier)
    oh = [h for h, tm, _ in pick_steps if tm == 'ours']
    return {
        'counter': ctr['avg_counter'], 'counter_late': ctr['late_counter'],
        'synergy': syn['team_synergy'],
        'resil_early': res['early_pick_resilience'], 'resil_late': res['late_pick_resilience'],
        'healer': any(HERO_ROLE_FINE.get(h) == 'healer' for h in oh),
        'degen': is_degenerate(oh),
        'our_heroes': oh,
        'opp_heroes': [h for h, tm, _ in pick_steps if tm == 'theirs'],
        'map': game_map,
    }


# ── Main ──

def main():
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    configs = [(random.choice(MAPS), TIER, random.randint(0, 1)) for _ in range(N_DRAFTS)]

    print(f"\nBenchmark: {N_DRAFTS} drafts, tier={TIER}, {MAX_DEPTH}-ply expectimax")
    print(f"Widths: our_pick={OUR_PICK_WIDTH} our_ban={OUR_BAN_WIDTH} opp_pick={OPP_PICK_WIDTH} opp_ban={OPP_BAN_WIDTH}")
    print(f"WP model: enriched on {device}")
    print("=" * 90)

    for strategy in ['greedy', 'search']:
        t0 = time.time()
        all_metrics = []
        all_wp_inputs = []

        for ci, (game_map, tier, our_team) in enumerate(configs):
            pick_steps = simulate_draft(game_map, tier, our_team, strategy)
            m = compute_metrics(pick_steps, game_map, tier)
            all_metrics.append(m)

            t0h = m['our_heroes'] if our_team == 0 else m['opp_heroes']
            t1h = m['opp_heroes'] if our_team == 0 else m['our_heroes']
            all_wp_inputs.append((t0h, t1h, game_map, our_team))

            if (ci + 1) % 50 == 0:
                elapsed = time.time() - t0
                eta = elapsed / (ci + 1) * (N_DRAFTS - ci - 1)
                print(f"  {strategy}: {ci+1}/{N_DRAFTS} ({eta:.0f}s left)")

        # Batch WP evaluation of all terminal states
        wp_drafts = [(t0h, t1h, gm) for t0h, t1h, gm, _ in all_wp_inputs]
        wp_t0 = evaluate_wp_batch(wp_drafts, TIER)
        wp_ours = [float(wp_t0[i]) if ot == 0 else 1.0 - float(wp_t0[i])
                   for i, (_, _, _, ot) in enumerate(all_wp_inputs)]

        elapsed = time.time() - t0
        agg = {
            'counter': np.mean([m['counter'] for m in all_metrics]),
            'counter_late': np.mean([m['counter_late'] for m in all_metrics]),
            'synergy': np.mean([m['synergy'] for m in all_metrics]),
            'resil_early': np.mean([m['resil_early'] for m in all_metrics]),
            'resil_late': np.mean([m['resil_late'] for m in all_metrics]),
            'healer': np.mean([m['healer'] for m in all_metrics]) * 100,
            'degen': np.mean([m['degen'] for m in all_metrics]) * 100,
            'distinct': len(set(h for m in all_metrics for h in m['our_heroes'])),
            'avg_wp': np.mean(wp_ours),
            'win_rate': np.mean([1 if w > 0.5 else 0 for w in wp_ours]) * 100,
        }

        print(f"\n  {strategy}:")
        print(f"    Counter:    avg={agg['counter']:+.3f}  late={agg['counter_late']:+.3f}")
        print(f"    Synergy:    {agg['synergy']:.3f}")
        print(f"    Resilience: early={agg['resil_early']:.3f}  late={agg['resil_late']:.3f}")
        print(f"    Comp:       healer={agg['healer']:.0f}%  degen={agg['degen']:.0f}%  div={agg['distinct']}")
        print(f"    WP (enr.):  avg={agg['avg_wp']:.4f}  win_rate={agg['win_rate']:.1f}%")
        print(f"    Time:       {elapsed:.0f}s")

    print("\n" + "=" * 90)
    print("  E MCTS ref:  avg_wp=0.553  wr=91%  ctr=-0.08  syn=0.50  hlr=86%  deg=26%")
    print("=" * 90)

if __name__ == "__main__":
    main()
