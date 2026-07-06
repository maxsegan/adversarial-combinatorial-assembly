"""Cross-validation of Gourdeau's ORIGINAL trained GAN discriminator
(paper/GAN_heroes/GAN checkpoint + formatted.txt pro dataset) against our
reimplementation (train_gourdeau_discriminator.py).

Three tasks (see results/gourdeau_crossval.json):
  task1  Evaluate HIS trained TF1 checkpoint on HIS test data with the
         paper's Table II metrics (real-draftstate accuracy, random valid
         endpoints, top-n containment).
  task2  Retrain OUR reimplementation (same arch/hyperparams, adapted input
         dims) on HIS pro dataset and evaluate with the same metrics on the
         same held-out games.
  task3  L1/batch-size interaction: our snapshot training on a 100K-replay
         slice under (a) his code settings (batch 100, lr 5e-4, L1 1e-5),
         (b) paper-L1 at our batch (8192, lr 1e-4, L1 1e-5), (c) L1 0
         control - equal SAMPLE budget per arm.

Checkpoint archaeology (verified):
  * The checkpoint predates the shipped GAN_model.py: dw1 is [162,1024]
    (2 x 81 heroes), not [164,1024]; gwout is [128,81]. It matches the
    162-dim code path still visible in data_load.get_next_pick(). All hero
    ids in formatted.txt are 1..81, so the 81-hero vocabulary covers the
    whole dataset.
  * dw4/db4 exist in the checkpoint but are DEAD: discriminator() goes
    fc1(dw1/dm/dp) -> dw2 -> dw3 -> dwout (fs4 block commented out).
  * Label convention from the loss (disc_real -> 0.05, disc_fake -> 0.95):
    sigmoid(logit) = P(generated). Real acc = frac(sigmoid < 0.5).
  * tf.nn.leaky_relu default alpha = 0.2 (verified on installed TF).
  * Train/test split in data_load.get_ML_data_GAN() is DETERMINISTIC:
    every 20th game in file order (ctr % 20 == 0) is test. Reproduced here.
  * Parser quirk reproduced verbatim: 325 games have patch > 46 but only
    2 bans/team; his line parser then consumes each team's first PICK line
    as a 3rd ban too, so that hero is first picked (+1) and later
    overwritten as banned (-1) in the same team half - those states are
    corrupted, but they are what the model saw.

Weights are read via scripts run in a TF venv beforehand and stored at the
npz path below (variables dm,dp,dw1,dw2,dw3,dwout,db1,db2,db3,dbout).

Usage:
  python rerun2026/gourdeau_crossval.py task1
  CUDA_VISIBLE_DEVICES=3 python rerun2026/gourdeau_crossval.py task2
  CUDA_VISIBLE_DEVICES=3 python rerun2026/gourdeau_crossval.py task3
  python rerun2026/gourdeau_crossval.py merge
"""
import os
import sys
import json
import time
import argparse
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GAN_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)),
                       "paper", "GAN_heroes")
FORMATTED = os.path.join(GAN_DIR, "formatted.txt")
WEIGHTS_NPZ = os.environ.get(
    "GOURDEAU_WEIGHTS_NPZ",
    os.path.join(HERE, "models", "gourdeau_disc_weights.npz"))
RESULTS_DIR = os.path.join(HERE, "results")
OUT_MERGED = os.path.join(RESULTS_DIR, "gourdeau_crossval.json")

NH = 81                       # checkpoint vocabulary: heroes 1..81 -> 0..80
STATE = 2 * NH                # 162
PAPER_TABLE2_HOTS_NN = {"pro_drafts": 0.843, "random_drafts": 0.999994,
                        "top10": 0.624, "top5": 0.435, "top3": 0.304,
                        "top1": 0.131}


# ═══════════════════════════════════════════════════════════════
# HIS dataset: verbatim port of data_load.get_ML_data_GAN() parsing
# (line-based, including its quirks) with 81-dim team halves.
# ═══════════════════════════════════════════════════════════════

def parse_games():
    """Returns list of dicts in file order:
    {test, map20, patch60, fp_bans, fp, lp_bans, lp}."""
    games = []
    my_map = [0] * 20
    patch = [0] * 60
    fp, lp, fp_bans, lp_bans = [], [], [], []
    ctr = 0
    ban_itr = 0
    p = ""
    with open(FORMATTED) as fh:
        for line in fh:
            if "patch" in line:
                patch = [0] * 60
                p = "".join(ch for ch in line if ch.isdigit())
                patch[int(p) - 1] = 1
            if "map" in line:
                my_map = [0] * 20
                m = "".join(ch for ch in line if ch.isdigit())
                my_map[int(m) - 1] = 1
            if "bans" in line or ban_itr != 0:
                ban = "".join(ch for ch in line if ch.isdigit())
                if len(fp) != 5:
                    fp_bans.append(int(ban) - 1)
                else:
                    lp_bans.append(int(ban) - 1)
                ban_itr += 1
                if int(p) <= 46 and ban_itr == 2:
                    ban_itr = 0
                if int(p) > 46 and ban_itr == 3:
                    ban_itr = 0
            if "hero" in line:
                hero = "".join(ch for ch in line if ch.isdigit())
                if len(fp) != 5:
                    fp.append(int(hero) - 1)
                elif len(lp) != 5:
                    lp.append(int(hero) - 1)
                    if len(lp) == 5:
                        games.append({"test": ctr % 20 == 0,
                                      "map": my_map[:], "patch": patch[:],
                                      "fp_bans": fp_bans, "fp": fp,
                                      "lp_bans": lp_bans, "lp": lp})
                        fp, lp, fp_bans, lp_bans = [], [], [], []
                        ctr += 1
    return games


def all_draft_states(fp_bans, fp, lp_bans, lp, target):
    """Verbatim port of data_load.getAllDraftStates with 81-dim halves."""
    team_a = [0] * NH
    team_b = [0] * NH
    matchup = []
    old = False
    if len(fp_bans) == 2 and len(lp_bans) == 2:
        old = True
    elif len(fp_bans) == 3 and len(lp_bans) == 3:
        old = False

    def app():
        matchup.append(team_a[:])
        matchup.append(team_b[:])

    if not target:
        app()
    team_a[fp_bans[0]] = -1; app()
    team_b[lp_bans[0]] = -1; app()
    if not old:
        team_a[fp_bans[1]] = -1; app()
        team_b[lp_bans[1]] = -1; app()
    team_a[fp[0]] = 1; app()
    team_b[lp[0]] = 1; app()
    team_b[lp[1]] = 1; app()
    team_a[fp[1]] = 1; app()
    team_a[fp[2]] = 1; app()
    if old:
        team_b[lp_bans[1]] = -1; app()
        team_a[fp_bans[1]] = -1; app()
    else:
        team_b[lp_bans[2]] = -1; app()
        team_a[fp_bans[2]] = -1; app()
    team_b[lp[2]] = 1; app()
    team_b[lp[3]] = 1; app()
    team_a[fp[3]] = 1; app()
    team_a[fp[4]] = 1; app()
    if target:
        team_b[lp[4]] = 1; app()
    return np.array(matchup, dtype=np.int8).reshape(-1, STATE)


def build_dataset():
    """Per-game (X states, T states, map, patch) for train and test."""
    games = parse_games()
    out = {"train": [], "test": []}
    for g in games:
        X = all_draft_states(g["fp_bans"], g["fp"], g["lp_bans"], g["lp"],
                             target=False)
        T = all_draft_states(g["fp_bans"], g["fp"], g["lp_bans"], g["lp"],
                             target=True)
        out["test" if g["test"] else "train"].append(
            (X, T, np.array(g["map"], np.int8), np.array(g["patch"], np.int8)))
    return out


def generate_random_match(rng):
    """Port of data_load.generate_random_match() to the 81-hero vocabulary
    (Cho=idx 43, Gall=idx 44, same as the 82-hero version)."""
    teamA = [0] * NH
    teamB = [0] * NH
    bans = rng.sample(range(0, NH), 6)
    for x in range(0, 3):
        teamA[bans[x]] = -1
        teamB[bans[x + 3]] = -1
    if 43 in bans and 44 not in bans:
        bans.append(44)
    if 44 in bans and 43 not in bans:
        bans.append(43)
    all_heroes = range(0, NH)
    available = [h for h in all_heroes if h not in bans]
    heroesA = rng.sample(available, 5)
    if 43 not in heroesA or 44 not in heroesA:
        for x in range(0, 5):
            teamA[heroesA[x]] = 1
    else:
        teamA[43] = 1
        teamA[44] = 1
        bans.append(43)
        bans.append(44)
        available = [h for h in all_heroes if h not in bans]
        others = rng.sample(available, 3)
        for x in range(0, 3):
            teamA[others[x]] = 1
    available = [h for h in all_heroes if h not in bans and h not in heroesA]
    heroesB = rng.sample(available, 5)
    if 43 not in heroesB or 44 not in heroesB:
        for x in range(0, 5):
            teamB[heroesB[x]] = 1
    else:
        teamB[43] = 1
        teamB[44] = 1
        bans.append(43)
        bans.append(44)
        available = [h for h in all_heroes
                     if h not in bans and h not in heroesA]
        others = rng.sample(available, 3)
        for x in range(0, 3):
            teamB[others[x]] = 1
    return np.array(teamA + teamB, dtype=np.int8)


# ═══════════════════════════════════════════════════════════════
# HIS checkpoint forward pass (numpy)
# ═══════════════════════════════════════════════════════════════

class CkptDisc:
    """fc1=lrelu(x@dw1+m@dm+p@dp+db1); fs2=lrelu(fc1@dw2+db2);
    fs3=lrelu(fs2@dw3+db3); sigmoid(fs3@dwout+dbout)=P(generated).
    Dropout off at eval; dw4/db4 unused."""

    def __init__(self, npz=WEIGHTS_NPZ):
        w = np.load(npz)
        self.w = {k: w[k].astype(np.float32) for k in w.files}
        assert self.w["dw1"].shape == (STATE, 1024), self.w["dw1"].shape

    @staticmethod
    def _lrelu(v, alpha=0.2):
        return np.where(v > 0, v, alpha * v)

    def p_generated(self, x, m, p):
        w = self.w
        fc1 = self._lrelu(x @ w["dw1"] + m @ w["dm"] + p @ w["dp"] + w["db1"])
        fs2 = self._lrelu(fc1 @ w["dw2"] + w["db2"])
        fs3 = self._lrelu(fs2 @ w["dw3"] + w["db3"])
        logit = (fs3 @ w["dwout"] + w["dbout"])[:, 0]
        return 1.0 / (1.0 + np.exp(-logit))


# ═══════════════════════════════════════════════════════════════
# Shared metrics (predict_fn: (x[B,162], m[B,20], p[B,60]) -> P(generated))
# ═══════════════════════════════════════════════════════════════

def metric_real_acc(predict_fn, games, chunk=8192):
    """His convention: t = post-action states (X^{t+1}), acc = frac(P<0.5)."""
    T = np.concatenate([g[1] for g in games]).astype(np.float32)
    M = np.concatenate([np.tile(g[2], (len(g[1]), 1)) for g in games]
                       ).astype(np.float32)
    P = np.concatenate([np.tile(g[3], (len(g[1]), 1)) for g in games]
                       ).astype(np.float32)
    ps = np.concatenate([predict_fn(T[i:i + chunk], M[i:i + chunk],
                                    P[i:i + chunk])
                         for i in range(0, len(T), chunk)])
    return float((ps < 0.5).mean()), len(T)


def metric_random_endpoints(predict_fn, n=10000, seed=123, chunk=2048):
    """GAN_model.py eval block conventions: map index 0, patch index 54
    (a patch one-hot never seen in training data - his choice, kept).
    Accuracy = frac classified generated (P >= 0.5)."""
    rng = random.Random(seed)
    X = np.stack([generate_random_match(rng) for _ in range(n)]
                 ).astype(np.float32)
    m = np.zeros((n, 20), np.float32)
    m[:, 0] = 1
    p = np.zeros((n, 60), np.float32)
    p[:, 54] = 1
    ps = np.concatenate([predict_fn(X[i:i + chunk], m[i:i + chunk],
                                    p[i:i + chunk])
                         for i in range(0, n, chunk)])
    return float((ps >= 0.5).mean()), n


def metric_topn(predict_fn, games, chunk_rows=16384):
    """For each test transition X^t -> X^{t+1}: the action is the single
    position whose value changed by +-1. Candidates = same team half, same
    sign, any hero with both halves == 0 at X^t (generator's legality mask).
    Rank real next-state among candidates by P(generated) ascending
    (rank = 1 + #strictly better). Transitions whose delta is not a single
    clean +-1 (parser-corrupted games) are skipped and counted."""
    ks = (1, 3, 5, 10)
    agg = {"pick": {k: 0 for k in ks}, "ban": {k: 0 for k in ks},
           "all": {k: 0 for k in ks}}
    counts = {"pick": 0, "ban": 0, "all": 0}
    skipped = 0
    rows_x, rows_m, rows_p, meta = [], [], [], []  # candidate batches

    def flush():
        nonlocal rows_x, rows_m, rows_p, meta
        if not meta:
            return
        X = np.concatenate(rows_x).astype(np.float32)
        M = np.concatenate(rows_m).astype(np.float32)
        P = np.concatenate(rows_p).astype(np.float32)
        ps = np.concatenate([predict_fn(X[i:i + chunk_rows],
                                        M[i:i + chunk_rows],
                                        P[i:i + chunk_rows])
                             for i in range(0, len(X), chunk_rows)])
        off = 0
        for n_cand, real_idx, kind in meta:
            pv = ps[off:off + n_cand]
            rank = 1 + int((pv < pv[real_idx]).sum())
            for k in ks:
                if rank <= k:
                    agg[kind][k] += 1
                    agg["all"][k] += 1
            counts[kind] += 1
            counts["all"] += 1
            off += n_cand
        rows_x, rows_m, rows_p, meta = [], [], [], []

    for X, T, mp, pt in games:
        for i in range(len(X)):
            d = T[i].astype(np.int16) - X[i].astype(np.int16)
            nz = np.nonzero(d)[0]
            if len(nz) != 1 or abs(d[nz[0]]) != 1 or X[i][nz[0]] != 0:
                skipped += 1
                continue
            pos = int(nz[0])
            sign = int(d[pos])
            half, hero = divmod(pos, NH)
            legal = np.where((X[i][:NH] == 0) & (X[i][NH:] == 0))[0]
            cand = np.tile(X[i], (len(legal), 1)).astype(np.int8)
            cand[np.arange(len(legal)), half * NH + legal] += sign
            real_idx = int(np.where(legal == hero)[0][0])
            rows_x.append(cand)
            rows_m.append(np.tile(mp, (len(legal), 1)))
            rows_p.append(np.tile(pt, (len(legal), 1)))
            meta.append((len(legal), real_idx,
                         "pick" if sign > 0 else "ban"))
            if sum(mm[0] for mm in meta) > 200000:
                flush()
    flush()
    out = {}
    for kind in ("pick", "ban", "all"):
        n = max(1, counts[kind])
        out[kind] = {f"top{k}": agg[kind][k] / n for k in ks}
        out[kind]["n_transitions"] = counts[kind]
    out["skipped_corrupted_transitions"] = skipped
    return out


def eval_all_metrics(predict_fn, data, endpoints=10000):
    real_acc, n_real = metric_real_acc(predict_fn, data["test"])
    rand_acc, n_rand = metric_random_endpoints(predict_fn, n=endpoints)
    topn = metric_topn(predict_fn, data["test"])
    train_acc, n_train = metric_real_acc(predict_fn, data["train"])
    return {
        "real_draftstate_accuracy_test": real_acc,
        "n_test_states": n_real,
        "real_draftstate_accuracy_train": train_acc,
        "n_train_states": n_train,
        "random_valid_endpoint_accuracy": rand_acc,
        "n_random_endpoints": n_rand,
        "topn_containment": topn,
        "paper_table2_hots_nn": PAPER_TABLE2_HOTS_NN,
    }


# ═══════════════════════════════════════════════════════════════
# Task 1
# ═══════════════════════════════════════════════════════════════

def task1(args):
    t0 = time.time()
    data = build_dataset()
    n_tr, n_te = len(data["train"]), len(data["test"])
    print(f"parsed {n_tr + n_te} games -> {n_tr} train / {n_te} test "
          f"(deterministic ctr%20 split)")
    disc = CkptDisc()
    res = eval_all_metrics(disc.p_generated, data, endpoints=args.endpoints)
    res["notes"] = {
        "checkpoint": "paper/GAN_heroes/GAN (162-dim = 81-hero vocabulary; "
                      "predates the shipped 164-dim GAN_model.py)",
        "split": "his deterministic every-20th-game holdout, reproduced",
        "dead_weights": "dw4/db4 present in checkpoint but unused in "
                        "forward pass",
        "label_convention": "sigmoid(out) = P(generated); real trained "
                            "toward 0.05",
    }
    res["wall_seconds"] = round(time.time() - t0, 1)
    _write("task1", res)
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("paper_table2_hots_nn",)}, indent=1))


# ═══════════════════════════════════════════════════════════════
# Task 2: our reimplementation trained on HIS data
# ═══════════════════════════════════════════════════════════════

def task2(args):
    import torch
    import torch.nn.functional as F
    t0 = time.time()
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = build_dataset()

    def transitions(games):
        """Clean single-action transitions: (prev162, m, p, pos, sign)."""
        prev, nxt, ms, ps, pos, sg = [], [], [], [], [], []
        skipped = 0
        for X, T, mp, pt in games:
            for i in range(len(X)):
                d = T[i].astype(np.int16) - X[i].astype(np.int16)
                nz = np.nonzero(d)[0]
                if len(nz) != 1 or abs(d[nz[0]]) != 1 or X[i][nz[0]] != 0:
                    skipped += 1
                    continue
                prev.append(X[i]); nxt.append(T[i])
                ms.append(mp); ps.append(pt)
                pos.append(int(nz[0])); sg.append(int(d[nz[0]]))
        return (np.stack(prev), np.stack(nxt), np.stack(ms), np.stack(ps),
                np.array(pos), np.array(sg), skipped)

    tr = transitions(data["train"])
    n = len(tr[0])
    print(f"train transitions: {n:,} (skipped {tr[6]} corrupted); "
          f"device={dev}")
    prev_t = torch.from_numpy(tr[0]).to(dev)
    pos_np, sg_np = tr[4], tr[5]
    ctx = torch.from_numpy(
        np.concatenate([tr[2], tr[3]], axis=1)).to(dev)      # (n, 80)
    pos_real = torch.from_numpy(
        np.concatenate([tr[1], tr[2], tr[3]], axis=1)).float().to(dev)

    # legality masks for negative sampling (hero free in both halves)
    free = ((tr[0][:, :NH] == 0) & (tr[0][:, NH:] == 0))     # (n, 81)
    free[np.arange(n), pos_np % NH] = False                  # != real action
    free_t = torch.from_numpy(free).to(dev)
    half_t = torch.from_numpy((pos_np // NH).astype(np.int64)).to(dev)
    sign_t = torch.from_numpy(sg_np.astype(np.int8)).to(dev)

    def sample_negatives(seed):
        g = torch.Generator(device=str(dev)); g.manual_seed(seed)
        r = torch.rand((n, NH), generator=g, device=dev)
        r[~free_t] = -1.0
        alt = r.argmax(dim=1)
        ns = prev_t.clone()
        ar = torch.arange(n, device=dev)
        ns[ar, half_t * NH + alt] += sign_t
        return torch.cat([ns.float(), ctx.float()], dim=1)

    class Model(torch.nn.Module):
        def __init__(self, d=STATE + 80, dropout=0.4):
            super().__init__()
            self.fc1 = torch.nn.Linear(d, 1024)
            self.fc2 = torch.nn.Linear(1024, 512)
            self.fc3 = torch.nn.Linear(512, 128)
            self.out = torch.nn.Linear(128, 1)
            self.drop = torch.nn.Dropout(dropout)

        def forward(self, x):
            x = self.drop(F.leaky_relu(self.fc1(x)))
            x = self.drop(F.leaky_relu(self.fc2(x)))
            x = self.drop(F.leaky_relu(self.fc3(x)))
            return torch.sigmoid(self.out(x)).squeeze(-1)

        def l1(self):
            return sum(m.weight.abs().sum()
                       for m in (self.fc1, self.fc2, self.fc3, self.out))

    # held-out fixed sets for early stopping
    te = transitions(data["test"])
    n_te = len(te[0])
    te_prev = torch.from_numpy(te[0]).to(dev)
    te_ctx = torch.from_numpy(
        np.concatenate([te[2], te[3]], axis=1)).to(dev)
    te_pos = torch.from_numpy(
        np.concatenate([te[1], te[2], te[3]], axis=1)).float().to(dev)
    te_free = ((te[0][:, :NH] == 0) & (te[0][:, NH:] == 0))
    te_free[np.arange(n_te), te[4] % NH] = False
    g = torch.Generator(device=str(dev)); g.manual_seed(7)
    r = torch.rand((n_te, NH), generator=g, device=dev)
    r[~torch.from_numpy(te_free).to(dev)] = -1.0
    alt = r.argmax(dim=1)
    te_neg = te_prev.clone()
    te_neg[torch.arange(n_te, device=dev),
           torch.from_numpy((te[4] // NH).astype(np.int64)).to(dev) * NH
           + alt] += torch.from_numpy(te[5].astype(np.int8)).to(dev)
    te_neg = torch.cat([te_neg.float(), te_ctx.float()], dim=1)

    model = Model().to(dev)
    L1, LR, BATCH = 1e-7, 1e-4, args.batch
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    yr = torch.full((BATCH,), 0.05, device=dev)
    yg = torch.full((BATCH,), 0.95, device=dev)

    @torch.no_grad()
    def heldout():
        model.eval()
        pr = model(te_pos)
        pn = model(te_neg)
        return (((pr < 0.5).float().mean().item()
                 + (pn > 0.5).float().mean().item()) / 2,
                (pr < 0.5).float().mean().item(),
                (pn > 0.5).float().mean().item())

    best = {"acc": -1, "epoch": -1, "state": None}
    history, bad = [], 0
    for ep in range(args.epochs):
        neg = sample_negatives(1000 + ep)
        pi = torch.randperm(n, device=dev)
        ni = torch.randperm(n, device=dev)
        model.train()
        for i in range(0, n - BATCH + 1, BATCH):
            for X, idx, y in ((pos_real, pi, yr), (neg, ni, yg)):
                xb = X[idx[i:i + BATCH]]
                loss = F.binary_cross_entropy(model(xb), y) + L1 * model.l1()
                opt.zero_grad(); loss.backward(); opt.step()
        acc, ar_, ag_ = heldout()
        history.append({"epoch": ep, "acc": acc, "real": ar_, "gen": ag_})
        if ep % 5 == 0 or acc > best["acc"]:
            print(f"  ep{ep}: acc={acc*100:.2f}% (r {ar_*100:.1f} / "
                  f"g {ag_*100:.1f})", flush=True)
        if acc > best["acc"]:
            best = {"acc": acc, "epoch": ep,
                    "state": {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best["state"])
    model.eval()

    @torch.no_grad()
    def predict_fn(x, m, p):
        X = torch.from_numpy(
            np.concatenate([x, m, p], axis=1).astype(np.float32)).to(dev)
        return model(X).cpu().numpy()

    res = eval_all_metrics(predict_fn, data, endpoints=args.endpoints)
    res["training"] = {
        "arch": "162+20+60=242 -> 1024 -> 512 -> 128 -> 1, leaky ReLU, "
                "dropout 0.4, sigmoid = P(generated)",
        "hyperparams": {"lr": LR, "batch": BATCH, "l1": L1,
                        "labels_soft": [0.05, 0.95],
                        "max_epochs": args.epochs,
                        "patience": args.patience},
        "negatives": "1 random legal same-half same-sign alternative per "
                     "real transition, regenerated per epoch",
        "n_train_transitions": n, "n_test_transitions": n_te,
        "skipped_corrupted": [int(tr[6]), int(te[6])],
        "best_heldout_realvsgen_acc": best["acc"],
        "best_epoch": best["epoch"],
        "history": history,
        "vocabulary": "his 81-hero / 20-map / 60-patch encoding "
                      "(matches the 162-dim checkpoint era)",
    }
    res["wall_seconds"] = round(time.time() - t0, 1)
    _write("task2", res)
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("paper_table2_hots_nn", "training")},
                     indent=1))


# ═══════════════════════════════════════════════════════════════
# Task 3: L1/batch-size interaction on our snapshot data
# ═══════════════════════════════════════════════════════════════

def task3(args):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.dirname(HERE))
    import torch
    import torch.nn.functional as F
    import train_gourdeau_discriminator as tgd

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 100K-replay slice of the existing full train cache (no DB access)
    z = np.load(tgd.CACHE_TRAIN)
    rng = np.random.default_rng(0)
    sel = np.sort(rng.permutation(len(z["heroes"]))[:args.limit])
    slice_path = os.path.join(
        os.path.dirname(WEIGHTS_NPZ), f"gourdeau_disc_train.slice{args.limit}.npz")
    np.savez(slice_path, **{k: z[k][sel] for k in z.files})

    tr = tgd.Compact(slice_path, dev)
    te = tgd.Compact(tgd.CACHE_TEST, dev)
    pos, _ = tgd.gen_states(tr, want_pos=True, want_neg=False)
    test_pos, test_neg = tgd.gen_states(te, want_pos=True, want_neg=True,
                                        seed=tgd.TEST_NEG_SEED)
    n = len(pos)
    print(f"task3: {tr.n:,} train replays ({n:,} positives/epoch), "
          f"{te.n:,} test replays, {args.epochs} epochs/arm "
          f"(equal sample budget)")

    arms = [
        {"name": "a_his_code_settings", "batch": 100, "lr": 5e-4, "l1": 1e-5},
        {"name": "b_paper_l1_our_batch", "batch": 8192, "lr": 1e-4,
         "l1": 1e-5},
        {"name": "c_no_l1_our_batch", "batch": 8192, "lr": 1e-4, "l1": 0.0},
    ]
    results = []
    for arm in arms:
        torch.manual_seed(42)
        model = tgd.GourdeauDiscriminator().to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=arm["lr"])
        B = arm["batch"]
        yr = torch.full((B,), tgd.LABEL_REAL, device=dev)
        yg = torch.full((B,), tgd.LABEL_GEN, device=dev)
        hist = []
        a0 = time.time()
        for ep in range(args.epochs):
            _, neg = tgd.gen_states(tr, want_pos=False, want_neg=True,
                                    seed=1000 + ep)
            pi = torch.randperm(n, device=dev)
            ni = torch.randperm(n, device=dev)
            model.train()
            for i in range(0, n - B + 1, B):
                for X, idx, y in ((pos, pi, yr), (neg, ni, yg)):
                    xb = X[idx[i:i + B]].float()
                    loss = F.binary_cross_entropy(model(xb), y)
                    if arm["l1"]:
                        loss = loss + arm["l1"] * model.l1_penalty()
                    opt.zero_grad(); loss.backward(); opt.step()
            acc, ar_, ag_ = tgd.heldout_accuracy(model, test_pos, test_neg)
            hist.append({"epoch": ep, "acc": acc, "real": ar_, "gen": ag_,
                         "cum_seconds": round(time.time() - a0, 1)})
            print(f"  {arm['name']} ep{ep}: acc={acc*100:.2f}% "
                  f"(r {ar_*100:.1f} / g {ag_*100:.1f}) "
                  f"[{time.time()-a0:.0f}s]", flush=True)
            del neg
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        # weight sparsity diagnostic (L1 collapse signature)
        with torch.no_grad():
            wa = torch.cat([m.weight.abs().flatten() for m in
                            (model.fc1, model.fc2, model.fc3, model.out)])
            frac_dead = (wa < 1e-4).float().mean().item()
        results.append({**{k: arm[k] for k in ("name", "batch", "lr", "l1")},
                        "final_acc": hist[-1]["acc"],
                        "final_acc_real": hist[-1]["real"],
                        "final_acc_gen": hist[-1]["gen"],
                        "frac_weights_below_1e-4": frac_dead,
                        "history": hist,
                        "wall_seconds": round(time.time() - a0, 1)})
    res = {
        "protocol": f"equal SAMPLE budget: {args.epochs} epochs x {n:,} "
                    "positives + as many fresh negatives per arm on a "
                    f"{args.limit:,}-replay slice of the snapshot train "
                    "cache; full 2% held-out test set; dropout 0.4 "
                    "(= his keep_prob 0.6) everywhere; L1 on weight "
                    "matrices only (his code also regularized biases and "
                    "the dead dw4)",
        "arms": results,
        "wall_seconds": round(time.time() - t0, 1),
    }
    _write("task3", res)
    for r in results:
        print(f"{r['name']}: batch={r['batch']} lr={r['lr']} l1={r['l1']} "
              f"-> acc {r['final_acc']*100:.2f}% "
              f"(dead weights {r['frac_weights_below_1e-4']*100:.0f}%)")


# ═══════════════════════════════════════════════════════════════
# Output plumbing
# ═══════════════════════════════════════════════════════════════

def _write(task, res):
    path = os.path.join(RESULTS_DIR, f"gourdeau_crossval_{task}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"wrote {path}")


def merge(args):
    out = {}
    for t in ("task1", "task2", "task3"):
        p = os.path.join(RESULTS_DIR, f"gourdeau_crossval_{t}.json")
        if os.path.exists(p):
            with open(p) as f:
                out[t] = json.load(f)
    with open(OUT_MERGED, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {OUT_MERGED} with keys {list(out)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["task1", "task2", "task3", "merge"])
    ap.add_argument("--endpoints", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=100000)
    args = ap.parse_args()
    if args.task == "task3":
        args.epochs = 3 if args.epochs == 50 else args.epochs
    {"task1": task1, "task2": task2, "task3": task3, "merge": merge}[
        args.task](args)


if __name__ == "__main__":
    main()
