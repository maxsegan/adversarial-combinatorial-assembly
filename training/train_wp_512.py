#!/usr/bin/env python3
"""Train all 4 WP model variants with 512→256→128 architecture."""
import os, sys, random, time, json
import numpy as np
import torch
import torch.nn as nn
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shared import load_replay_data, split_data, HEROES, HERO_TO_IDX
from sweep_enriched_wp import (
    StatsCache, WinProbEnrichedModel, FEATURE_GROUPS, FEATURE_GROUP_DIMS,
    compute_group_indices, precompute_all_features, extract_features,
)
from train_partial_wp import PartialStateWP
from experiment_synthetic_augmentation import generate_synthetic_data_v2, ENRICHED_GROUPS

HIDDEN = [512, 256, 128]

# Build wp_cols at module level
_gi = compute_group_indices()
WP_COLS = []
for g in ENRICHED_GROUPS:
    s, e = _gi[g]
    WP_COLS.extend(range(s, e))
WP_INPUT_DIM = 197 + sum(FEATURE_GROUP_DIMS[g] for g in ENRICHED_GROUPS)
ALL_MASK = [True] * len(FEATURE_GROUPS)


def _extract_partial_chunk(args):
    chunk, stats_data, mode = args
    s = object.__new__(StatsCache)
    s.hero_wr = stats_data['hero_wr']; s.hero_meta = stats_data['hero_meta']
    s.hero_map_wr = stats_data['hero_map_wr']; s.pairwise = stats_data['pairwise']
    s.comp_data = stats_data['comp_data']

    fl, sl, ll = [], [], []
    for r in chunk:
        do = r.get('draft_order')
        if not do or len(do) != 16: continue
        gm, ti = r['game_map'], r['skill_tier']
        lab = float(r['winner'] == 0)
        t0s, t1s = set(r.get('team0_heroes', [])), set(r.get('team1_heroes', []))
        t0h, t1h = [], []
        for st in do:
            if str(st.get('type', '')) != '1': continue
            h = st.get('hero')
            if not h or h not in HERO_TO_IDX: continue
            if h in t0s: t0h.append(h)
            elif h in t1s: t1h.append(h)
            else: continue
            try:
                d = {'team0_heroes': sorted(t0h, key=lambda x: HERO_TO_IDX.get(x, 0)),
                     'team1_heroes': sorted(t1h, key=lambda x: HERO_TO_IDX.get(x, 0)),
                     'game_map': gm, 'skill_tier': ti, 'winner': 0}
                b, e = extract_features(d, s, ALL_MASK)
                f = np.concatenate([b, e[WP_COLS]]) if mode == 'partial' else b
                pn = min(max(int(st.get('pick_number', 0)), 0), 15)
                fl.append(f); sl.append(pn); ll.append(lab)
                ds = {'team0_heroes': sorted(t1h, key=lambda x: HERO_TO_IDX.get(x, 0)),
                      'team1_heroes': sorted(t0h, key=lambda x: HERO_TO_IDX.get(x, 0)),
                      'game_map': gm, 'skill_tier': ti, 'winner': 0}
                bs, es = extract_features(ds, s, ALL_MASK)
                fs = np.concatenate([bs, es[WP_COLS]]) if mode == 'partial' else bs
                fl.append(fs); sl.append(pn); ll.append(1.0 - lab)
            except:
                continue
    if not fl:
        return np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    return np.array(fl, dtype=np.float32), np.array(sl, dtype=np.int64), np.array(ll, dtype=np.float32)


def parallel_extract_partial(all_data, stats_data, mode, cache_path=None, n_workers=32):
    if cache_path and os.path.exists(cache_path):
        print(f'  Loading cached {mode} features from {cache_path}')
        c = np.load(cache_path)
        return c['features'], c['steps'], c['labels']

    chunk_size = max(1, len(all_data) // n_workers)
    chunks = [all_data[i:i + chunk_size] for i in range(0, len(all_data), chunk_size)]
    print(f'  Parallel {mode} extraction: {len(all_data)} replays, {len(chunks)} chunks, {n_workers} workers')

    with mp.Pool(n_workers) as pool:
        results = pool.map(_extract_partial_chunk,
                           [(c, stats_data, mode) for c in chunks])

    feats = np.concatenate([r[0] for r in results if len(r[0]) > 0])
    steps = np.concatenate([r[1] for r in results if len(r[1]) > 0])
    labels = np.concatenate([r[2] for r in results if len(r[2]) > 0])

    if cache_path:
        print(f'  Caching to {cache_path}')
        np.savez_compressed(cache_path, features=feats, steps=steps, labels=labels)
    return feats, steps, labels


def main():
    device = torch.device('cuda')
    criterion = nn.BCELoss()

    data = load_replay_data()
    train_data, test_data = split_data(data, test_frac=0.15)
    stats = StatsCache()

    stats_data = {
        'hero_wr': stats.hero_wr, 'hero_meta': stats.hero_meta,
        'hero_map_wr': stats.hero_map_wr, 'pairwise': stats.pairwise,
        'comp_data': stats.comp_data,
    }

    # Cached full-state features for enriched/augmented
    train_base, train_enriched, train_labels = precompute_all_features(
        train_data, stats, cache_path='training/feature_cache/train_features.npz')
    test_base, test_enriched, test_labels = precompute_all_features(
        test_data, stats, cache_path='training/feature_cache/test_features.npz')

    train_X_e = torch.cat([train_base, train_enriched[:, WP_COLS]], dim=1).to(device)
    test_X_e = torch.cat([test_base, test_enriched[:, WP_COLS]], dim=1).to(device)
    train_y = train_labels.to(device)
    test_y = test_labels.to(device)

    def train_model(model, tX, teX, ty, tey, name, lr=5e-4, epochs=200, patience=25):
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=1e-5)
        bl, ba, bs = float('inf'), 0, None
        pat = 0; n = len(tX)
        for ep in range(epochs):
            model.train()
            pm = torch.randperm(n, device=device)
            for i in range(0, n, 4096):
                idx = pm[i:i + 4096]
                loss = criterion(model(tX[idx]), ty[idx])
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
            model.eval()
            with torch.no_grad():
                tp = model(teX); tl = criterion(tp, tey).item()
                ta = ((tp > 0.5).float() == tey).float().mean().item() * 100
            if tl < bl:
                bl, ba = tl, ta
                bs = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                pat = 0
            else:
                pat += 1
                if pat >= patience: break
            if (ep + 1) % 20 == 0:
                print(f'  {name} ep{ep+1}: acc={ta:.2f}% best={ba:.2f}%')
        model.load_state_dict(bs); model.eval()
        return model, ba

    # 1. Enriched 512
    print('Training Enriched-512...')
    t0 = time.time()
    m, acc_e = train_model(WinProbEnrichedModel(WP_INPUT_DIM, HIDDEN, dropout=0.3),
                           train_X_e, test_X_e, train_y, test_y, 'Enr-512')
    torch.save(m.cpu().state_dict(), 'training/wp_enriched_512.pt')
    print(f'Enriched-512: {acc_e:.2f}% ({time.time()-t0:.0f}s)')

    # 2. Augmented 512
    print('\nTraining Augmented-512...')
    comp_data = json.load(open('src/lib/data/compositions.json'))
    syn, _ = generate_synthetic_data_v2(train_data, comp_data, stats, unseen_wr=10.0, unseen_volume=100)
    sb, se, sl = [], [], []
    for d in syn:
        try:
            b, e = extract_features(d, stats, ALL_MASK)
            sb.append(b); se.append(e[WP_COLS]); sl.append(float(d['winner'] == 0))
        except:
            continue
    sX = torch.cat([torch.tensor(np.array(sb, dtype=np.float32)),
                    torch.tensor(np.array(se, dtype=np.float32))], dim=1).to(device)
    sy = torch.tensor(np.array(sl, dtype=np.float32)).to(device)
    aX = torch.cat([train_X_e, sX]); ay = torch.cat([train_y, sy])
    pm = torch.randperm(len(aX)); aX = aX[pm]; ay = ay[pm]
    t0 = time.time()
    m, acc_a = train_model(WinProbEnrichedModel(WP_INPUT_DIM, HIDDEN, dropout=0.3),
                           aX, test_X_e, ay, test_y, 'Aug-512')
    torch.save(m.cpu().state_dict(), 'training/wp_augmented_512.pt')
    print(f'Augmented-512: {acc_a:.2f}% ({time.time()-t0:.0f}s)')

    # 3 & 4: Parallel step-conditioned extraction
    os.makedirs('training/feature_cache', exist_ok=True)
    all_data = train_data + test_data

    print('\nExtracting partial features (parallel)...')
    t0 = time.time()
    F_p, S_p, L_p = parallel_extract_partial(all_data, stats_data, 'partial',
                                              'training/feature_cache/partial_step_features.npz')
    print(f'  {len(L_p):,} samples in {time.time()-t0:.0f}s')

    print('Extracting base features (parallel)...')
    t0 = time.time()
    F_b, S_b, L_b = parallel_extract_partial(all_data, stats_data, 'base',
                                              'training/feature_cache/base_step_features.npz')
    print(f'  {len(L_b):,} samples in {time.time()-t0:.0f}s')

    # 3. Partial-512
    print('\nTraining Partial-512...')
    nt = int(len(F_p) * 0.15); rng = np.random.RandomState(42); ix = rng.permutation(len(F_p))
    Xte = torch.tensor(F_p[ix[:nt]]).to(device); Ste = torch.tensor(S_p[ix[:nt]]).to(device)
    Yte = torch.tensor(L_p[ix[:nt]]).to(device)
    Xtr = torch.tensor(F_p[ix[nt:]]).to(device); Str = torch.tensor(S_p[ix[nt:]]).to(device)
    Ytr = torch.tensor(L_p[ix[nt:]]).to(device)

    t0 = time.time()
    pm2 = PartialStateWP(input_dim=WP_INPUT_DIM, step_embed_dim=8, hidden=(512, 256, 128)).to(device)
    op = torch.optim.AdamW(pm2.parameters(), lr=1e-3, weight_decay=1e-3)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(op, T_max=50)
    ba_p, bs_p = 0, None; n = len(Xtr)
    for ep in range(50):
        pm2.train()
        p = torch.randperm(n, device=device)
        for i in range(0, n, 4096):
            ix2 = p[i:i + 4096]
            loss = criterion(pm2(Xtr[ix2], Str[ix2]), Ytr[ix2])
            op.zero_grad(); loss.backward(); op.step()
        sc.step()
        if (ep + 1) % 10 == 0:
            pm2.eval()
            with torch.no_grad():
                tp = pm2(Xte, Ste)
                ta = ((tp > 0.5).float() == Yte).float().mean().item() * 100
            if ta > ba_p:
                ba_p = ta
                bs_p = {k: v.cpu().clone() for k, v in pm2.state_dict().items()}
            print(f'  Partial-512 ep{ep+1}: acc={ta:.2f}% best={ba_p:.2f}%')
    pm2.load_state_dict(bs_p)
    torch.save({'model_state_dict': pm2.cpu().state_dict(), 'input_dim': WP_INPUT_DIM,
                'step_embed_dim': 8, 'hidden': [512, 256, 128], 'best_test_acc': ba_p,
                'wp_groups': ENRICHED_GROUPS}, 'training/partial_wp_512.pt')
    print(f'Partial-512: {ba_p:.2f}% ({time.time()-t0:.0f}s)')

    # 4. Base-512
    print('\nTraining Base-512...')
    ntb = int(len(F_b) * 0.15); rngb = np.random.RandomState(42); ixb = rngb.permutation(len(F_b))
    XteB = torch.tensor(F_b[ixb[:ntb]]).to(device); SteB = torch.tensor(S_b[ixb[:ntb]]).to(device)
    YteB = torch.tensor(L_b[ixb[:ntb]]).to(device)
    XtrB = torch.tensor(F_b[ixb[ntb:]]).to(device); StrB = torch.tensor(S_b[ixb[ntb:]]).to(device)
    YtrB = torch.tensor(L_b[ixb[ntb:]]).to(device)

    t0 = time.time()
    bm = PartialStateWP(input_dim=197, step_embed_dim=8, hidden=(512, 256, 128)).to(device)
    opb = torch.optim.AdamW(bm.parameters(), lr=1e-3, weight_decay=1e-3)
    scb = torch.optim.lr_scheduler.CosineAnnealingLR(opb, T_max=50)
    ba_b, bs_b = 0, None; n = len(XtrB)
    for ep in range(50):
        bm.train()
        p = torch.randperm(n, device=device)
        for i in range(0, n, 4096):
            ix3 = p[i:i + 4096]
            loss = criterion(bm(XtrB[ix3], StrB[ix3]), YtrB[ix3])
            opb.zero_grad(); loss.backward(); opb.step()
        scb.step()
        if (ep + 1) % 10 == 0:
            bm.eval()
            with torch.no_grad():
                tp = bm(XteB, SteB)
                ta = ((tp > 0.5).float() == YteB).float().mean().item() * 100
            if ta > ba_b:
                ba_b = ta
                bs_b = {k: v.cpu().clone() for k, v in bm.state_dict().items()}
            print(f'  Base-512 ep{ep+1}: acc={ta:.2f}% best={ba_b:.2f}%')
    bm.load_state_dict(bs_b)
    torch.save({'model_state_dict': bm.cpu().state_dict(), 'input_dim': 197,
                'step_embed_dim': 8, 'hidden': [512, 256, 128], 'best_test_acc': ba_b,
                'wp_groups': []}, 'training/base_partial_wp_512.pt')
    print(f'Base-512: {ba_b:.2f}% ({time.time()-t0:.0f}s)')

    print(f'\n{"="*70}')
    print(f'FULL SUMMARY — 256->128 vs 512->256->128')
    print(f'{"="*70}')
    print(f'{"Model":<25} {"256->128":>10} {"512->256->128":>14}')
    print(f'{"-"*50}')
    print(f'{"Base (197d)":<25} {"62.69%":>10} {ba_b:>13.2f}%')
    print(f'{"Enriched (283d)":<25} {"57.59%":>10} {acc_e:>13.2f}%')
    print(f'{"Partial (283+8d)":<25} {"62.47%":>10} {ba_p:>13.2f}%')
    print(f'{"Augmented (283d)":<25} {"57.44%":>10} {acc_a:>13.2f}%')


if __name__ == '__main__':
    main()
