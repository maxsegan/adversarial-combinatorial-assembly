# Preregistered Analysis Plan: Expert Rating Study of Machine and Human Drafts

**This document is the registered analysis plan.** The OSF registration
(https://osf.io/uk492/) is the binding timestamp; the copy in the project
repository is secondary.
At registration, no data has been collected (`draft_ratings` is empty) and
no expert invites have been sent. Data collection begins only after (1)
Columbia University's IRB exempt determination for this study (Category 2,
45 CFR 46.104(d)(2)) is in hand, (2) rater-slot background designations
are recorded in writing (§6 S3) — made after applications are received and
before any invite link is sent — and (3) this registration is complete.

**Paper status:** the manuscript this study validates was submitted to
IEEE Transactions on Games on 2026-07-28 without these results; its
Limitations describe this study as an in-progress validation tier. Study
results enter at revision (or as follow-up work if no revision is
invited), with the pre-committed interpretation map of Section 11
applying unchanged.

**Frozen-pool integrity:** `data/rating-items.json` (RNG seed 20260712)
has SHA-256
`8a6ba94619d589688fac50af6e97fba0018b1cdc6bc5617b85c4ed5e9bb4e902`;
the seeded `rating_items` table holds 901 rows (verified 2026-08-09).

This is the first and only registration of this study; no earlier design
draft was registered anywhere or collected any data. The design was
revised under external protocol review before registration; the final
design has **compensated raters**, **14 rater slots**, and a **fixed
240-item set per rater**, with every analysis running on fixed
assignments. The instrument is built to this design (pool seed 20260712;
the full puppeteer end-to-end suite passes, including the 14-slot
coverage invariants), and a consent-and-data-handling notice is shown on
the study page before the first item.

Study instrument: the `/rate` page of hotsfever.com (unlisted, invite links
only). Item pool frozen in `data/rating-items.json` (**RNG seed 20260712,
generated 2026-07-10 UTC**, seeded to the `rating_items` table; supersedes
four earlier pilot pools, none of which was ever rated by a non-test
rater). Item ids are a **global shuffle of all 901 items**, so
neither an item's id nor its serving position reveals its block (required
because the screener is interleaved with the calibration block).

## 1. Items

**901 items**, each a blinded pair of five-hero drafts with map and skill
tier. Blocks (block labels are stored on every rating row):

- **Screener block** (8 items, `block='screener'`): each pairs a **real
  recent ladder draft** (the winning team of a real ranked game) against a
  **constructed role-degenerate team** (5 tanks, 5 healers, 5 melee
  assassins, 5 ranged mages, all-specialist, support/pusher stacks,
  no-healer + no-frontline, 3-tank-2-healer-no-damage) built from the
  fine-grained role table (`HERO_ROLE_FINE`) exactly like the
  synthetic-augmentation generator. Same map/tier framing as the real draft;
  the real side's canonical position is randomized per item and display
  sides are additionally blinded per rater like every other block. A
  competent, attentive rater's expected accuracy is near 100%. These items
  feed the inclusion gate (§3) and are **not** used in any endpoint.
  **Serving order:** the 8 screener items are **randomly
  interleaved among the 40 calibration items** within each rater's first 48
  positions (deterministic per-rater order), rather than served as an
  8-item opening run. Rationale: a consecutive "spot the degenerate comp"
  opener teaches raters that unusual = fake immediately before they judge
  machine pairs whose drafts are unusual-but-valid; interleaving dilutes
  that priming. Any residual priming still runs **against** H1 (it biases
  raters toward rejecting unusual machine drafts), so it is conservative
  for the primary endpoint; we acknowledge this direction explicitly.
- **Calibration block** (40 items, `block='calibration'`): **40
  known-outcome ladder anchors**, tier-stratified 14 low / 13 mid / 13
  high, distinct from every other item in the study. Every rater rates all
  40, interleaved with the screener in positions 1–48. Purpose:
  **cross-rater comparability and per-rater calibration estimates only** —
  the calibration block is **not a gate** and (to avoid double-dipping) is
  **excluded from S1/S3 estimation** (§6).
- **Machine-pair block** (280 items, `block='pairs'`): all 280
  machine-vs-machine pairs from the round-robin tournament records (11
  strategies), by stratum: `constrained_mcts` vs `mcts` (42), `mcts` vs
  `enriched` (42), behavior-anchored vs non-anchored (118; anchored =
  {gd, cql_naive_a1.0, cql_enr_a2.0, gourdeau_disc}), all other pairs (78).
  (All 280 are confirmatory-eligible under fixed assignment; there is no
  core/extended split.)
- **Anchor block** (570 items, `block='anchors'`): known-outcome ladder
  anchors, 190 per tier, real ranked games from `replay_draft_data`,
  map-spread, ground truth = recorded winner. All 570 are assigned under
  the cyclic deal in §2 (each rated by 3 raters, with 32 per tier rated by
  a 4th).
- **Catch block** (3 items, `block='catch'`): 3 additional
  screener-grade real-vs-role-degenerate items, identical for all raters,
  served at fixed positions **121, 181, 231** of the 240-item sequence.
  Purpose: late-session attention checks where paid-rater fatigue lives.
  They feed the inclusion gate (§3) and no endpoint.
- **Post-snapshot anchors:** every real ladder draft in the study (screener
  reals, calibration, anchors, catch reals) has `replay_id > 63653039`,
  i.e. strictly postdates the 2026-05-22 training snapshot, so **no anchor
  can appear in any model's training data**. (At the pool freeze the DB
  held 20,385 / 69,408 / 37,101 valid post-snapshot low/mid/high drafts
  vs ~207/tier needed; minimum pool replay id 64,059,860.)
- **All-unique usage:** the generation script verifies (and aborts
  otherwise) that all real replays and all 280 tournament records in the
  pool are distinct — no replay or tournament record appears in two items.
- Validity filter (both sources): exactly 5 heroes per team, all 10
  distinct, all heroes role-mapped; drafts violating the Cho'Gall pairing
  constraint are excluded.
- Provenance (source, strategies, winner, model WPs, OOD covariates) is
  stored server-side only and never sent to the client; team sides are
  shown deterministically swapped per (rater, item), reconstructible at
  scoring time.
- **Consensus-WP freeze:** the model win probabilities used anywhere in
  this plan are the ones frozen into item provenance at item-generation
  time (`provenance.wpTeam0Sym`: the four evaluators naive, herostrength,
  enriched, augmented, symmetrized). Later model retrains or
  re-evaluations do not alter any endpoint.
- **OOD covariate freeze (two covariates, both frozen at generation):**
  1. **Reference-probe variance** (primary): for
     every machine-pair item, each team is paired against a fixed reference
     composition (STANDARD, with same-fine-role substitutes on hero
     collision) on the item's map/tier, and the covariate is the ensemble
     variance of the symmetrized WP across the 20-member ensemble (the
     `ensemble_uncertainty` roster: varied seed, architecture, feature
     subset, data half): `ood_var_team0`, `ood_var_team1`, aggregates
     `ood_var_max` (primary) and `ood_var_mean`. Frozen distribution over
     the 280 pairs: mean 0.00113, median 0.00089, p90 0.00204, p95
     0.00271, max 0.00600. This construction gives per-team attribution
     (which side of the pair the model is unsure about).
  2. **Matchup variance** (sensitivity covariate): the ensemble
     variance of the symmetrized WP of the **actual matchup** (team0 vs
     team1) across the same 20 members — a single side-invariant number
     per item (`ood_var_matchup`), the most direct measure of "the model
     is uncertain about this item." Frozen distribution over the 280
     pairs: mean 0.00134, median 0.00093, p90 0.00254, p95 0.00364, max
     0.00853; Spearman correlation with `ood_var_max` = 0.51 (moderate —
     the two covariates are genuinely distinct lenses, which is why both
     are pre-specified).
  A generic-draft (GD) pick-likelihood covariate was considered and
  **skipped**: the round-robin records store final picks/bans but not the
  interleaved pick sequence, so per-pick log-probs cannot be reconstructed
  without re-simulating draft order (risk of silent misalignment).

## 2. Raters, assignment, compensation

- **N = 14 core rater slots.** Every rater completes the same-sized fixed
  set of **240 items**:
  - positions 1–48: the 8 screener + 40 calibration items (shared by all
    raters), interleaved in a deterministic per-rater order;
  - positions 49–240: their assigned **60 machine pairs + 129 anchors** in
    a deterministic per-rater shuffled order, with the 3 shared **catch
    items at fixed positions 121, 181, 231**.
- **Machine-pair assignment (Latin square):** the 280 pairs (sorted by id)
  are split into 14 blocks of 20; slot *s* rates blocks {s, s+1, s+2} mod
  14 → 60 pairs per rater, **each pair rated by exactly 3 raters**.
  280 × 3 = 840 pair judgments. (Verified on the frozen pool by the e2e
  suite: coverage is exactly 3 for all 280.)
- **Anchor assignment (cyclic deal):** per tier, the 190 anchors are placed
  in a global seeded order and dealt cyclically — slot *s* takes positions
  [43s, 43s+43) of the sequence index i mod 190 — so each rater gets 43
  anchors per tier (129 total), **each anchor is rated by exactly 3
  raters** except the first 32 per tier in the dealt order, which get a
  4th (14 × 43 = 602 = 3 × 190 + 32). A slot's window can never contain
  the same anchor twice. 1,806 anchor judgments (602 per tier). (Verified
  on the frozen pool by the e2e suite.)
- Slots are filled via explicit `?slot=` invite links; a slot's assignment
  does not depend on who fills it. **Slot refill (pre-specified):** if a
  rater fails an inclusion gate (§3) or abandons (< 240 ratings at study
  close minus 1 week), the slot may be re-issued once to a new rater with
  the identical assignment; the original rater's ratings are retained
  descriptively and only gate-passing raters enter confirmatory analyses.
  Refill is triggered by gate status and completion only — never by the
  content of anyone's ratings.
- **Compensation:** each rater is paid a **flat US$100 (via Venmo) on
  completion of their 240-item set**, independent of performance,
  agreement with any model, and gate outcomes (**gate-failing raters are
  paid in full**; raters are not told that gates exist). Payment is
  completion-contingent only: an incomplete set is not paid (no pro-rata),
  and this is stated to raters upfront in the consent notice.
  Compensation will be disclosed in the paper. A consent-and-data-handling
  notice is shown before the first item.
- **Rater burden:** a timed 7-item pilot by an expert author
  (`is_test` rows, excluded from all analyses per §3) gave median 15.8 s /
  mean 25.4 s per item (screeners ~10 s, known-outcome anchors ~35 s,
  machine pairs 15–53 s), projecting **~1–1.7 hours** for 240 items;
  allowing for fatigue and less UI familiarity the working estimate is
  **≈ 1.5–2.5 hours** (quoted to recruits as such), completable across
  multiple sittings (progress resumes exactly — anywhere in the sequence —
  on any device). The speeding gate (§3) does not depend on this
  estimate.
- **Rater comparability:** all raters rate the identical 8 screener, 40
  calibration, and 3 catch items, so per-rater accuracy and calibration
  metrics are directly comparable across raters on those blocks, free of
  item-assignment confounding.
- **Rater instructions (verbatim, frozen; shown on the consent screen
  before the first item):**
  > **How to rate.** Each item shows two five-hero drafts (Team A and
  > Team B) for a stated map and skill tier (Low = Bronze–Silver,
  > Mid = Gold–Platinum, High = Diamond–Master). Judge the whole picture:
  > the composition, the specific map, and what actually works at that
  > skill level. Treat every draft as a serious attempt to win: assume
  > both teams picked deliberately and will play their composition
  > earnestly. Some compositions are unusual — judge them on their merits
  > at the stated tier, not on whether they look like standard meta
  > picks. (1) **Win probability** — drag the slider to the chance
  > each team wins the game, judging only from the drafts, map, and tier
  > (assume otherwise equal players). The slider must be touched to count
  > as an answer: for an exact 50/50, tap it in place or nudge it away and
  > back. (2) **Better draft** — pick the team you think drafted better,
  > even when it's close. This will usually match your slider, but answer
  > it in its own right; the slider can sit at exactly 50/50, the pick
  > cannot. (3) **Confidence** — how sure you are (1 = guess, 5 =
  > certain). The page advances automatically when your last answer is one
  > of the buttons; if the slider is your last input, press Next (or
  > Enter) to confirm it. There is no time limit — most pairs take 15–60
  > seconds, and some are genuinely hard; use your judgment and don't
  > overthink.

  The instructions deliberately do **not** disclose that any drafts are
  machine-generated or deliberately degenerate, do not prescribe a target
  pace (a stated per-item time would anchor paid raters toward
  satisficing), and do not instruct that the forced choice must agree with
  the slider (slider-vs-choice direction consistency is retained as an
  exploratory data-quality signal, §12). The "serious attempt to win"
  framing pins the estimand — P(win | compositions, map, tier, earnest
  play) — and prevents reflexive dismissal of unusual-but-valid
  compositions as trolling, which would bias exactly the machine-pair
  items whose drafts sit off the human meta. It does not compromise the
  screener/catch gates: a role-degenerate team evaluated seriously on its
  merits still loses to a real draft, which is the gate's expected answer. Both responses are collected
  because they are analytically distinct: the forced choice is the outcome
  variable of H1/S4/S5 and all anchor-accuracy definitions (binary,
  comparable across raters, defined even at slider 50/50), while the
  slider feeds only the S2 calibration analysis.
- Per item, each rater records: slider **P(Team A wins)** (integer 0–100),
  **forced choice** "which team drafted better" (A/B), **confidence**
  (1–5), and response time (ms). One rating per (rater, item), enforced by
  upsert; **the final stored response per (rater, item) is the one
  analyzed**.
- **Definition of anchor "correct":** on every known-outcome item
  (screener, calibration, anchors, catch), a rating is *correct* iff the
  **forced-choice** side matches the recorded winner (for screener/catch
  items, the real draft's side). The slider is used **only** for
  calibration metrics, never for accuracy.
- Rater background (e.g., low-rank ladder experience) is not collected
  in-app; it is designated in writing at invite time, before any of that
  rater's responses are unblinded (see §6, S3).

## 3. Inclusion / exclusion rules

1. Exclude all rows with `is_test = true`.
2. Exclude any rating submitted before the plan's OSF registration.
3. **Screener gate:** a rater is excluded from all confirmatory analyses
   unless they score **≥ 7/8 correct** on the screener items. Operating
   characteristics (exact binomial, n = 8): a coin-flipping rater passes
   with probability 0.035; an honest rater with true 95% accuracy passes
   with probability 0.943; at true 90%, 0.813. Excluded raters are
   reported descriptively (and paid, §2).
4. **Catch gate:** a rater is excluded from confirmatory
   analyses unless they score **≥ 2/3 correct** on the catch items
   (P[pass | coin-flip] = 0.5³ + 3·0.5³ = 0.50; P[pass | 95%] = 0.993 —
   the catch gate is an attention tripwire for the late session, not a
   competence test; the screener carries the competence screen).
5. **Anchor accuracy is a descriptive flag only (not a gate):** we report
   any rater whose accuracy on the 40-item calibration block is ≤ 50%, but
   no rater is excluded by calibration accuracy. Chance-level performance
   on hard real-game anchors is compatible with genuine expertise (game
   outcomes are noisy); competence/attention is what the screener and
   catch gates test.
6. **Speeding gate:** a rater whose **median response time over all 240
   items** is < 10,000 ms is excluded from confirmatory analyses.
7. All gates affect **analysis inclusion only** — never payment, and they
   are invisible to raters (§2).
8. If a slot ends incomplete (< 240 ratings after any refill), its
   completed ratings are retained; affected items simply have fewer
   ratings.

## 4. Primary endpoint (confirmatory)

**H1: expert forced-choice preference agrees with the consensus-WP-preferred
side on machine-vs-machine pairs above chance.**

- Population: all machine-pair ratings by included raters (280 items × 3
  ratings = 840 planned judgments before near-tie exclusion).
- Consensus-WP side of an item = the team whose mean symmetrized model win
  probability (mean of the four frozen evaluators, §1) exceeds 0.5. The
  **25 pairs** (of 280) with |consensus − 0.5| ≤ 0.02 are near-ties and are
  excluded from this endpoint, leaving **255 items / 765 planned
  judgments**.
- Outcome per judgment: agree = 1 if the rater's better-draft choice is
  the consensus-WP-preferred team.
- Test: mixed-effects logistic regression `agree ~ 1 + (1 | rater) +
  (1 | item)` (crossed random effects). **Success = the two-sided 95% Wald
  CI of the fixed intercept excludes 0 AND the intercept estimate is
  positive** (i.e., experts agree with the models above chance — a
  significant intercept in the disagreement direction is a failure of H1,
  not a success — the criterion is direction-aware). The
  intercept estimate and CI are reported on the log-odds and probability
  scales regardless of outcome. There is no point-estimate criterion; the
  observed pooled rate is reported descriptively with a 95% CI.
- Convergence fallback (in order): (i) drop the rater random effect; (ii)
  exact binomial test on per-item majority votes (n = 255 items, H0
  p = 0.5, success = two-sided p < .05 with observed proportion > 0.5).
- **Sensitivity — near-tie threshold (pre-specified):** recomputed at
  thresholds **{0.01, 0.02, 0.05}** (0.02 primary). Under the frozen pool
  these retain **265 / 255 / 228 items (795 / 765 / 684 planned
  judgments)**. Concordant results are reported as robustness; only the
  0.02 analysis is confirmatory.
- **Sensitivity — per-evaluator (pre-specified):** recomputed four times
  with the consensus replaced by each single frozen evaluator (0.02
  threshold retains **258 / 255 / 253 / 262** items for naive /
  herostrength / enriched / augmented under the frozen pool). The
  **naive-only** variant is the **least-circular headline sensitivity**:
  the naive evaluator shares no enriched-feature machinery with the
  strategies being adjudicated. All five results are reported together.

## 5. Confirmatory moderation test (OOD robustness of expert–model agreement)

**H2 (moderation): expert–model agreement does not degrade materially as
items move out-of-distribution for the WP model.**

- Population: identical to the primary endpoint (255 items / 765
  judgments).
- Model: `agree ~ ood + (1 | rater) + (1 | item)`, mixed-effects logistic
  with crossed random effects, where `ood` is the item-level frozen
  covariate **`ood_var_max` (§1), standardized (z-scored) across the
  analysis items**.
- **Decision rule (a null is not "healthy"):** let
  [L, U] be the two-sided 95% Wald CI of the `ood` slope (log-odds per SD
  of the covariate). Pre-specified **non-inferiority margin
  δ = −0.25 log-odds per SD** (≈ 6 pp agreement per SD at agreement 0.6).
  - **OOD-degradation** if **U < 0** (slope significantly negative);
    additionally labeled *bounded* if L ≥ δ. This outcome **confirms** the
    paper's OOD-caution thesis via expert judgment (§11) — a diagnostic
    finding, not a failed study.
  - **Robust (non-inferiority met)** if **L ≥ δ** and not OOD-degradation:
    the data rule out agreement loss worse than ~6 pp per SD.
  - **Inconclusive** if L < δ and U ≥ 0: pre-labeled as such; no "agreement
    holds up" claim may be made from this outcome.
  The margin rationale: at the item-level worst case (n = 255) the slope
  SE is ≈ 0.128, so a true-zero slope yields an expected lower bound of
  ≈ −0.25 — δ = −0.25 is the strictest margin at which a genuinely healthy
  instrument can be *expected* to demonstrate non-inferiority even under
  maximal within-item clustering; at realistic clustering the CI is
  tighter. **Margin sensitivity (pre-specified):** the classification is
  restated at δ = −0.20; reported alongside, 0.25 confirmatory.
- **Covariate sensitivities (pre-specified):** recomputed with (i)
  `ood_var_mean` and (ii) the matchup-level `ood_var_matchup` (§1) in
  place of `ood_var_max`. Same decision rule; sensitivity only.
- Convergence fallback: (i) drop the rater random effect; (ii) Spearman
  rank correlation between item-level mean agreement and `ood`, two-sided
  permutation p (degradation if significantly negative; robustness is not
  claimable from the fallback — non-inferiority requires the model CI).

## 6. Secondary endpoints (confirmatory; multiplicity per §7)

- **S1 — Per-tier anchor accuracy vs chance.** Pooled accuracy of included
  raters on **anchor-block items only** (570 anchors, 190/tier, 3–4
  ratings each = 602 judgments/tier; calibration excluded — it produces
  the per-rater comparability metrics, and using it here would
  double-dip), separately for low/mid/high tier. Mixed logistic `correct ~ 1 +
  (1|rater) + (1|item)` per tier; above chance if intercept > 0 at
  Holm-corrected two-sided p < .05 (family of 3). Wilson 95% CIs reported
  per rater and per tier (descriptive). (There is no self-selection
  sensitivity: there is no volunteer arm to self-select into.)
- **S2 — Slider calibration vs model WP.** On all rated machine pairs,
  mixed linear regression of the rater's slider (as P(team0)/100,
  side-corrected) on consensus model WP, random intercept and slope per
  rater. Report the fixed slope with 95% CI; positive calibration if
  slope > 0 at p < .05. **Convergence fallback (in order):**
  (i) drop the random slope (random intercept only); (ii) rater fixed
  effects with cluster-robust (rater) SEs. A random slope over ~10 raters
  is exactly where lmer convergence commonly fails; the fallback chain is
  pre-specified to avoid a data-dependent choice.
- **S3 — Pre-specified low-rank-experience contrast (conditional
  status).** On low-tier anchor-block items only (calibration excluded, as
  in S1): mixed-effects logistic `correct ~ group + (1 | rater) +
  (1 | item)`, group ∈ {A, B}; Group A = raters designated **in writing at
  invite time, before any of that rater's responses are unblinded**, as
  having low-rank ladder experience; Group B = all other included raters.
  One-sided test of the group fixed effect (A > B), α = .05.
  **Conditional confirmatory status: S3 is confirmatory ONLY if at least 3
  Group-A raters complete the 240-item set; otherwise it is pre-labeled a
  descriptive case study.** Convergence fallback: (i) drop the rater
  random effect; (ii) two-proportion z-test on pooled accuracy, one-sided
  (A > B) — reported as a deviation if used.
- **S4 — Strategy preference ranking vs tournament ordering.** From all
  machine-pair forced choices (840 judgments), fit Bradley–Terry strengths
  over the 11 strategies (a rating credits the strategy that drafted the
  chosen team); compare with the round-robin tournament win-rate ordering.
  Spearman ρ, one-sided (ρ > 0) exact permutation p < .05. **Connectivity
  check (frozen pool): all 55 of 55 possible strategy pairings appear
  among the 280 pairs — Bradley–Terry strengths are identified in a single
  connected component.**
- **S5 — Anchored-vs-non-anchored stratum agreement (named secondary).**
  The primary-endpoint model (consensus WP, 0.02 near-tie exclusion,
  direction-aware success criterion as in §4) fit on the
  **behavior-anchored vs non-anchored stratum only**: 118 items, **110
  after near-tie exclusion → 330 planned judgments**. Success = intercept
  CI excludes 0 AND intercept positive. This is the stratum that carries
  the paper's head-to-head-vs-anchored claims (§11).

## 7. Multiplicity (Holm families, enumerated)

- **Family 1 = S1's three tiers** (low/mid/high): Holm-corrected within
  the family of 3.
- **Each of the following stands alone at α = .05 (no cross-endpoint
  correction, disclosed as such): the primary endpoint (§4), the
  moderation test (§5), S2, S3, S4, and S5.** Every result is reported
  with its exact p-value and CI; claims in the paper will name the
  endpoint they rest on.

## 8. Stopping rule

Fixed target: data collection closes when **all 14 slots are complete
(3,360 ratings)** or **6 weeks after the first non-test invite is sent**
(date recorded in the study log at send time), whichever comes first. Slot
refills (§2) may occur only inside this window. No interim analyses; no
data-dependent extensions. (There is no targeted-extension arm.)

## 9. Software and estimation

Confirmatory mixed-effects models (primary; moderation; S1–S3; S5) are fit
in **R with lme4** (`glmer` for logistic models with crossed random
effects, Laplace approximation; `lmer` with Satterthwaite df via lmerTest
for S2). Exact binomial, Wilson CI, Bradley–Terry, and permutation analyses
may be computed in Python (scipy/statsmodels); the mixed models are
pre-committed to lme4 because statsmodels does not support crossed random
effects in generalized models. Convergence fallback chains are
pre-specified per endpoint (§§4–6); any fallback use is disclosed.

## 10. Power appendix (for the 240-item design)

- **Primary endpoint.** 765 planned judgments over 255 effective items
  (3 ratings/item). Judgment-level upper bound: at true agreement 0.60 a
  binomial test has z ≈ 5.5 (power > .99); **item-level worst case**
  (treating each item's 3 ratings as one observation, the conservative
  extreme the mixed model interpolates toward): n = 255 → **z ≈ 3.19 at
  true 0.60 (power ≈ .89 at two-sided α = .05)**; at the 0.01 / 0.05
  thresholds, n = 265 / 228 → z ≈ 3.26 / 3.02. Precision: a binomial 95%
  CI at 0.60 has half-width ±3.5 pp at n = 765 and ±6.0 pp at n = 255.
  (An earlier 125-item draft design had worst-case power ≈ .61; the fixed
  240-item design nearly doubles the effective item count.)
- **Moderation test (H2).** Item-level worst-case slope SE ≈ 0.128
  log-odds per SD (n = 255, p ≈ 0.6); judgment-level lower bound ≈ 0.074.
  A degradation of 0.5 log-odds/SD (≈ −11 pp/SD) is detectable with power
  ≈ .97 even at the item-level worst case. For non-inferiority at
  δ = −0.25: a truly-zero slope demonstrates robustness when the CI
  half-width is ≤ 0.25, i.e., marginally at the item-level worst case and
  comfortably at realistic clustering — hence δ = −0.25 rather than −0.20
  as the confirmatory margin (§5).
- **S5 stratum.** 330 planned judgments over 110 items: judgment-level
  z ≈ 3.6 at true 0.60 (power ≈ .95); item-level worst case z ≈ 2.10
  (power ≈ .56). S5 is adequately powered only under realistic (partial)
  clustering; this is disclosed, and S5's CI is reported regardless.
- **S1 volume.** 602 judgments per tier over 190 items (1,806 anchor
  judgments total).
- **Per-rater anchor accuracy, 95% CI half-width at p = 0.5 (worst
  case):** each rater has 129 assigned anchors → **±8.6 pp** (per tier,
  n = 43 → ±14.9 pp); adding the 40 calibration items descriptively,
  n = 169 → ±7.5 pp.
- **S3 contrast.** With 3 Group-A raters (the confirmatory minimum), Group
  A pools 129 low-tier judgments (3 × 43) vs Group B's 473 (11 × 43); a
  two-proportion approximation gives SE ≈ 5.0 pp → **MDE ≈ 12.4 pp at 80%
  power, one-sided α = .05** (hypothesized effect: 15–20 pp). With 5
  Group-A raters the MDE improves to ≈ 10.6 pp.
- **Anchor supply.** The pool holds 613 known-outcome real drafts (40
  calibration + 570 anchor-block + 3 catch reals); all 570 anchor-block
  items are assigned (each ×3–4).

## 11. Interpretation map (pre-committed: outcome → consequence)

| Outcome | Pre-committed consequence for the paper |
| --- | --- |
| **H1 pass AND S5 pass** | The tournament adjudication is corroborated by expert judgment; head-to-head claims (including vs behavior-anchored baselines) stand as written. |
| **H1 pass, S5 fail** | Only the head-to-head-vs-anchored claims are softened; the tournament ordering is reframed as "model-consistent, expert-corroborated overall but not specifically on anchored contrasts". |
| **H2 = OOD-degradation** (slope CI entirely below 0) | The paper's OOD-caution thesis is **confirmed by experts**: model adjudication is least trustworthy exactly where the ensemble is uncertain. Reported as a diagnostic finding; the evaluation supplement is reframed around it. |
| **H2 = Robust** (CI lower bound ≥ −0.25) | Expert–model agreement is claimed stable across the sampled OOD range, with the margin stated. |
| **H2 = Inconclusive** | No claim in either direction; reported as inconclusive with the CI. The paper may not cite H2 as evidence that agreement "holds up". |
| **H1 fail** (CI excludes 0 with negative intercept, or CI includes 0) | The paper's evaluation claims rest on ground-truth statistical validation (anchor-based WP accuracy) only; expert judgment is reported as diverging from (or uninformative about) model adjudication, with the tier-limitation caveat measured via the calibration block. |

These consequences are binding regardless of which outcome obtains; any
additional interpretation will be labeled post hoc.

## 12. Everything else is exploratory

Any analysis not specified above — including confidence-weighted variants,
response-time analyses, per-map or per-stratum breakdowns beyond S5,
screener/catch item-level error analyses, and analyses of near-tie pairs —
is exploratory and will be labeled as
such wherever reported. Deviations from this plan will be disclosed with
reasons.

## 13. Timing pilot (recorded for transparency)

The burden estimate in §2 comes from a 7-item timed pilot by an expert
author on 2026-07-10 under the rater name `test-max` (median 15.8 s / mean
25.4 s per item; screeners ~10–13 s at confidence 5, calibration anchors
~35 s, machine pairs 15–53 s). Those rows were `is_test = true` and were
wiped, with all other pilot rows, at the seed-20260712 reseed; no pilot
data enters any analysis.
