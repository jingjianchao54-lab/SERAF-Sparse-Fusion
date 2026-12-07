# SERAF – Post-hoc robustness check: global time split (Run Specification v1.1)

**Status.** Written 6 December 2026, after the locked Study 1 and Study 2 test results were known. This is a post-hoc robustness check, not a confirmatory study. Locked Studies 1–2, their files and their reported numbers are not changed. Lock this file (SHA-256 + OSF timestamp) before any step in §3 runs.

**Question.** Without cross-user temporal leakage, does (a) Popularity still outrank the fused models at 10% and 30% retention, and (b) SERAF v2 keep a non-negative margin over Density-Static?

## 1. Fixed scope
- **Categories:** `appliances`, `musical_instruments`. **Universe:** all interactions of the locked Study 2 cohort users (Lock A builder output, K = 6500 / 6000), after the locked cleaning, rating ≥ 4, ≥ 5-word and 3/2/3-core rules. No re-sampling of users.
- **Methods (5):** `pop`, `text` (MiniLM tower), `lightgcn`, `density_static`, `seraf2_u`. Equations, calibration rule (σ₀ = median validation-user SD), floors (τ_T rule, τ_C = 0.5), x_g = log d̄_ρ and grids exactly as locked, including the one-time boundary extension.
- **Retention:** ρ ∈ {10, 30, 50}%, locked `global_sparse` nested masks applied to the pre-cutoff training log; seeds 2026–2030; mask varies with seed.

## 2. Split, windows and eligibility
1. **Ordering.** Sort the universe by (timestamp, SHA-256(category|user|item)). "Before T" means timestamp < T.
2. **Cutoffs (counts only).** T_test = the q_test quantile of universe timestamps (lower interpolation); T_val = the (q_test − 0.10) quantile. Start at q_test = 0.90 and step down by 0.025 (floor 0.80) until a category has ≥ 1000 eligible test users and ≥ 300 eligible validation users. Log every q tried.
3. **Stages.** *Fit stage:* towers trained on L_V = interactions before T_val; validation targets lie in [T_val, T_test). *Test stage:* every tower is retrained on L_T = interactions before T_test with the hyperparameters selected in the fit stage. Corpus statistics (Ī, c₀, κ₀, τ_T, σ₀, d̄_ρ) are recomputed per (category, ρ, seed, stage) by the locked rules, from that stage's data only. The gate scalars (β₀, β_g, γ) are fitted once, in the fit stage.
4. **Strict pre-cutoff construction.** Item pool = items with ≥ 1 interaction in the stage log (ρ = 100%). Review text for item and user profiles, the LightGCN graph and popularity counts use retained interactions of the stage log only.
5. **Target.** For each user, the earliest interaction in the stage's target window whose item is in the pool and not in the user's pre-cutoff history.
6. **Eligibility (fixed before scoring).** Must have a target, ≥ 2 interactions in the stage log, and a non-empty retained history at every (ρ, seed). Users eligible for both windows go to test; validation and test users are disjoint. Report the exclusion counts at each rule.

## 3. Execution order and locks
0. **Pipeline check (no test access).** Both locks record `git_commit = nogit`, so code identity is checked through outputs of the archived v1.0.0 code:
   a. **Byte-exact (backend-independent):** `cohort_construction_log.csv` and `dataset_stats.csv` match the SHA-256 values in `LOCK_B.json`, and the validation caches of `pop` and `itemcf` (CPU-built in the locked run) match their SHA-256 values in `run_manifest.csv`.
   b. **Text tower, within 1e-5 absolute:** `c0`, `kappa0` and `tau_T` in `floors.csv` and the `text` σ₀ rows in `calibration_scales.csv` match the locked values; all count columns match exactly.
   c. **Fitted selections:** every discrete selection in `resolved_hyperparams_v2.json` (backbone hyperparameters; β₀, β_g, γ of `density_static` and `seraf2_u`) is identical. If a selection differs, proceed only if the locked choice scores within 0.5% relative validation NDCG@10 of the new choice in the rebuilt run (a near-tie), and log it; otherwise stop. The `lightgcn` σ₀ rows are reported, not tested, because GPU-trained LightGCN is not bit-reproducible on another backend.
   d. A synthetic-data unit test of full-ranking NDCG@10 with pessimistic ties passes.
   Re-scoring the locked test pass is not allowed, because that would be a second test access. **On any failure not covered by (c), stop and report; do not run.** Record the device of every run; the whole check (both stages) uses one backend.
1. **G-Lock 0:** SHA-256 of this file and the code commit, posted to OSF, before step 2.
2. Choose cutoffs (§2.2). Build both stages and all caches. Fit every method on validation users only, pooled over ρ ∈ {10, 30, 50}. Compute the G2 minimum detectable effect from validation users (2.8 SE of the paired difference).
3. **G-Lock 1:** hashes of the resolved hyperparameters, cutoffs, eligibility counts, floors and σ₀ table.
4. Single test pass, no reruns. Any deviation goes into a dated deviation log.

## 4. Endpoint and statistics
- **Endpoint:** full-ranking NDCG@10 against the pool minus the user's retained pre-cutoff history; ties broken pessimistically. Per-user score = mean over seeds at each ρ, analysed per ρ (not ρ-averaged).
- **Inference:** Δ pooled = ½(Δ_appliances + Δ_musical_instruments). Paired cluster bootstrap over users, stratified within category; B = 10,000; bootstrap seed 20261206; percentile 95% CI; two-sided centred p-value as in the locked code.
- **Family G1 (Holm, 4 tests, FWER 0.05):** `pop` − `density_static` and `pop` − `seraf2_u`, at ρ = 10% and 30%, pooled.
  - Boundary **holds** at a ρ if both tests at that ρ have Δ > 0 with Holm p < 0.05.
  - **Reverses** if any test has Δ < 0 with Holm p < 0.05.
  - Otherwise **unresolved**.
- **Family G2 (directional, no significance claim):** `seraf2_u` − `density_static` at ρ = 10, 30, 50%, pooled. Report Δ, 95% CI, unadjusted p and the G2 MDE. Direction matches the locked studies if Δ > 0. A non-significant result is expected, because the locked pooled gain (0.000522) sits at the full design's detection limit and this check is smaller.
- **Descriptive:** per-category means for all five methods at each ρ, and the method with the highest mean at each ρ. These are unadjusted and carry no inferential claim.

## 5. Reporting rules (fixed now)
Report every result, whatever its direction, in a manuscript subsection titled "Post hoc robustness: global time split" plus one supplementary table, with these statements:
- the check was specified after the locked results were known;
- the user universe and 3/2/3-core membership come from the full timeline, a residual dependence this check does not remove;
- the global test windows overlap the locked test targets, so this is not untouched data.

Wording by outcome:
- **G1 holds at 10% and 30%:** "Under a global time split, popularity again outranked both fused models at 10% and 30% retention."
- **Unresolved:** "The popularity boundary was not resolved under a global time split."
- **Reverses:** report the reversal in the abstract and drop the popularity-led title.

Code, configs, both lock files and outputs go into the next Zenodo version; cite its DOI only once it resolves.

**Verification Scope Statement.**
- **This check can establish:** whether the locked boundary and the direction of the SERAF v2 margin survive the removal of cross-user temporal leakage in these two categories, under one pre-stated split rule.
- **It cannot establish:** generalisation to other categories, split rules or towers. It provides no new confirmatory evidence for the locked hypotheses.
