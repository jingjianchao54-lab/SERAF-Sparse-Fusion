# SERAF Protocol v2 amendment

As of 2026-11-27

## Decisions

**Route B, on four conditions.** Run SERAF v2 with blind confirmatory tests on `appliances` and `musical_instruments`, and publish v1 alongside it as Study 1, not instead of it. As a Route A paper, v1's headline would be a tie with a count-only gate and a failed coherence ablation, which reviewers will read as "no contribution beyond n_u". A registered two-study design (Study 1 diagnoses, Study 2 confirms on untouched data) is stronger than either study alone.

| Question | Decision |
| --- | --- |
| 1. Route A or B | **B**, with the conditions below. Route A is publishable only as a limited or negative result. |
| 2. The three fixes | Adopt all three, each in a different form: unit-matched pseudo-evidence floors instead of a shared τ₀; density as an additive log-odds term with a sign constraint, given to the baselines too; a median-anchored shrunk z-score applied to every fusion method. Pair-level SERAF-P stays secondary; do not chase the AttnGate gap on `all_beauty`. |
| 3. Coherence | Reframe the paper around **evidence reliability**. Keep coherence in π_T exactly as registered, but give it no confirmatory weight (H2a-v2 is secondary). Do not add a new single-review signal to v2. |
| 4. Spec | Sections below: locked equations, grids, cohort rules, a two-stage lock and a 5-test F1-v2 on the pooled untouched categories. |

**Conditions for Route B.**

1. **Confirmatory claims come only from the untouched categories.** `all_beauty` and `handmade` are now development data, because the fixes were designed after reading their test-set diagnostics. Their v2 results are reported, but labelled "development replication".
2. **The density term and the new calibration go to the baselines too.** Without that, a v2 win could come from extra information rather than reliability estimation. F1-v2 adds a density-only gate and a density-aware count gate.
3. **Two locks.** Lock A freezes code, equations, grids and cohort rules before any model sees the new categories. Lock B freezes validation-fitted values before their test pass.
4. **The claims map is fixed in advance.** Section 6 states which title and framing each pattern of F1-v2 outcomes permits, so the framing cannot be picked after the results are in.

**Most likely outcome, stated now.** v1 suggests that most of the fusion gain comes from adapting to global density, not from per-user reliability: `static_rho` (0.063771) sits within 0.0006 of `seraf_rho` (0.064390) on `handmade`. Plan for v2 to confirm the density-aware closed-form gate and its efficiency, while the per-user increment (H3 and H4 in F1-v2) may again be small. The claims map makes that outcome publishable.

## 1. What v1 actually shows

The diagnosis is mostly right, but two of its three bottlenecks are inferred from untested test-set differences of about 0.001 NDCG. The table separates what v1 establishes from what it only suggests.

| v1 finding | Reviewer reading | Use in the paper |
| --- | --- | --- |
| SERAF-U beats every single CF backbone by 25–62% (H4a, 8/8) | Mostly measures how strong the text tower is in this regime; almost any fusion beats CF alone here | Report as plug-in consistency, not as the contribution |
| α_u trend and calibration AUC beat Count-Gate (H3a–H3c, 6/6) | Solid: the per-user weight is better calibrated even where accuracy ties | Main mechanism evidence |
| 2 scalars, 40–72× faster fit, smaller optimism gap (H4d, H4e) | Solid and pre-registered | Efficiency claim |
| F1 passed 1 of 8; tie with Count-Gate | The core per-user claim was not supported | Report in full as Study 1 |
| H2a failed in both categories | Coherence adds nothing measurable at this sparsity | Title contingency stands; frame as evidence reliability |
| `seraf_rho` best overall | Untested test-set ranking; `static_rho` is within 0.0006 on `handmade`, so global density explains most of the gain | Motivates Fix 2 and a density-only baseline in F1-v2 |
| `seraf_C5` beats z-score on `all_beauty` (p_holm = 0.023) | Plausible mechanism, but "no calibration" works by accidental scale alignment between cosine and LightGCN dot products, and breaks P0 | Motivates Fix 3, not "no calibration" |
| +113.76% at ρ = 10%; sampled100 wins | Relative gain on a tiny base; sampled100 is the secondary protocol for a reason | Report absolute Δ only; keep sampled100 in the appendix |

**Bottleneck 1 (log cliff): agree, and it is the strongest diagnosis.** The selected γ = 0.25 on `handmade` sits on the grid floor. A boundary selection is the classic sign that the model form, not the data, is binding.

**Bottleneck 2 (density): right direction, overstated.** The honest reading is sobering: adapting to global density is worth more than per-user reliability in v1. Also, within one dataset d̄_ρ is a one-to-one recoding of ρ. "Deployable without knowing ρ" is true, but the paper may claim interpolation within the fitted density range only, not extrapolation.

**The hist = 1 loss has two competing explanations.** Yours: a fractured 2-hop graph makes one co-interaction look like evidence. Mine: the cliff sets α_u ≈ 1 when π_C = 0, which discards the popularity prior that LightGCN still carries for a user with no co-support. Both fixes act on it. v2 diagnostics split hist = 1 users by π_C = 0 vs π_C > 0 to tell the explanations apart.

**Seed claims are weaker than "5/5 seeds" suggests.** With `mask_varies_with_seed = false`, seeds vary only negatives and LightGCN initialisation; deterministic backbones see identical data. v2 varies the mask with the seed on the new categories.

## 2. Critique of the proposed fixes

All three fixes target real problems. Each proposed form has a flaw that the version below avoids, and none of the replacements adds a tuned constant beyond the one density scalar.

### Fix 1 — the log cliff: use unit-matched floors, not a shared τ₀

A shared τ₀ (or log(1 + π)) ignores that the two precisions are in different units. π_T is in κ units, so a typical value is a fraction of 1; π_C counts supported history items and ranges from 0 to n_u. With τ₀ = 1, log(1 + π_T) varies by only a few tenths across users while log(1 + π_C) varies by about 2. The semantic term would be silenced by construction, and H2a would fail for a reason unrelated to semantics.

**Replacement: one pseudo-observation of each evidence type.** Add to each precision the precision of a single typical unit of that evidence:

- τ_T = semantic precision of one median-coverage review from a typical-coherence user: κ₀ · ι* / (ι* + 1), with ι* = 1 − e⁻¹ and κ₀ = c₀ / (1 − c₀) from L_ρ.
- τ_C = collaborative precision of one history item with one co-user: ψ(1) = 0.5.

This is a conjugate-prior reading of the floor, fixed by rule, with no grid. It bounds the cliff: going from π_C = 0 to π_C = 0.5 now moves Δ by log 2 ≈ 0.69 instead of about 13. P2 becomes bounded rather than α → 1. That is the correct model for neural backbones, which keep a popularity prior when co-support is zero. Exact ranking-level degradation for ItemCF and EASE^R is unaffected, because z^C ≡ 0 still holds there.

Before Lock A, report the median and IQR of π_T, τ_T and π_C on development validation users. This is a descriptive unit check, not tuning.

### Fix 2 — global density: an additive, sign-constrained log-odds term

Putting ψ_g(d̄) inside π_C ties the density effect to γ and needs a new constant d_g with no principled value. The additive form follows from the v1 derivation. There, β₀ = log(a_T / a_C), the ratio of tower-level precision constants. If the CF constant grows with graph connectivity as a power, a_C ∝ d̄^η, then β₀ becomes β₀ − η · log d̄. So:

- the term is β_g · log d̄_ρ, with β_g = −η ≤ 0 required by theory (denser logs favour CF, P3);
- use log d̄, not log(1 + d̄): the power law gives log d̄, and d̄ > 0 always;
- use one statistic, d̄_ρ = |L_ρ| / |I|. Do not add giant-component share or other connectivity measures: each would be another fork.

β_g is identified from only five density levels per dataset, so it is an interpolator. The same term goes into Static-G (giving Density-Static) and Count-Gate (giving Count-Gate-g). The learnable gates already received log density as a feature in v1.

### Fix 3 — noise inflation: a median-anchored shrunk z-score for every method

The variance floor is right; the free fraction is a fork. Fix it by rule: σ₀^X = median over validation users of σ_u^X for the same (dataset, ρ, seed, tower), computed from label-free score matrices. Then σ̃_u² = σ_u² + σ₀², an empirical-Bayes shrinkage of each user's scale toward the typical scale. A user whose CF spread is tiny noise keeps a tiny z^C instead of being inflated to unit variance.

This defines a ladder that replaces the fraction grid with interpretable ablations: σ₀ = 0 is v1's z-score, σ₀ = median is v2, and σ₀ → ∞ is global-SD standardisation. P0 weakens from per-user to dataset-level affine invariance. That is deliberate, because per-user spread carries information. Every fusion method, baselines included, uses the v2 calibration.

### SERAF-P and the AttnGate gap

Keep SERAF-P as a secondary variant with the same floors. Do not tune anything to close the `all_beauty` gap: it is Δ = −0.0019 with p_holm = 0.30 on a development test set, and `seraf_rho` already exceeds AttnGate there. Chasing it would fit v2 to a test set. The comparison with learnable gates is settled instead by the non-inferiority test in F1-v2.

### Coherence

About 40–50% of sparse users have n_u = 1, so coherence is shrunk to c₀ for most instances and cannot carry a confirmatory claim. Keep it as registered (removing it now would itself be a post-hoc fork), retest it as secondary H2a-v2, and frame the paper around evidence reliability. A new single-review specificity signal (for example, review–item description alignment) is a reasonable idea for future work, but adding it now would put an untested component into the confirmatory model.

## 3. SERAF v2 locked equations

SERAF v2 changes three things in v1 and nothing else: the calibration scale, the floors in the log-precision ratio, and one density term in the gate. Three scalars are fitted on validation: β₀, β_g, γ. Method ID: `seraf2_u`.

### 3.1 Unchanged from v1

Notation, anisotropy centring, coverage ι_{u,j} and m_u, coherence c_u, shrinkage to c̃_u (λ = 1), κ_u, π_T(u) = κ_u · m_u / (m_u + 1), ψ(d) = d / (d + 1) and π_C(u) = Σ_j ψ(d_j^{−u}) are exactly as in v1 Sections 2.1, 2.3 and 2.4. All statistics are recomputed per (dataset, ρ, seed) from L_ρ only.

### 3.2 Calibration: median-anchored shrunk z-score (all fusion methods)

```latex
\sigma^{X}_{0} = \operatorname*{median}_{v \in V_{\mathrm{val}}} \sigma^{X}_{v},\qquad z^{X}_{u,i} = \frac{s^{X}_{u,i} - \mu^{X}_{u}}{\sqrt{\big(\sigma^{X}_{u}\big)^2 + \big(\sigma^{X}_{0}\big)^2}},\qquad X \in \{T, C\}
```

μ_u and σ_u are over the eligible pool I \ H_u, as in v1. σ₀^X is computed per (dataset, ρ, seed, tower) from validation users' unlabelled score matrices and frozen in Lock B; the same value is applied to test users. If σ₀^X < 10⁻⁸, set it to 10⁻⁸. The v1 rule z^X ≡ 0 for constant scores is kept.

### 3.3 Pseudo-evidence floors

```latex
\kappa_0 = \frac{c_0}{1 - c_0},\qquad \iota^{*} = 1 - e^{-1},\qquad \tau_T = \kappa_0 \cdot \frac{\iota^{*}}{\iota^{*} + 1},\qquad \tau_C = \psi(1) = \tfrac12
```

c₀ is v1's population coherence from L_ρ, clipped to [ε_c, 1 − ε_c] before use. τ_T and τ_C are fixed by rule; they are never searched.

### 3.4 Gate and fusion

```latex
\Delta_u = \log\!\big(\pi^{T}_u + \tau_T\big) - \log\!\big(\pi^{C}_u + \tau_C\big),\qquad x_g = \log \bar d_\rho,\quad \bar d_\rho = \frac{|L_\rho|}{|I|}
```

```latex
\alpha_u = \sigma\big(\beta_0 + \beta_g\,x_g + \gamma\,\Delta_u\big),\quad \beta_g \le 0,\ \gamma \ge 0,\qquad \hat s_{u,i} = \alpha_u\,z^{T}_{u,i} + (1-\alpha_u)\,z^{C,b}_{u,i}
```

|L_ρ| counts retained training interactions and |I| the fixed item pool. x_g is the same for every user in a (dataset, ρ, seed) world and is observable from the log at deployment.

### 3.5 Pair-level variant `seraf2_p` (secondary)

```latex
\Delta_{u,i} = \log\!\big(\pi^{T}_u\,q_i + \tau_T\big) - \log\!\big(\pi^{C}_u\,\psi(d_i) + \tau_C\big),\qquad \alpha_{u,i} = \sigma\big(\beta_0 + \beta_g\,x_g + \gamma\,\Delta_{u,i}\big)
```

q_i and d_i are as in v1 Section 2.6, except that q_i is computed from the item's review text retained in L_ρ (no item metadata exists). Same grid and selection as `seraf2_u`.

### 3.6 Properties (replacing v1 P0–P4)

1. **P0′ — Dataset-level invariance.** A positive affine map s ↦ a·s + b applied to all users of one tower scales σ_u and σ₀ by a, so the fused ranking is unchanged. Per-user invariance is given up on purpose: per-user spread now carries information.
2. **P1′ — Nesting.** γ = 0 and β_g = 0 give Static-G with w = σ(β₀). γ = 0 alone gives Density-Static exactly. Count-Gate-g is no longer an exact special case; its nested counterpart is ablation `seraf2_A9` (Section 4).
3. **P2′ — Bounded degradation.** For fixed π_T and x_g, α_u is largest at π_C = 0, where it equals σ(β₀ + β_g x_g + γ log((π_T + τ_T) / τ_C)), and it decreases in π_C. For ItemCF and EASE^R the fused ranking still equals the text ranking exactly when π_C = 0, because z^C ≡ 0.
4. **P3′ — Monotone shift with density.** With nested retention and corpus statistics held fixed, a denser log raises both d̄_ρ and every d_j^{−u}. Since β_g ≤ 0 and γ ≥ 0, α_u is non-increasing in ρ.
5. **P4′ — Capacity.** Δ is now bounded on both sides, so no grid point has to absorb an outlier. The grid has |G| = 952 points (Section 4.3); the uniform validation bound becomes √(ln(2|G|/δ) / 2V), which is about 0.11 at V = 426 and δ = 0.05. It is still loose and still comparative only.

### 3.7 Constants (locked)

| Constant | v2 value | Change from v1 |
| --- | --- | --- |
| τ_T | κ₀ · ι* / (ι* + 1), per (dataset, ρ, seed) | New, replaces ε = 1e−6 in Δ |
| τ_C | 0.5 | New, replaces ε = 1e−6 in Δ |
| σ₀^X | Median validation-user SD, per (dataset, ρ, seed, tower) | New |
| ε_s, ε_c, λ, d₀ | 1e−8, 1e−3, 1, 1 | Unchanged |
| Sign constraints | β_g ≤ 0, γ ≥ 0 | β_g is new |

## 4. Baselines and grids

Every v1 baseline is kept. Two density-aware gates are added so that SERAF v2 has no information advantage over its closest competitors, and every fusion method uses the v2 calibration. The selection objective, tie handling, 5-fold cross-fitting for learnable gates and all v1 learnable-gate grids are unchanged.

### 4.1 New and changed methods

| Method ID | Definition | Fitted scalars | Role |
| --- | --- | --- | --- |
| `seraf2_u` | Section 3.4 | β₀, β_g, γ | Primary |
| `seraf2_p` | Section 3.5 | β₀, β_g, γ | Secondary |
| `density_static` | α = σ(β₀ + β_g x_g) | 2 | F1-v2 comparator: global density only |
| `count_gate_g` | α_u = σ(a − b · log(1 + n_u) + β_g x_g) | 3 | F1-v2 comparator: count plus density |
| `seraf_u` (v1 formula) | v1 Section 2.5, refitted under v2 calibration | 2 | Secondary: v2 vs v1 on new data |
| `static_g`, `static_rho`, `best_single`, `lingate`, `mlpgate`, `attngate`, `best_learnable`, `rrf`, `combsum`, `combmnz` | As in v1; fusion methods use the v2 calibration | As v1 | Comparators |

The learnable gates' feature vector already includes log density; no other change.

### 4.2 Ablations of `seraf2_u` (family F3-v2)

| ID | Change | Tests |
| --- | --- | --- |
| `seraf2_A1` | c̃_u := c₀ (no coherence) | H2a-v2 |
| `seraf2_A2` | ι := 1 (no coverage) | Coverage |
| `seraf2_A3` | ψ := 1 (no co-support) | Co-support |
| `seraf2_F1` | Floors replaced by ε = 1e−6 | Fix 1 |
| `seraf2_F2` | β_g := 0 | Fix 2 |
| `seraf2_F3a` | σ₀ = 0 (v1 z-score) | Fix 3 |
| `seraf2_F3b` | Global-SD standardisation (σ₀ → ∞; divide by the tower's pooled SD) | Fix 3 alternative |
| `seraf2_T` | Shared τ₀ = 1 on both precisions (your proposal) | Unit-matching check |
| `seraf2_A9` | c̃ := c₀, ι := ι*, ψ := ψ(1): count-only restriction | Nested count gate |

### 4.3 Grids

| Method | Grid | Configs | One fit per |
| --- | --- | --- | --- |
| `seraf2_u`, `seraf2_p`, all `seraf2_*` ablations | β₀ ∈ {−4.0, −3.5, …, 4.0}; γ ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0}; β_g ∈ {0, −0.25, −0.5, −0.75, −1.0, −1.5, −2.0} | 17 × 8 × 7 = 952 | (dataset, backbone, encoder), pooled over ρ |
| `seraf2_F2` | Same with β_g = 0 | 136 | Same |
| `density_static` | β₀ and β_g grids as above | 119 | Same |
| `count_gate_g` | a ∈ β₀ grid; b ∈ γ grid; β_g grid | 952 | Same |
| `seraf_u` (v1 formula) | v1 grid | 78 | Same |

γ = 0 is added so that `seraf2_u` can collapse to `density_static` if the data say so; P4′ then uses |G| = 952 (bound ≈ 0.11). Tie-break for `seraf2_*`: γ closest to 1, then β_g closest to 0, then smallest |β₀|.

**Boundary rule (pre-registered, validation only).** If the selected value of any scalar lies on its grid edge, other than the theory edges β_g = 0 and γ = 0, extend that axis by two more steps once, reselect on validation, and set `boundary_extended = true` in the record. No second extension is allowed.

## 5. Untouched categories and the two-stage lock

The new cohorts are built by a rule fixed in Lock A, from counts only, and never re-drawn. No model, embedding or metric touches `appliances` or `musical_instruments` before Lock A, and no test target is scored before Lock B.

### 5.1 Cohort construction rules

1. **Inputs.** `Appliances.jsonl` and `Musical_Instruments.jsonl` only; no item metadata files are used. The existing text tower embeds each review's own `title + text`, exactly as in v1. Item-side text (the tower's item representation and q_i in `seraf2_p`) comes from the item's reviews retained in L_ρ. Do not add metadata in v2: it would change the tower between studies. This also clarifies v1 Section 2.1, whose parenthetical listed an item title; the registered definition ("the text the existing text tower uses") governs, and the paper describes the tower as review title + text.
2. **Cleaning.** Run the v1 cleaning code at the v1 commit, unchanged: same deduplication, text normalisation and timestamp ordering.
3. **Core filter.** Apply the v1 3/2/3-core filter with the v1 builder's own parameters and iteration rule.
4. **Deterministic user sample.** Rank surviving users by h(u) = integer value of SHA-256("seraf-v2|" + category + "|" + user_id) and keep the K smallest. Re-run the core filter on the sample using the v1 iteration rule.
5. **Choosing K (counts only).** Try K = 3,000, 3,500, 4,000, … in steps of 500. Select the smallest K whose cohort, after the v1 split into training, validation and test roles, has at least 2,000 test users and 400 validation users. Cap: the item pool must not exceed 8,000; if the cap binds first, take the largest K under it. Log every tried K in `cohort_construction_log.csv`.
6. **Split and sparsity.** Chronological leave-one-out exactly as v1; ρ ∈ {10, 30, 50, 70, 100}%, `global_sparse`, nested masks.
7. **Seeds.** On the new categories the retention mask varies with the seed (`mask_varies_with_seed = true`), nested within each seed. The development categories keep their v1 caches.
8. **Sanity bands (report, never act).** Median training history between 1 and 4; density between 0.02% and 0.5%. A cohort outside a band is reported as is; it is not re-sampled.

The 2,000-test-user target doubles v1's per-category power and gives about 4,000 users in the pooled confirmatory test, roughly halving v1's MDE.

### 5.2 Encoders on the new categories

MiniLM is the only confirmatory encoder. BLaIR was pretrained on Amazon Reviews 2023 data, so it may have seen these categories' review text, including test-period reviews. Exclude it from the new categories, and add this overlap as a limitation for v1's H4c. TF-IDF is optional and exploratory.

### 5.3 Primary backbone

b* stays `lightgcn`, locked from v1. It is not re-selected on the new categories. It is also the backbone where Fix 1 matters most, because it keeps a popularity prior when π_C = 0.

### 5.4 Order of operations

1. Implement v2 and the cohort builder; pass the v2 smoke tests (Section 7) on development categories using validation only.
2. **Lock A.** Write `LOCK_A.json` with the SHA-256 of this amendment file (`SERAF_Protocol_v2_amendment.md`, unmodified), the code commit, the cohort-builder commit and the UTC time. Post the hash to OSF.
3. Build both new cohorts by Section 5.1. Build all caches. Fit every method on validation for all four categories.
4. Compute the MDE from the new categories' validation users.
5. **Lock B.** Write `resolved_hyperparams_v2.json`, then `LOCK_B.json` with its hash plus the hashes of `cohort_construction_log.csv`, `dataset_stats.csv`, `calibration_scales.csv` and `floors.csv`.
6. Single test pass on all four categories. Every call is logged in `test_access_log.csv` as in v1.
7. Statistics and diagnostics from the per-user files.

Allowed between Lock A and Lock B: counts, cohort statistics and validation-only fitting. Not allowed: any metric on test targets, any re-draw of a cohort, any change to grids, families or rules.

## 6. Confirmatory family F1-v2 and the claims map

F1-v2 is five tests on the two untouched categories, pooled. Pooling with equal category weights roughly doubles the sample per test compared with v1's per-category tests, and five tests instead of eight lowers the smallest Holm threshold from 0.0063 to 0.01.

### 6.1 Primary endpoint and test procedure

- **Endpoint:** full-ranking NDCG@10, ρ-avg, encoder `minilm`, backbone `lightgcn`. Per-user score = mean over seeds and ρ, as in v1.
- **Pooled effect:** Δ = ½ (Δ_appliances + Δ_musical_instruments), equal category weights.
- **Stratified paired cluster bootstrap:** resample users with replacement within each category; B = 10,000; bootstrap seed 20261127; percentile 95% CI.
- **Superiority p-value:** two-sided, centred, as in v1.
- **NI p-value** (H₀: Δ ≤ −δ): p = (1 + #{Δ*_b − Δ̂ ≥ Δ̂ + δ}) / (B + 1), with δ = 0.02 × the comparator's pooled mean.
- **Multiplicity:** Holm across all five tests at FWER 0.05.

| Test | Comparison | Type | What it establishes |
| --- | --- | --- | --- |
| F1.1 | `seraf2_u` vs `static_g` | Superiority | Adaptive fusion beats the fixed-weight design of the desk-rejected draft |
| F1.2 | `seraf2_u` vs `best_single` | Superiority | Fusion beats the strongest single model, chosen on validation |
| F1.3 | `seraf2_u` vs `density_static` | Superiority | Per-user evidence adds to global density adaptation |
| F1.4 | `seraf2_u` vs `count_gate_g` | Superiority | Reliability adds to history length plus density |
| F1.5 | `seraf2_u` vs `best_learnable` | Non-inferiority, δ = 2% | A 3-scalar closed-form gate is as accurate as validation-fitted neural gates |

### 6.2 Secondary and diagnostic families (Holm within each)

| Family | Content | Tests |
| --- | --- | --- |
| F2-v2a | F1 per category | 10 |
| F2-v2b | `seraf2_u` vs `seraf_u` (v1 formula), pooled: do the fixes generalise to unseen data? | 1 |
| F2-v2c | Per-ρ pooled tests vs `density_static` and `count_gate_g` | 10 |
| F2-v2-floor | NI vs `best_single` at each ρ, pooled | 5 |
| F3-v2 | The nine ablations in Section 4.2 vs `seraf2_u`, pooled | 9 |
| F4-v2 | α trend (Page) and calibration AUC vs `count_gate_g`, per new category | 6 |
| F5-v2 | `seraf2_u` vs `static_g` and vs `density_static` for ItemCF, EASE^R, GF-CF, pooled | 6 |
| Replicates | Hit@10 and `sampled100` versions of F1-v2, reported as separate blocks | 5 + 5 |
| Dev | Every family above on `all_beauty` and `handmade`, labelled "development replication", next to the v1 numbers | No confirmatory weight |

**Diagnostic for the hist = 1 question (descriptive).** For users with n_u = 1, split by π_C = 0 vs π_C > 0 and report α and NDCG@10 under the v1 formula and under v2. If the gain concentrates at π_C = 0, the cliff explanation is supported. If it concentrates at π_C > 0 and is carried by β_g, the fractured-graph explanation is.

### 6.3 Pre-registered claims map

The paper reports Study 1 (v1, registered, development categories) and Study 2 (v2, registered, untouched categories) in every case. What the paper may claim depends only on F1-v2:

| F1-v2 outcome | Permitted headline claim | Title |
| --- | --- | --- |
| F1.1–F1.4 all pass | Per-user evidence reliability improves density-aware fusion of review text and CF | SERAF: Evidence-Reliability-Aware Fusion of Review Text and Collaborative Signals for Sparse Recommendation |
| F1.1, F1.2 and F1.5 pass; F1.3 or F1.4 fails | A density-aware closed-form gate matches learnable gates at a fraction of the cost; per-user reliability improves calibration (F4-v2), not accuracy beyond density and count | A Density-Aware Closed-Form Gate for Fusing Review Text and Collaborative Filtering under Interaction Sparsity |
| F1.1 and F1.2 pass; F1.5 fails | Closed-form fusion beats static and single models; learnable gates are more accurate at higher cost; the trade-off is quantified | As the row above, with "Cost–Accuracy Trade-offs" in the subtitle |
| F1.1 or F1.2 fails | No confirmed fusion gain on untouched data; the paper is an empirical study of when reliability-aware fusion helps | When Does Reliability-Aware Fusion Help Sparse Review-Based Recommendation? A Two-Study Pre-Registered Evaluation |

Rows apply top-down; the first matching row governs. The abstract states the F1-v2 result for every test, including failures. Development-category results never upgrade a claim.

## 7. Engineering delta

v2 reuses the v1 pipeline, schemas and statistics code. Only the items below change. Write all outputs to `outputs/seraf_v2/`, leaving `outputs/seraf_v1/` read-only.

### 7.1 Vocabulary and schema additions

- `dataset` adds `appliances`, `musical_instruments`, and `pooled_new` (for F1-v2 rows in summary and significance files).
- `method` adds `seraf2_u`, `seraf2_p`, `density_static`, `count_gate_g`, and the ablation IDs in Section 4.2.
- Append two columns, in this order, at the end of every v1 CSV schema: `study` ∈ {`v1`, `v2`} and `data_role` ∈ {`development`, `confirmatory`}. Appending keeps v1 parsers working.
- `reliability_per_user.csv.gz` appends `tau_T`, `tau_C`, `x_g`, `sigma_tilde_T`, `sigma_tilde_C`, `alpha_seraf2_u`, `alpha_density_static`, `alpha_count_gate_g` before `study`.
- `resolved_hyperparams_v2.json` adds `beta_g` and `boundary_extended` per fitted method.

### 7.2 New files

```csv
category,K,n_users_after_core,n_train_users,n_val_users,n_test_users,n_pool_items,n_interactions,density_pct,median_hist,meets_targets,cap_binding,selected
appliances,4500,4380,3120,560,2040,6110,15820,0.083,2,true,false,true
```

`cohort_construction_log.csv`: one row per tried K.

```csv
dataset,rho,seed,tower,sigma0,n_val_users
appliances,30,2027,lightgcn,0.412000,560
```

`calibration_scales.csv`: one row per (dataset, ρ, seed, tower).

```csv
dataset,rho,seed,c0,kappa0,tau_T,tau_C,n_interactions,n_pool_items,dbar,x_g
appliances,30,2027,0.181000,0.221000,0.085000,0.5,4746,6110,0.776800,-0.252500
```

`floors.csv`: one row per (dataset, ρ, seed).

```csv
dataset,rho,seed,backbone,pi_C_zero,n_users,alpha_v1,alpha_v2,ndcg10_v1_formula,ndcg10_v2,delta,ci_low,ci_high
appliances,10,all,lightgcn,true,612,0.999100,0.781000,0.021000,0.024500,0.003500,0.000400,0.006700
```

`hist1_split_diagnostics.csv`: one row per (dataset, ρ, backbone, π_C stratum) for test users with n_u = 1.

`LOCK_A.json` and `LOCK_B.json` follow the v1 `LOCK.json` layout, plus the extra hashes listed in Section 5.4. All example rows are format illustrations, not expected results.

### 7.3 Run matrix

| Categories | Caches | Fusion fits |
| --- | --- | --- |
| `all_beauty`, `handmade` (development) | Reuse v1 caches; recompute calibration scales and floors only | All v2 methods and ablations |
| `appliances`, `musical_instruments` (confirmatory) | New: Pop, MiniLM text, ItemCF, BPR-MF, LightGCN, EASE^R, GF-CF, Turbo-CF, MultVAE × 5 ρ × 5 seeds × {val, test}; TF-IDF optional | All v1 and v2 methods |

The 1.5–2 GPU-hour estimate applies to the development categories only. The new categories need full caches with seed-varying masks; budget one working day on the 4 × RTX 4090 setup, with LightGCN, MultVAE and BPR-MF spread across GPUs as in v1. If time runs short, drop TF-IDF, then Turbo-CF and MultVAE as single-signal rows. Do not drop LightGCN, EASE^R, ItemCF, GF-CF, MiniLM or any seed.

### 7.4 v2 smoke tests (in addition to v1's)

- [ ] **Bounded Δ.** For every user, Δ_u is finite; moving π_C from 0 to 0.5 changes Δ by exactly log 2.
- [ ] **Floors.** τ_T matches κ₀ · ι* / (ι* + 1) from `floors.csv`; τ_C = 0.5 everywhere.
- [ ] **Unit check (before Lock A).** Report median and IQR of π_T, τ_T and π_C on development validation users. Descriptive only.
- [ ] **Shrunk z invariance (P0′).** Replacing a tower's raw scores by 3.7 × s − 2 for all users leaves fused rankings unchanged.
- [ ] **Ladder endpoints.** σ₀ = 0 reproduces v1 z-scores; a very large σ₀ reproduces global-SD ranking order.
- [ ] **Nesting (P1′).** γ = 0, β_g = 0 reproduces `static_g`; γ = 0 reproduces `density_static`; `seraf2_A9` matches its closed form to 1e−9.
- [ ] **Density term.** x_g is identical for all users within a (dataset, ρ, seed) and increases with ρ.
- [ ] **Sign constraints.** No selected configuration has β_g > 0 or γ < 0.
- [ ] **Cohort determinism.** Building each new cohort twice gives identical SHA-256 hashes of the interaction files.
- [ ] **Seed-varying nested masks.** On new categories, masks differ across seeds and are nested within each seed.
- [ ] **No early access.** Before Lock A, no cache, embedding or metric file exists for either new category. The test scorer refuses new categories without a valid `LOCK_B.json`.
- [ ] **Encoder guard.** The pipeline refuses `blair` on `appliances` and `musical_instruments`.
