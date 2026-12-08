#!/usr/bin/env python3
"""User-cluster bootstrap re-analysis of the locked text-win AUC diagnostics (DEV-4).

Purpose
-------
The locked F4 / F4-v2 / Dev-F4 AUC tests (``seraf.stats_eval.bootstrap_auc_test``)
resampled rows of the flattened user x retention x seed table, so repeated
observations of one user were treated as independent. This script keeps the
locked estimand and point estimates unchanged and replaces only the resampling
unit: users are resampled with replacement and every row of a drawn user enters
the resample with that user's multiplicity.

It also reports a secondary, descriptive estimand: the AUC restricted to
pairs that share a retention level (``within_rho``), because a gate that is
constant within a level (Density-Static) still obtains a pooled AUC != 0.5
when its level-wise value tracks the level-wise text-win rate.

Inputs are read only; nothing locked is modified. All outputs go to --out-dir.

Validation gates (exit code 1 if any fails)
-------------------------------------------
G-a  Weighted-AUC kernel equals sklearn ``roc_auc_score(sample_weight=...)``
     on random resamples (|diff| <= 1e-12).
G-b  Recomputed pooled point AUC per (dataset, gate) equals the locked
     ``reliability_diagnostics.csv`` value (rho == "all") within 6e-7, and the
     tie count equals the locked ``n_ties_excluded``.
G-c  Number of non-tie rows equals the locked ``n_users`` field of the H3b/H3c
     rows in ``holm_significance.csv``.
G-d  Recomputed reliability-bin counts, alpha means and text-win rates equal
     the locked ``reliability_bins.csv`` rows within 6e-7 (Study 2 only when
     the bins file is supplied).

Verification Scope
------------------
Proves: the re-analysis uses the same rows, labels, scores and point estimates
as the locked AUC tests (G-b, G-c, G-d), and that the weighted kernel is
numerically identical to sklearn (G-a). Cannot detect: errors upstream of
``reliability_per_user.csv.gz`` (gate fitting, rank computation, text-win
labelling), and it does not make the pooled AUC a per-user discrimination
measure; the within-rho estimand is descriptive and was not pre-specified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

BOOTSTRAP_B_DEFAULT: int = 10_000
# Same constant as seraf.stats_eval.BOOTSTRAP_SEED, so that the resampling unit
# is the only change relative to the locked analysis.
BOOTSTRAP_SEED_DEFAULT: int = 20261127
POINT_TOL: float = 6e-7
KERNEL_TOL: float = 1e-12

# (gate_a, comparator gate or None, holm family, hypothesis ids)
STUDY_SPECS: dict[str, dict] = {
    "v1": {
        "gates": {"seraf_u": "alpha_seraf_u", "count_gate": "alpha_count_gate"},
        "primary": "seraf_u",
        "comparator": "count_gate",
        "families": {"F4"},
    },
    "v2": {
        "gates": {
            "seraf2_u": "alpha_seraf2_u",
            "count_gate_g": "alpha_count_gate_g",
            "density_static": "alpha_density_static",
        },
        "primary": "seraf2_u",
        "comparator": "count_gate_g",
        "families": {"F4-v2", "Dev-F4"},
    },
}


# ----------------------------------------------------------------------------
# Weighted AUC kernels
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class AucDesign:
    """Precomputed index structure for repeated weighted-AUC evaluation."""

    score_idx: np.ndarray  # (n,) dense rank of score within its stratum block
    n_keys: int  # number of unique scores (global)
    stratum: np.ndarray  # (n,) stratum id in [0, n_strata)
    n_strata: int
    is_pos: np.ndarray  # (n,) bool


def make_design(scores: np.ndarray, labels: np.ndarray, stratum: np.ndarray | None) -> AucDesign:
    uniq, inv = np.unique(scores, return_inverse=True)
    if stratum is None:
        st = np.zeros(scores.shape[0], dtype=np.int64)
        n_strata = 1
    else:
        _, st = np.unique(stratum, return_inverse=True)
        n_strata = int(st.max()) + 1
    return AucDesign(
        score_idx=inv.astype(np.int64),
        n_keys=int(uniq.shape[0]),
        stratum=st.astype(np.int64),
        n_strata=n_strata,
        is_pos=labels.astype(bool),
    )


def weighted_auc(design: AucDesign, w: np.ndarray) -> float:
    """AUC with row weights; ties in score count 1/2 (Mann-Whitney).

    With ``n_strata > 1`` only pairs inside the same stratum are compared and
    the result is the pair-weighted mean of the stratum AUCs.
    Returns NaN when no positive-negative pair exists.
    """
    k = design.n_keys
    key = design.stratum * k + design.score_idx
    size = design.n_strata * k
    wp = np.bincount(key[design.is_pos], weights=w[design.is_pos], minlength=size).reshape(design.n_strata, k)
    wn = np.bincount(key[~design.is_pos], weights=w[~design.is_pos], minlength=size).reshape(design.n_strata, k)
    neg_below = np.cumsum(wn, axis=1) - wn
    num = float(np.sum(wp * (neg_below + 0.5 * wn)))
    den = float(np.sum(wp.sum(axis=1) * wn.sum(axis=1)))
    return num / den if den > 0 else float("nan")


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def derived_seed(base_seed: int, study: str, dataset: str) -> np.random.SeedSequence:
    """Seed depends only on (study, dataset); never on the gate."""
    return np.random.SeedSequence([base_seed, zlib.crc32(f"{study}:{dataset}".encode())])


def boot_p_two_sided(boot: np.ndarray, est: float, null: float) -> float:
    """Same centred formula as seraf.stats_eval: (1 + #{|b-est| >= |est-null|}) / (B+1)."""
    boot = boot[np.isfinite(boot)]
    return float((1 + np.sum(np.abs(boot - est) >= abs(est - null))) / (boot.shape[0] + 1))


def holm_adjust(p: Iterable[float]) -> list[float]:
    p_arr = np.asarray(list(p), dtype=float)
    m = p_arr.shape[0]
    order = np.argsort(p_arr, kind="mergesort")
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_arr[idx]))
        adj[idx] = running
    return adj.tolist()


# ----------------------------------------------------------------------------
# Core analysis
# ----------------------------------------------------------------------------
def analyse_dataset(
    df: pd.DataFrame,
    study: str,
    dataset: str,
    gates: dict[str, str],
    primary: str,
    comparator: str,
    n_boot: int,
    base_seed: int,
) -> tuple[list[dict], list[dict], dict]:
    sub = df[(df["dataset"] == dataset) & (df["split"] == "test")].copy()
    n_rows_all = int(sub.shape[0])
    valid = sub[sub["text_wins"].isin([0.0, 1.0])].reset_index(drop=True)
    n_ties = n_rows_all - int(valid.shape[0])
    for col in gates.values():
        if valid[col].isna().any():
            raise ValueError(f"NaN in {col} for {study}/{dataset}")
    labels = valid["text_wins"].to_numpy(dtype=float)
    users, row_user = np.unique(valid["user_id"].to_numpy(), return_inverse=True)
    n_users = int(users.shape[0])
    rho = valid["rho"].astype(str).to_numpy()

    designs: dict[tuple[str, str], AucDesign] = {}
    for g, col in gates.items():
        s = valid[col].to_numpy(dtype=float)
        designs[(g, "pooled")] = make_design(s, labels, None)
        designs[(g, "within_rho")] = make_design(s, labels, rho)

    ones = np.ones(valid.shape[0])
    point = {key: weighted_auc(d, ones) for key, d in designs.items()}

    ss = derived_seed(base_seed, study, dataset)
    rng_user, rng_inst = (np.random.default_rng(s) for s in ss.spawn(2))
    boot_user = {key: np.empty(n_boot) for key in designs}
    boot_inst = {key: np.empty(n_boot) for key in designs if key[1] == "pooled"}
    n_rows = valid.shape[0]
    for b in range(n_boot):
        draw = rng_user.integers(0, n_users, n_users)
        w_user = np.bincount(draw, minlength=n_users)[row_user].astype(float)
        w_inst = np.bincount(rng_inst.integers(0, n_rows, n_rows), minlength=n_rows).astype(float)
        for key, d in designs.items():
            boot_user[key][b] = weighted_auc(d, w_user)
            if key in boot_inst:
                boot_inst[key][b] = weighted_auc(d, w_inst)

    rows: list[dict] = []
    for (g, est), d in designs.items():
        bu = boot_user[(g, est)]
        rec = {
            "study": study,
            "dataset": dataset,
            "gate": g,
            "estimand": est,
            "n_users": n_users,
            "n_instances_nontie": int(n_rows),
            "n_ties_excluded": n_ties,
            "auc": point[(g, est)],
            "ci_low_user": float(np.nanpercentile(bu, 2.5)),
            "ci_high_user": float(np.nanpercentile(bu, 97.5)),
            "se_user": float(np.nanstd(bu, ddof=1)),
            "p_raw_vs_0.5_user": boot_p_two_sided(bu, point[(g, est)], 0.5),
            "B": n_boot,
            "boot_seed": base_seed,
        }
        if est == "pooled":
            bi = boot_inst[(g, est)]
            rec.update(
                {
                    "ci_low_instance": float(np.nanpercentile(bi, 2.5)),
                    "ci_high_instance": float(np.nanpercentile(bi, 97.5)),
                    "se_instance": float(np.nanstd(bi, ddof=1)),
                    "design_effect_var": float(np.nanvar(bu, ddof=1) / np.nanvar(bi, ddof=1)),
                }
            )
        rows.append(rec)

    paired: list[dict] = []
    for est in ("pooled", "within_rho"):
        da = boot_user[(primary, est)] - boot_user[(comparator, est)]
        delta = point[(primary, est)] - point[(comparator, est)]
        paired.append(
            {
                "study": study,
                "dataset": dataset,
                "gate_a": primary,
                "gate_b": comparator,
                "estimand": est,
                "auc_a": point[(primary, est)],
                "auc_b": point[(comparator, est)],
                "delta_auc": delta,
                "ci_low_user": float(np.nanpercentile(da, 2.5)),
                "ci_high_user": float(np.nanpercentile(da, 97.5)),
                "p_diff_raw_user": boot_p_two_sided(da, delta, 0.0),
                "n_users": n_users,
                "B": n_boot,
                "boot_seed": base_seed,
            }
        )

    meta = {"valid": valid, "row_user": row_user, "n_users": n_users, "rng_seed_seq": ss}
    return rows, paired, meta


def reliability_bins_cluster(
    valid: pd.DataFrame,
    row_user: np.ndarray,
    n_users: int,
    study: str,
    dataset: str,
    gate: str,
    col: str,
    n_boot: int,
    seed_seq: np.random.SeedSequence,
) -> list[dict]:
    aa = valid[col].to_numpy(dtype=float)
    ww = valid["text_wins"].to_numpy(dtype=float)
    edges = np.linspace(0.0, 1.0, 11)
    masks = []
    for bid in range(10):
        lo, hi = edges[bid], edges[bid + 1]
        masks.append((aa >= lo) & ((aa <= hi) if bid == 9 else (aa < hi)))
    rng = np.random.default_rng(seed_seq.spawn(3)[2])
    boots = np.full((n_boot, 10), np.nan)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_users, n_users), minlength=n_users)[row_user].astype(float)
        for bid, m in enumerate(masks):
            sw = w[m].sum()
            if sw > 0:
                boots[b, bid] = float(np.dot(w[m], ww[m]) / sw)
    out = []
    for bid, m in enumerate(masks):
        if not m.any():
            continue
        out.append(
            {
                "study": study,
                "dataset": dataset,
                "gate_method": gate,
                "bin_id": bid,
                "alpha_lo": edges[bid],
                "alpha_hi": edges[bid + 1],
                "n_instances": int(m.sum()),
                "n_users_distinct": int(np.unique(row_user[m]).shape[0]),
                "alpha_mean": float(aa[m].mean()),
                "text_win_rate": float(ww[m].mean()),
                "ci_low_user": float(np.nanpercentile(boots[:, bid], 2.5)),
                "ci_high_user": float(np.nanpercentile(boots[:, bid], 97.5)),
                "B": n_boot,
            }
        )
    return out


# ----------------------------------------------------------------------------
# Validation gates
# ----------------------------------------------------------------------------
def gate_a_kernel(df: pd.DataFrame, col: str, seed: int) -> tuple[bool, float]:
    from sklearn.metrics import roc_auc_score

    v = df[(df["split"] == "test") & df["text_wins"].isin([0.0, 1.0])].reset_index(drop=True)
    v = v.iloc[: min(20_000, v.shape[0])]
    y = v["text_wins"].to_numpy(dtype=float)
    s = v[col].to_numpy(dtype=float)
    d = make_design(s, y, None)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(5):
        w = rng.integers(0, 4, y.shape[0]).astype(float)
        if w[y == 1].sum() == 0 or w[y == 0].sum() == 0:
            continue
        worst = max(worst, abs(weighted_auc(d, w) - roc_auc_score(y, s, sample_weight=w)))
    return worst <= KERNEL_TOL, worst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", choices=sorted(STUDY_SPECS), required=True)
    ap.add_argument("--per-user", type=Path, required=True, help="reliability_per_user.csv.gz (locked)")
    ap.add_argument("--diagnostics", type=Path, required=True, help="locked reliability_diagnostics.csv")
    ap.add_argument("--holm", type=Path, required=True, help="locked holm_significance.csv")
    ap.add_argument("--bins", type=Path, default=None, help="locked reliability_bins.csv (optional, gate G-d)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_B_DEFAULT)
    ap.add_argument("--seed", type=int, default=BOOTSTRAP_SEED_DEFAULT)
    args = ap.parse_args(argv)

    t0 = time.time()
    spec = STUDY_SPECS[args.study]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.per_user, compression="infer")
    need = {"dataset", "split", "rho", "user_id", "text_wins", *spec["gates"].values()}
    missing = need - set(df.columns)
    if missing:
        print(f"FAIL: missing columns {sorted(missing)}", file=sys.stderr)
        return 1

    diag = pd.read_csv(args.diagnostics)
    holm = pd.read_csv(args.holm)
    holm_f4 = holm[holm["family_id"].isin(spec["families"])].copy()
    datasets = sorted(holm_f4["dataset"].unique())

    gates_log: dict[str, dict] = {}
    ok_a, worst = gate_a_kernel(df, spec["gates"][spec["primary"]], args.seed)
    gates_log["G-a_kernel_vs_sklearn"] = {"pass": ok_a, "max_abs_diff": worst}

    auc_rows: list[dict] = []
    paired_rows: list[dict] = []
    bin_rows: list[dict] = []
    gb_fail: list[str] = []
    gc_fail: list[str] = []
    for ds in datasets:
        rows, paired, meta = analyse_dataset(
            df, args.study, ds, spec["gates"], spec["primary"], spec["comparator"], args.n_boot, args.seed
        )
        auc_rows += rows
        paired_rows += paired
        for r in rows:
            if r["estimand"] != "pooled":
                continue
            lk = diag[(diag["dataset"] == ds) & (diag["rho"].astype(str) == "all") & (diag["gate_method"] == r["gate"])]
            if lk.shape[0] != 1:
                gb_fail.append(f"{ds}/{r['gate']}: locked row count {lk.shape[0]}")
                continue
            d_auc = abs(r["auc"] - float(lk["auc_textwin"].iloc[0]))
            r["locked_auc"] = float(lk["auc_textwin"].iloc[0])
            r["locked_ci_low_instance"] = float(lk["auc_ci_low"].iloc[0])
            r["locked_ci_high_instance"] = float(lk["auc_ci_high"].iloc[0])
            if d_auc > POINT_TOL or int(lk["n_ties_excluded"].iloc[0]) != r["n_ties_excluded"]:
                gb_fail.append(f"{ds}/{r['gate']}: |dAUC|={d_auc:.2e}, ties {r['n_ties_excluded']} vs {int(lk['n_ties_excluded'].iloc[0])}")
        for _, h in holm_f4[(holm_f4["dataset"] == ds) & holm_f4["hypothesis_id"].str.startswith(("H3b", "H3c"))].iterrows():
            if int(h["n_users"]) != rows[0]["n_instances_nontie"]:
                gc_fail.append(f"{ds}/{h['hypothesis_id']}: {int(h['n_users'])} vs {rows[0]['n_instances_nontie']}")
        if args.bins is not None:
            bin_gates = (spec["primary"], spec["comparator"], "density_static") if args.study == "v2" else (spec["primary"],)
            for g in bin_gates:
                bin_rows += reliability_bins_cluster(
                    meta["valid"], meta["row_user"], meta["n_users"], args.study, ds, g,
                    spec["gates"][g], args.n_boot, meta["rng_seed_seq"],
                )
    gates_log["G-b_point_auc_and_ties_vs_locked"] = {"pass": not gb_fail, "failures": gb_fail}
    gates_log["G-c_instance_count_vs_locked_n_users"] = {"pass": not gc_fail, "failures": gc_fail}

    if args.bins is not None:
        lb = pd.read_csv(args.bins)
        gd_fail: list[str] = []
        for r in bin_rows:
            m = lb[(lb["dataset"] == r["dataset"]) & (lb["gate_method"] == r["gate_method"]) & (lb["bin_id"] == r["bin_id"])]
            if m.shape[0] != 1:
                gd_fail.append(f"{r['dataset']}/{r['gate_method']}/bin{r['bin_id']}: locked rows {m.shape[0]}")
                continue
            m = m.iloc[0]
            r["locked_ci_low_instance"] = float(m["ci_low"])
            r["locked_ci_high_instance"] = float(m["ci_high"])
            if (int(m["n_users"]) != r["n_instances"] or abs(float(m["alpha_mean"]) - r["alpha_mean"]) > POINT_TOL
                    or abs(float(m["text_win_rate"]) - r["text_win_rate"]) > POINT_TOL):
                gd_fail.append(f"{r['dataset']}/{r['gate_method']}/bin{r['bin_id']}")
        gates_log["G-d_reliability_bins_vs_locked"] = {"pass": not gd_fail, "failures": gd_fail}

    # Holm re-adjustment inside each locked F4 family, replacing only H3b/H3c p_raw.
    holm_out = []
    auc_df = pd.DataFrame(auc_rows)
    pr_df = pd.DataFrame(paired_rows)
    for fam, g in holm_f4.groupby("family_id", sort=True):
        g = g.copy()
        new_p = []
        for _, h in g.iterrows():
            hid = str(h["hypothesis_id"])
            if hid.startswith("H3b"):
                p = auc_df[(auc_df["dataset"] == h["dataset"]) & (auc_df["gate"] == spec["primary"]) & (auc_df["estimand"] == "pooled")]["p_raw_vs_0.5_user"].iloc[0]
            elif hid.startswith("H3c"):
                p = pr_df[(pr_df["dataset"] == h["dataset"]) & (pr_df["estimand"] == "pooled")]["p_diff_raw_user"].iloc[0]
            else:
                p = float(h["p_raw"])  # H3a trend test: per-user means, unchanged
            new_p.append(float(p))
        g["p_raw_user_cluster"] = new_p
        g["p_holm_user_cluster"] = holm_adjust(new_p)
        g["reject_user_cluster_0.05"] = g["p_holm_user_cluster"] < 0.05
        holm_out.append(g[["family_id", "hypothesis_id", "dataset", "method_a", "method_b", "mean_a", "mean_b",
                           "p_raw", "p_holm", "p_raw_user_cluster", "p_holm_user_cluster", "reject_user_cluster_0.05"]])

    tag = f"study_{args.study}"
    auc_df.to_csv(args.out_dir / f"{tag}_auc_user_cluster.csv", index=False, float_format="%.6f")
    pr_df.to_csv(args.out_dir / f"{tag}_auc_paired_user_cluster.csv", index=False, float_format="%.6f")
    pd.concat(holm_out).to_csv(args.out_dir / f"{tag}_F4_holm_user_cluster.csv", index=False, float_format="%.6g")
    if bin_rows:
        pd.DataFrame(bin_rows).to_csv(args.out_dir / f"{tag}_reliability_bins_user_cluster.csv", index=False, float_format="%.6f")

    all_pass = all(v["pass"] for v in gates_log.values())
    manifest = {
        "script": Path(__file__).name,
        "script_sha256": sha256_of(Path(__file__)),
        "study": args.study,
        "inputs": {p.name: sha256_of(p) for p in (args.per_user, args.diagnostics, args.holm) + ((args.bins,) if args.bins else ())},
        "n_boot": args.n_boot,
        "seed": args.seed,
        "seed_rule": "SeedSequence([seed, crc32('study:dataset')]); independent of gate",
        "datasets": datasets,
        "validation_gates": gates_log,
        "all_gates_pass": all_pass,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "runtime_s": round(time.time() - t0, 1),
        "verification_scope": (
            "Proves identical rows, labels, scores and point estimates to the locked AUC tests and an exact "
            "weighted kernel. Cannot detect errors upstream of reliability_per_user.csv.gz; within_rho is a "
            "descriptive, non-pre-specified estimand."
        ),
    }
    (args.out_dir / f"{tag}_run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps({"study": args.study, "all_gates_pass": all_pass, "gates": gates_log,
                      "runtime_s": manifest["runtime_s"]}, indent=2, default=str))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
