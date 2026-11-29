"""Strict schema and controlled-vocabulary validator for Section 5.0 & 5.5 artefacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from seraf.constants import ALLOWED_METHODS, DATASETS, ENCODERS, METRICS, PLUG_IN_BACKBONES, PROTOCOLS, RHO_STRS, SPLITS

SCHEMAS: dict[str, list[str]] = {
    "dataset_stats.csv": [
        "dataset", "rho", "seed", "n_train_users", "n_pool_items", "n_interactions",
        "density_pct", "median_hist", "n_val_users", "n_test_users", "n_val_empty",
        "n_test_empty", "mask_varies_with_seed", "nested_ok",
    ],
    "run_manifest.csv": [
        "run_id", "phase", "dataset", "rho", "seed", "model", "encoder", "split",
        "cache_path", "sha256", "wallclock_s", "device", "git_commit", "status",
    ],
    "validation_selection.csv": [
        "dataset", "encoder", "backbone", "method", "config_id", "params_json",
        "rho", "seed", "val_ndcg10_full", "val_hit10_full", "val_ndcg10_sampled100", "selected",
    ],
    "main_results_summary.csv": [
        "dataset", "encoder", "backbone", "method", "method_family", "protocol",
        "rho", "metric", "mean", "sd_over_seeds", "ci_low", "ci_high",
        "n_users", "n_empty_history", "n_seeds",
    ],
    "holm_significance.csv": [
        "family_id", "hypothesis_id", "dataset", "encoder", "backbone", "protocol",
        "rho", "metric", "method_a", "method_b", "test_type", "mean_a", "mean_b",
        "delta", "rel_delta_pct", "ci_low", "ci_high", "p_raw", "holm_rank",
        "holm_threshold", "p_holm", "reject", "ni_margin", "ni_lower_bound",
        "ni_pass", "seeds_a_gt_b", "n_users", "B", "boot_seed",
    ],
    "ablation_summary.csv": [
        "dataset", "encoder", "backbone", "protocol", "variant_id", "method",
        "variant_desc", "rho", "metric", "mean", "ci_low", "ci_high",
        "delta_vs_full", "delta_ci_low", "delta_ci_high", "p_holm", "reject",
        "selected_params_json",
    ],
    "reliability_per_user.csv.gz": [
        "dataset", "split", "rho", "seed", "encoder", "backbone", "user_id",
        "n_hist", "m_sem", "coverage_mean", "pair_mass", "coherence_raw",
        "coherence_shrunk", "kappa", "pi_T", "m_collab", "pi_C", "frac_cold_hist",
        "delta_log", "r_u", "alpha_seraf_u", "alpha_count_gate", "alpha_static_g",
        "alpha_lingate", "alpha_mlpgate", "alpha_attngate_mean", "rank_text",
        "rank_cf", "text_wins", "alpha_oracle_val",
    ],
    "reliability_diagnostics.csv": [
        "dataset", "encoder", "backbone", "rho", "gate_method", "alpha_mean",
        "alpha_median", "alpha_q25", "alpha_q75", "frac_pi_C_zero",
        "alpha_mean_pi_C_zero", "auc_textwin", "auc_ci_low", "auc_ci_high",
        "n_ties_excluded", "spearman_oracle_val", "page_L", "page_p",
    ],
    "reliability_bins.csv": [
        "dataset", "encoder", "backbone", "rho", "gate_method", "bin_id",
        "alpha_lo", "alpha_hi", "n_users", "alpha_mean", "text_win_rate",
        "ci_low", "ci_high",
    ],
    "stratified_gains.csv": [
        "dataset", "encoder", "backbone", "rho", "method_a", "method_b",
        "hist_bucket", "coherence_tercile", "n_users", "mean_a", "mean_b",
        "delta_ndcg10", "ci_low", "ci_high",
    ],
    "efficiency_profile.csv": [
        "dataset", "backbone", "method", "n_trainable_params", "n_fitted_scalars",
        "n_fit_configs", "fit_wallclock_s", "fit_device", "infer_device",
        "infer_ms_per_user_p50", "infer_ms_per_user_p95",
        "backbone_score_ms_per_user_p50", "overhead_pct", "peak_mem_mb",
    ],
    "generalization_gap.csv": [
        "dataset", "encoder", "backbone", "method", "val_ndcg10_full_avg",
        "test_ndcg10_full_avg", "optimism", "ci_low", "ci_high",
    ],
    "test_access_log.csv": [
        "utc_time", "config_sha256", "method", "dataset", "encoder",
        "backbone", "rho", "seed", "protocol", "rerun_reason",
    ],
}

PER_USER_SCORE_COLUMNS: list[str] = [
    "dataset", "split", "encoder", "backbone", "method", "protocol", "rho",
    "seed", "user_id", "n_hist", "pos_item_id", "rank_pos", "ndcg10",
    "hit10", "mrr10", "alpha_mean", "empty_history",
]


def validate_output_directory(output_dir: Path) -> list[str]:
    """Validate all Section 5.5 artefacts under output_dir; return list of error strings (empty = pass)."""
    errors: list[str] = []
    allowed_backbones = set(PLUG_IN_BACKBONES) | {"none"}
    allowed_encoders = set(ENCODERS) | {"none"}
    allowed_methods = set(ALLOWED_METHODS) | {"seraf_L05", "seraf_L2", "seraf_L4"}

    for fname, expected_cols in SCHEMAS.items():
        fpath = output_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing required file: {fname}")
            continue
        df = pd.read_csv(fpath, dtype=str, keep_default_na=False)
        if list(df.columns) != expected_cols:
            errors.append(f"{fname}: column mismatch. Got {list(df.columns)}, expected {expected_cols}")
            continue
        if len(df) == 0:
            errors.append(f"{fname}: file has 0 rows")
            continue

        if "dataset" in df.columns:
            bad = set(df["dataset"]) - set(DATASETS)
            if bad:
                errors.append(f"{fname}: invalid dataset values {bad}")
        if "encoder" in df.columns:
            bad = set(df["encoder"]) - allowed_encoders
            if bad:
                errors.append(f"{fname}: invalid encoder values {bad}")
        if "backbone" in df.columns:
            bad = set(df["backbone"]) - allowed_backbones
            if bad:
                errors.append(f"{fname}: invalid backbone values {bad}")
        if "method" in df.columns:
            bad = set(df["method"]) - allowed_methods
            if bad:
                errors.append(f"{fname}: invalid method values {bad}")
        if "protocol" in df.columns:
            bad = set(df["protocol"]) - set(PROTOCOLS)
            if bad:
                errors.append(f"{fname}: invalid protocol values {bad}")
        if "metric" in df.columns:
            bad = set(df["metric"]) - set(METRICS) - {"alpha_trend", "auc_textwin"}
            if bad:
                errors.append(f"{fname}: invalid metric values {bad}")
        if "rho" in df.columns:
            bad = set(df["rho"]) - set(RHO_STRS) - {"all"}
            if bad:
                errors.append(f"{fname}: invalid rho values {bad}")

    # Validate per_user_scores/*.csv.gz
    pu_dir = output_dir / "per_user_scores"
    if not pu_dir.is_dir():
        errors.append("Missing directory: per_user_scores/")
    else:
        gz_files = sorted(pu_dir.glob("*.csv.gz"))
        if not gz_files:
            errors.append("No .csv.gz files in per_user_scores/")
        for gz in gz_files:
            df = pd.read_csv(gz, dtype=str, keep_default_na=False, nrows=50)
            if list(df.columns) != PER_USER_SCORE_COLUMNS:
                errors.append(f"{gz.name}: column mismatch")

    # Validate JSON files
    for jname in ("resolved_hyperparams.json", "LOCK.json"):
        jpath = output_dir / jname
        if not jpath.is_file():
            errors.append(f"Missing required JSON: {jname}")
        else:
            try:
                json.loads(jpath.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"{jname}: invalid JSON ({exc})")

    return errors
