#!/usr/bin/env python3
"""Strict schema, controlled-vocabulary, and protocol-integrity validator for SERAF v2 (Section 7)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.constants import ALLOWED_METHODS, ENCODERS, METRICS, PLUG_IN_BACKBONES, PROTOCOLS, RHO_STRS
from seraf.schema import PER_USER_SCORE_COLUMNS, SCHEMAS
from seraf.v2_core import DEV_DATASETS, NEW_CONFIRMATORY_DATASETS, V2_METHOD_FAMILIES

V2_ALLOWED_DATASETS = set(DEV_DATASETS) | set(NEW_CONFIRMATORY_DATASETS) | {"pooled_new"}
V2_ALLOWED_METHODS = set(V2_METHOD_FAMILIES.keys())

V2_REL_EXTRA_COLS = [
    "tau_T", "tau_C", "x_g", "sigma_tilde_T", "sigma_tilde_C",
    "alpha_seraf2_u", "alpha_density_static", "alpha_count_gate_g",
]

V2_NEW_SCHEMAS: dict[str, list[str]] = {
    "cohort_construction_log.csv": [
        "category", "K", "n_users_after_core", "n_train_users", "n_val_users",
        "n_test_users", "n_pool_items", "n_interactions", "density_pct",
        "median_hist", "meets_targets", "cap_binding", "selected",
    ],
    "calibration_scales.csv": [
        "dataset", "rho", "seed", "tower", "sigma0", "n_val_users", "study", "data_role",
    ],
    "floors.csv": [
        "dataset", "rho", "seed", "c0", "kappa0", "tau_T", "tau_C",
        "n_interactions", "n_pool_items", "dbar", "x_g", "study", "data_role",
    ],
    "hist1_split_diagnostics.csv": [
        "dataset", "rho", "seed", "backbone", "pi_C_zero", "n_users",
        "alpha_v1", "alpha_v2", "ndcg10_v1_formula", "ndcg10_v2",
        "delta", "ci_low", "ci_high", "study", "data_role",
    ],
}


def validate_v2_output_directory(v2_dir: Path) -> list[str]:
    """Validate every Section 7.1 & 7.2 artefact under outputs/seraf_v2/."""
    errors: list[str] = []
    allowed_datasets = set(V2_ALLOWED_DATASETS)
    allowed_backbones = set(PLUG_IN_BACKBONES) | {"none"}
    allowed_encoders = set(ENCODERS) | {"none"}
    allowed_methods = set(ALLOWED_METHODS) | set(V2_ALLOWED_METHODS) | {"seraf_L05", "seraf_L2", "seraf_L4"}
    allowed_studies = {"v2"}
    allowed_roles = {"development", "confirmatory"}

    # 1. All extended v1 schemas (append study, data_role; reliability_per_user has 8 extra cols first)
    for fname, base_cols in SCHEMAS.items():
        fpath = v2_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing required v2 file: {fname}")
            continue
        expected_cols = (
            base_cols + V2_REL_EXTRA_COLS + ["study", "data_role"]
            if fname == "reliability_per_user.csv.gz"
            else base_cols + ["study", "data_role"]
        )
        nrows = 5000 if fname.endswith(".gz") else None
        df = pd.read_csv(fpath, dtype=str, keep_default_na=False, nrows=nrows)
        if list(df.columns) != expected_cols:
            errors.append(f"{fname}: column mismatch. Got {list(df.columns)}, expected {expected_cols}")
            continue
        if len(df) == 0:
            errors.append(f"{fname}: 0 rows")
            continue

        if "dataset" in df.columns:
            bad = set(df["dataset"]) - allowed_datasets
            if bad:
                errors.append(f"{fname}: invalid dataset values {bad}")
        if "encoder" in df.columns:
            bad = set(df["encoder"]) - allowed_encoders
            if bad:
                errors.append(f"{fname}: invalid encoder values {bad}")
            # Encoder guard check: no blair on untouched confirmatory categories
            if "dataset" in df.columns:
                blair_new = df[
                    df["dataset"].isin(["appliances", "musical_instruments", "pooled_new"])
                    & (df["encoder"] == "blair")
                ]
                if not blair_new.empty:
                    errors.append(f"{fname}: FORBIDDEN blair encoder found on untouched categories!")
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
        if set(df["study"]) - allowed_studies:
            errors.append(f"{fname}: invalid study values {set(df['study'])}")
        if set(df["data_role"]) - allowed_roles:
            errors.append(f"{fname}: invalid data_role values {set(df['data_role'])}")

    # 2. All new v2 CSV schemas (Section 7.2)
    for fname, expected_cols in V2_NEW_SCHEMAS.items():
        fpath = v2_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing required v2 new file: {fname}")
            continue
        df = pd.read_csv(fpath, dtype=str, keep_default_na=False)
        if list(df.columns) != expected_cols:
            errors.append(f"{fname}: column mismatch. Got {list(df.columns)}, expected {expected_cols}")
            continue
        if len(df) == 0:
            errors.append(f"{fname}: 0 rows")

    # 3. Validate per_user_scores/*.csv.gz
    pu_dir = v2_dir / "per_user_scores"
    if not pu_dir.is_dir():
        errors.append("Missing directory: per_user_scores/")
    else:
        gz_files = sorted(pu_dir.glob("*.csv.gz"))
        if len(gz_files) != 8:
            errors.append(f"Expected 8 per_user_scores/*.csv.gz files (4 datasets x 2 splits), found {len(gz_files)}")
        expected_pu = PER_USER_SCORE_COLUMNS + ["study", "data_role"]
        for gz in gz_files:
            df = pd.read_csv(gz, dtype=str, keep_default_na=False, nrows=50)
            if list(df.columns) != expected_pu:
                errors.append(f"{gz.name}: column mismatch")

    # 4. Validate JSON locks & verdicts
    for jname in ("LOCK_A.json", "LOCK_B.json", "resolved_hyperparams_v2.json", "claims_map_verdict.json"):
        jpath = v2_dir / jname
        if not jpath.is_file():
            errors.append(f"Missing required JSON: {jname}")
        else:
            try:
                json.loads(jpath.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"{jname}: invalid JSON ({exc})")

    # 5. Verify F1-v2 has exactly 5 confirmatory tests on pooled_new
    hs_path = v2_dir / "holm_significance.csv"
    if hs_path.is_file():
        hs = pd.read_csv(hs_path, dtype=str, keep_default_na=False)
        f1 = hs[hs["family_id"] == "F1-v2"]
        if len(f1) != 5:
            errors.append(f"holm_significance.csv: F1-v2 must have 5 tests, found {len(f1)}")
        elif set(f1["dataset"]) != {"pooled_new"} or set(f1["data_role"]) != {"confirmatory"}:
            errors.append("holm_significance.csv: F1-v2 must be pooled_new + confirmatory only")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate SERAF v2 output directory schemas")
    parser.add_argument("--v2-dir", type=Path, default=Path("outputs/seraf_v2"))
    args = parser.parse_args()

    errs = validate_v2_output_directory(args.v2_dir)
    if errs:
        print(f"V2 SCHEMA VALIDATION FAILED ({len(errs)} issues):")
        for e in errs:
            print(f"  - {e}")
        sys.exit(1)
    print(f"V2 SCHEMA VALIDATION PASSED: all required artefacts in {args.v2_dir} match Section 7 specs.")


if __name__ == "__main__":
    main()
