"""Two-stage Lock A and Lock B enforcement for SERAF Protocol v2 (Sections 5.4 & 7.2)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from seraf.lock import current_git_commit, file_sha256, utc_now_iso


def hash_code_tree(project_root: Path) -> str:
    """Deterministic combined SHA-256 of all seraf/ and scripts/ Python source files."""
    h = hashlib.sha256()
    for sub in ("seraf", "scripts", "tests"):
        d = project_root / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.py")):
            rel = str(p.relative_to(project_root)).replace("\\", "/")
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def write_lock_a(
    output_dir: Path,
    amendment_md_path: Path,
    project_root: Path,
    unit_check_summary: dict[str, Any],
) -> dict[str, Any]:
    """Write LOCK_A.json BEFORE any model or metric touches appliances / musical_instruments."""
    if not amendment_md_path.is_file():
        raise FileNotFoundError(f"Unmodified amendment file missing: {amendment_md_path}")
    # Ensure no early access to untouched categories
    for ds in ("appliances", "musical_instruments"):
        for sub in ("caches", "meta", "per_user_scores"):
            p = output_dir / sub / ds
            if p.exists():
                raise RuntimeError(f"Early access violation before Lock A: {p} already exists!")
            gz = output_dir / "per_user_scores" / f"{ds}_test.csv.gz"
            if gz.exists():
                raise RuntimeError(f"Early access violation before Lock A: {gz} already exists!")

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "amendment_file": amendment_md_path.name,
        "amendment_sha256": file_sha256(amendment_md_path),
        "code_tree_sha256": hash_code_tree(project_root),
        "cohort_builder_sha256": file_sha256(project_root / "seraf" / "v2_cohorts.py"),
        "v2_core_sha256": file_sha256(project_root / "seraf" / "v2_core.py"),
        "git_commit": current_git_commit(project_root),
        "locked_utc": utc_now_iso(),
        "dev_validation_unit_check": unit_check_summary,
    }
    (output_dir / "LOCK_A.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def verify_lock_a(output_dir: Path, amendment_md_path: Path | None = None) -> dict[str, Any]:
    """Verify LOCK_A.json exists (and amendment hash if provided)."""
    path = output_dir / "LOCK_A.json"
    if not path.is_file():
        raise RuntimeError(f"Refused: LOCK_A.json does not exist in {output_dir}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if amendment_md_path is not None and amendment_md_path.is_file():
        actual = file_sha256(amendment_md_path)
        if actual != data.get("amendment_sha256"):
            raise RuntimeError("LOCK_A.json amendment_sha256 mismatch!")
    return data


def write_lock_b(
    output_dir: Path,
    methods: list[str],
    project_root: Path,
) -> dict[str, Any]:
    """Section 5.4 step 5: Write LOCK_B.json hashing resolved_hyperparams_v2 + 4 required CSVs."""
    verify_lock_a(output_dir)
    required = {
        "resolved_hyperparams_v2_sha256": output_dir / "resolved_hyperparams_v2.json",
        "cohort_construction_log_sha256": output_dir / "cohort_construction_log.csv",
        "dataset_stats_sha256": output_dir / "dataset_stats.csv",
        "calibration_scales_sha256": output_dir / "calibration_scales.csv",
        "floors_sha256": output_dir / "floors.csv",
    }
    hashes: dict[str, str] = {}
    for key, fpath in required.items():
        if not fpath.is_file():
            raise FileNotFoundError(f"Cannot write LOCK_B.json: missing {fpath}")
        hashes[key] = file_sha256(fpath)

    payload = {
        "lock_a_sha256": file_sha256(output_dir / "LOCK_A.json"),
        **hashes,
        "git_commit": current_git_commit(project_root),
        "locked_utc": utc_now_iso(),
        "methods": sorted(set(methods)),
    }
    (output_dir / "LOCK_B.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def verify_lock_b(output_dir: Path) -> dict[str, Any]:
    """Verify LOCK_B.json exists and every one of the 5 hashed files matches byte-for-byte."""
    path = output_dir / "LOCK_B.json"
    if not path.is_file():
        raise RuntimeError(f"Test scoring refused: {path} does not exist.")
    data = json.loads(path.read_text(encoding="utf-8"))
    checks = {
        "resolved_hyperparams_v2_sha256": output_dir / "resolved_hyperparams_v2.json",
        "cohort_construction_log_sha256": output_dir / "cohort_construction_log.csv",
        "dataset_stats_sha256": output_dir / "dataset_stats.csv",
        "calibration_scales_sha256": output_dir / "calibration_scales.csv",
        "floors_sha256": output_dir / "floors.csv",
    }
    for key, fpath in checks.items():
        if not fpath.is_file():
            raise RuntimeError(f"Test scoring refused: missing {fpath}")
        actual = file_sha256(fpath)
        if actual != data.get(key):
            raise RuntimeError(f"Test scoring refused: stale LOCK_B hash for {fpath.name}")
    return data
