#!/usr/bin/env python3
"""Verify byte-for-byte SHA-256 hashes recorded in LOCK.json, LOCK_A.json, and LOCK_B.json."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parent
    s1 = root / "results" / "study1_v1"
    s2 = root / "results" / "study2_v2"
    failures: list[str] = []

    def check(label: str, path: Path, expected: str) -> None:
        actual = sha256_file(path)
        ok = actual == expected
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {label}: {actual[:16]}... (expected {expected[:16]}...)")
        if not ok:
            failures.append(f"{label}: actual={actual} expected={expected}")

    print("=== Study 1: LOCK.json ===")
    lock1 = json.loads((s1 / "LOCK.json").read_text(encoding="utf-8"))
    check("study1/resolved_hyperparams.json", s1 / "resolved_hyperparams.json", lock1["resolved_hyperparams_sha256"])

    print("=== Study 2: LOCK_A.json ===")
    lock_a = json.loads((s2 / "LOCK_A.json").read_text(encoding="utf-8"))
    check("protocol/SERAF_Protocol_v2_amendment.md", root / "protocol" / "SERAF_Protocol_v2_amendment.md", lock_a["amendment_sha256"])
    check("seraf/v2_core.py", root / "seraf" / "v2_core.py", lock_a["v2_core_sha256"])
    check("seraf/v2_cohorts.py", root / "seraf" / "v2_cohorts.py", lock_a["cohort_builder_sha256"])

    print("=== Study 2: LOCK_B.json ===")
    lock_b = json.loads((s2 / "LOCK_B.json").read_text(encoding="utf-8"))
    check("study2/LOCK_A.json", s2 / "LOCK_A.json", lock_b["lock_a_sha256"])
    for key, fname in (
        ("resolved_hyperparams_v2_sha256", "resolved_hyperparams_v2.json"),
        ("cohort_construction_log_sha256", "cohort_construction_log.csv"),
        ("dataset_stats_sha256", "dataset_stats.csv"),
        ("calibration_scales_sha256", "calibration_scales.csv"),
        ("floors_sha256", "floors.csv"),
    ):
        check(f"study2/{fname}", s2 / fname, lock_b[key])

    if failures:
        print(f"\nVERIFICATION FAILED ({len(failures)} mismatches).")
        sys.exit(1)
    print("\nALL 10 LOCKED SHA-256 CHECKS PASSED BYTE-FOR-BYTE!")


if __name__ == "__main__":
    main()
