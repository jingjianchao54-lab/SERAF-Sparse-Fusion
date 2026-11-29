"""Test-lock enforcement and test access audit logging (Section 5.3 & 5.5)."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TEST_ACCESS_COLUMNS = [
    "utc_time",
    "config_sha256",
    "method",
    "dataset",
    "encoder",
    "backbone",
    "rho",
    "seed",
    "protocol",
    "rerun_reason",
]


def file_sha256(path: Path) -> str:
    """Return hex SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_commit(repo_dir: Path | None = None) -> str:
    """Return short git commit hash or 'nogit' if not inside a git repository."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_dir) if repo_dir else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "nogit"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_lock(
    output_dir: Path,
    methods: list[str],
    repo_dir: Path | None = None,
) -> dict[str, Any]:
    """Create LOCK.json from resolved_hyperparams.json."""
    resolved_path = output_dir / "resolved_hyperparams.json"
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Cannot lock without {resolved_path}")
    payload = {
        "resolved_hyperparams_sha256": file_sha256(resolved_path),
        "git_commit": current_git_commit(repo_dir),
        "locked_utc": utc_now_iso(),
        "methods": sorted(set(methods)),
    }
    lock_path = output_dir / "LOCK.json"
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def verify_lock(output_dir: Path) -> dict[str, Any]:
    """Verify LOCK.json exists and matches resolved_hyperparams.json SHA-256.

    Raises RuntimeError on any mismatch or missing file.
    """
    lock_path = output_dir / "LOCK.json"
    resolved_path = output_dir / "resolved_hyperparams.json"
    if not lock_path.is_file():
        raise RuntimeError(f"Test scoring refused: {lock_path} does not exist.")
    if not resolved_path.is_file():
        raise RuntimeError(f"Test scoring refused: {resolved_path} does not exist.")
    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    actual_sha = file_sha256(resolved_path)
    expected_sha = str(lock_data.get("resolved_hyperparams_sha256", ""))
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Test scoring refused: stale LOCK.json hash ({expected_sha[:12]} != {actual_sha[:12]})."
        )
    return lock_data


def record_test_access(
    output_dir: Path,
    config_sha256: str,
    method: str,
    dataset: str,
    encoder: str,
    backbone: str,
    rho: int | str,
    seed: int,
    protocol: str,
    rerun_reason: str = "",
) -> None:
    """Append one row to test_access_log.csv, refusing duplicate cells unless rerun_reason is set."""
    log_path = output_dir / "test_access_log.csv"
    existing_keys: set[tuple[str, ...]] = set()
    if log_path.is_file():
        with log_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                existing_keys.add(
                    (
                        row["config_sha256"],
                        row["method"],
                        row["dataset"],
                        row["encoder"],
                        row["backbone"],
                        str(row["rho"]),
                        str(row["seed"]),
                        row["protocol"],
                    )
                )
    key = (
        config_sha256,
        method,
        dataset,
        encoder,
        backbone,
        str(rho),
        str(seed),
        protocol,
    )
    if key in existing_keys and not rerun_reason.strip():
        raise RuntimeError(
            f"Refused duplicate test scoring for cell {key}; pass --rerun-reason to log a deviation."
        )

    write_header = not log_path.is_file() or log_path.stat().st_size == 0
    with log_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TEST_ACCESS_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "utc_time": utc_now_iso(),
                "config_sha256": config_sha256,
                "method": method,
                "dataset": dataset,
                "encoder": encoder,
                "backbone": backbone,
                "rho": str(rho),
                "seed": str(seed),
                "protocol": protocol,
                "rerun_reason": rerun_reason.strip(),
            }
        )
