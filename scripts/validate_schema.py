#!/usr/bin/env python3
"""Validate all Section 5.5 SERAF output artefacts against schema & controlled vocabulary."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.schema import validate_output_directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate SERAF v1 output schemas")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/seraf_v1"))
    args = parser.parse_args()
    errors = validate_output_directory(args.output_dir)
    if errors:
        print("SCHEMA VALIDATION FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print(f"SCHEMA VALIDATION PASSED: all Section 5.5 artefacts in {args.output_dir} are valid.")


if __name__ == "__main__":
    main()
