#!/usr/bin/env python3
"""Entry point wrapper for the LoanTap credit-risk pipeline."""

from pathlib import Path
import sys

src_dir = Path(__file__).resolve().parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from loantap_pipeline.main import main

if __name__ == "__main__":
    main()
