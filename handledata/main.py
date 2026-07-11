#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
A-Share Stock Data Processing Pipeline for Qlib.

Downloads A-share daily data from Tushare, normalizes it to Qlib format,
and converts to Qlib binary format for machine learning workflows.

Usage:
    python main.py

All operation mode selection is done in config/config.yaml:
    mode: "init_stockcode"  ← Initialize stock codes: download A-share basic info → SQLite
    mode: "initial"         ← Full pipeline (download → normalize → dump)
    mode: "incremental"     ← Incremental update (download new → align → dump)
    mode: "download"        ← Download only (raw CSV from Tushare)
    mode: "normalize"       ← Normalize only (raw CSV → Qlib-format CSV)
    mode: "dump"            ← Dump only (normalized CSV → Qlib binary)

Requirements:
    pip install tushare pyyaml
"""

import os
import sys
from pathlib import Path

# ============================================================
# Tushare API Token — set explicitly before loading config
# ============================================================
_TUSHARE_TOKEN = "1a628c7ae42838a6d749db6e691aa372c38e104bec0b0676249458c4"
os.environ.setdefault("TUSHARE_TOKEN", _TUSHARE_TOKEN)

# Ensure the project root is importable (for scripts.dump_bin)
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# Make the handledata/src directory importable
_handledata_root = Path(__file__).resolve().parent
if str(_handledata_root) not in sys.path:
    sys.path.insert(0, str(_handledata_root))

from src.pipeline import Pipeline


def main():
    """Run the pipeline — all settings from config/config.yaml."""
    pipeline = Pipeline("config/config.yaml")
    pipeline.run()


if __name__ == "__main__":
    main()
