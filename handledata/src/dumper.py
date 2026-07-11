# -*- coding: utf-8 -*-
"""
Qlib binary data dumper.

Wraps scripts/dump_bin.py to convert normalized CSV files into Qlib's
binary data format.

Reference:
  scripts/dump_bin.py : DumpDataAll, DumpDataUpdate
"""

import sys
from pathlib import Path
from loguru import logger

# Ensure the project root is on sys.path so we can import scripts.dump_bin
_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from scripts.dump_bin import DumpDataAll, DumpDataUpdate  # type: ignore

from .config_loader import PipelineConfig


class QlibDumper:
    """
    Converts normalized CSV files to Qlib binary format.

    - dump_initial(): Full rebuild — creates calendars, instruments, and all .bin files.
    - dump_incremental(): Append new dates to existing binary files.
    """

    def __init__(self, config: PipelineConfig):
        self._cfg = config
        self._norm_dir = config.normalized_dir
        self._qlib_dir = config.qlib_dir

    def dump_initial(self) -> None:
        """
        Full binary dump from scratch.

        Creates:
          {qlib_dir}/calendars/{freq}.txt
          {qlib_dir}/instruments/all.txt
          {qlib_dir}/features/{symbol}/*.day.bin
        """
        logger.info(f"Full dump: {self._norm_dir} → {self._qlib_dir}")

        if not self._norm_dir.exists() or not list(self._norm_dir.glob("*.csv")):
            logger.error(f"No normalized CSV files found in {self._norm_dir}")
            return

        dump = DumpDataAll(
            data_path=str(self._norm_dir),
            qlib_dir=str(self._qlib_dir),
            freq=self._cfg.dump.freq,
            max_workers=self._cfg.dump.max_workers,
            date_field_name=self._cfg.dump.date_field_name,
            symbol_field_name=self._cfg.dump.symbol_field_name,
            include_fields=",".join(self._cfg.dump.include_fields),
            exclude_fields=",".join(self._cfg.dump.exclude_fields),
            file_suffix=self._cfg.dump.file_suffix,
        )
        dump.dump()
        logger.info("Full dump complete.")

    def dump_incremental(self) -> None:
        """
        Incremental binary dump — appends new dates only.

        Requires existing qlib binary data from a prior initial dump.
        Updates calendars and instruments for new dates and stocks.
        """
        logger.info(f"Incremental dump: {self._norm_dir} → {self._qlib_dir}")

        if not self._norm_dir.exists() or not list(self._norm_dir.glob("*.csv")):
            logger.error(f"No normalized CSV files found in {self._norm_dir}")
            return

        # Verify that existing binary data is present
        calendars_path = self._qlib_dir / "calendars" / f"{self._cfg.dump.freq}.txt"
        if not calendars_path.exists():
            logger.error(
                f"Calendar file not found: {calendars_path}\n"
                "Run dump_initial() first before incremental updates."
            )
            return

        dump = DumpDataUpdate(
            data_path=str(self._norm_dir),
            qlib_dir=str(self._qlib_dir),
            freq=self._cfg.dump.freq,
            max_workers=self._cfg.dump.max_workers,
            date_field_name=self._cfg.dump.date_field_name,
            symbol_field_name=self._cfg.dump.symbol_field_name,
            include_fields=",".join(self._cfg.dump.include_fields),
            exclude_fields=",".join(self._cfg.dump.exclude_fields),
            file_suffix=self._cfg.dump.file_suffix,
        )
        dump.dump()
        logger.info("Incremental dump complete.")
