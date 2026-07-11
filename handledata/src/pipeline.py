# -*- coding: utf-8 -*-
"""
Top-level pipeline orchestrator for the A-share data processing pipeline.

Two modes:
  - initial:     Download all history → normalize all → dump all.
  - incremental: Download since last date → normalize+align new → dump update.

Usage:
    from src.pipeline import Pipeline
    pipeline = Pipeline("config/config.yaml")
    pipeline.run()
"""

import sys
import sqlite3
from pathlib import Path
from typing import List
from datetime import datetime, timedelta
from loguru import logger

from .config_loader import load_config, PipelineConfig
from .downloader import TushareDownloader
from .normalizer import QlibNormalizer
from .dumper import QlibDumper
from .code_utils import tushare_to_qlib_code, qlib_code_to_fname


class Pipeline:
    """
    Full data processing pipeline orchestrator.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.
    """

    def __init__(self, config_path: str):
        self._cfg = load_config(config_path)
        self._setup_logging()
        self._downloader = TushareDownloader(self._cfg)
        self._normalizer = QlibNormalizer(self._cfg)
        self._dumper = QlibDumper(self._cfg)

    def _setup_logging(self) -> None:
        """Configure loguru logger based on config."""
        logger.remove()
        logger.add(
            sys.stderr,
            level=self._cfg.log_level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                   "<level>{level: <7}</level> | "
                   "<level>{message}</level>",
            colorize=True,
        )

    # ==================================================================
    # SQLite helpers
    # ==================================================================

    def _get_sqlite_connection(self) -> sqlite3.Connection:
        """Get a connection to the SQLite database, creating parent dirs if needed."""
        db_path = Path(self._cfg.sqlite.db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _read_selected_stocks_from_sqlite(self) -> List[str]:
        """
        Read stock codes from the '股票自选已选' table in SQLite.

        Returns:
            List of Tushare-style codes like ['000001.SZ', '600000.SH', ...].

        Raises:
            RuntimeError: If the table is empty or doesn't exist.
        """
        table = self._cfg.sqlite.table_stock_selected
        db_path = self._cfg.sqlite.db_path
        logger.info(f"Reading selected stock codes from SQLite table '{table}' ...")

        conn = self._get_sqlite_connection()
        try:
            cursor = conn.execute(f"SELECT ts_code FROM [{table}]")
            rows = cursor.fetchall()
        except sqlite3.OperationalError as e:
            raise RuntimeError(
                f"Failed to read from table '{table}' in {db_path}: {e}\n"
                f"Please ensure the table exists and contains stock codes.\n"
                f"Run 'init_stockcode' mode first to populate stock basic info."
            )
        finally:
            conn.close()

        if not rows:
            raise RuntimeError(
                f"Table '{table}' is empty. "
                f"Please populate it with stock codes before running this mode."
            )

        codes = sorted([row[0] for row in rows])
        logger.info(f"Got {len(codes)} stocks from '{table}'.")
        return codes

    # ==================================================================
    # Init stock code mode
    # ==================================================================

    def run_init_stockcode(self) -> None:
        """
        Download full A-share stock basic info from Tushare and save to SQLite.

        Creates or replaces the '股票基本资料' table in the configured SQLite database.
        """
        logger.info("=" * 60)
        logger.info("INIT STOCKCODE STARTED")
        logger.info("=" * 60)

        table = self._cfg.sqlite.table_stock_basic
        db_path = self._cfg.sqlite.db_path

        # 1. Fetch full stock basic info from Tushare
        df = self._downloader.fetch_stock_basic_full()
        logger.info(f"Fetched {len(df)} stocks from Tushare stock_basic.")

        # 2. Save to SQLite (replace existing table)
        conn = self._get_sqlite_connection()
        try:
            conn.execute(f"DROP TABLE IF EXISTS [{table}]")
            df.to_sql(table, conn, index=False, if_exists="replace")
            conn.commit()
            logger.info(f"Saved {len(df)} stocks to table '{table}' in {db_path}.")
        except Exception as e:
            conn.rollback()
            raise RuntimeError(f"Failed to save stock basic info to SQLite: {e}")
        finally:
            conn.close()

        logger.info("=" * 60)
        logger.info("INIT STOCKCODE COMPLETE")
        logger.info("=" * 60)

    # ==================================================================
    # Initial mode
    # ==================================================================

    def run_initial(self) -> None:
        """Full pipeline: download → normalize → dump."""
        logger.info("=" * 60)
        logger.info("INITIAL PIPELINE STARTED")
        logger.info("=" * 60)

        # 1. Get stock list from SQLite
        stock_codes = self._read_selected_stocks_from_sqlite()
        logger.info(f"Total stocks to download: {len(stock_codes)}")

        # 2. Download all history
        start = self._cfg.start_date or "2000-01-01"
        end = self._cfg.end_date or datetime.now().strftime("%Y-%m-%d")
        logger.info(f"Downloading {start} → {end} ...")

        raw_data = self._downloader.download_all(stock_codes, start, end)
        self._downloader.save_raw_csvs(raw_data)
        logger.info(f"Raw data saved: {len(raw_data)} stocks in {self._cfg.raw_dir}")

        # 3. Normalize all
        self._normalizer.normalize_all()

        # 4. Dump to Qlib binary
        self._dumper.dump_initial()

        logger.info("=" * 60)
        logger.info("INITIAL PIPELINE COMPLETE")
        logger.info("=" * 60)

    # ==================================================================
    # Incremental mode
    # ==================================================================

    def run_incremental(self) -> None:
        """
        Incremental pipeline with smart new-stock detection.

        Flow:
        1. Read all selected stocks from SQLite.
        2. Separate into NEW stocks (no raw CSV) and EXISTING stocks.
        3. NEW stocks: download FULL history from config date_range.start.
        4. EXISTING stocks: download only incremental window (last_date-5 → today).
        5. Normalize only the stocks that received new raw data.
        6. Dump incremental binary update.
        """
        logger.info("=" * 60)
        logger.info("INCREMENTAL PIPELINE STARTED")
        logger.info("=" * 60)

        # 1. Get all selected stock codes from SQLite
        all_stock_codes = self._read_selected_stocks_from_sqlite()

        # 2. Separate new stocks (no raw CSV) from existing ones
        new_stocks: List[str] = []
        existing_stocks: List[str] = []
        for ts_code in all_stock_codes:
            qlib_code = tushare_to_qlib_code(ts_code)
            fname = qlib_code_to_fname(qlib_code)
            fp = self._cfg.raw_dir / f"{fname}.csv"
            if fp.exists():
                existing_stocks.append(ts_code)
            else:
                new_stocks.append(ts_code)

        logger.info(
            f"Stock breakdown: {len(existing_stocks)} existing, "
            f"{len(new_stocks)} new"
        )

        # Track which Qlib symbols received new raw data (for targeted normalize)
        updated_symbols: set = set()

        # ------------------------------------------------------------------
        # 3. Phase A: New stocks — download FULL history
        # ------------------------------------------------------------------
        if new_stocks:
            logger.info(f"Phase A: {len(new_stocks)} new stock(s) — downloading full history")
            full_start = self._cfg.start_date or "2010-01-01"
            full_end = datetime.now().strftime("%Y-%m-%d")
            logger.info(f"  Full range: {full_start} → {full_end}")

            new_raw = self._downloader.download_all(new_stocks, full_start, full_end)
            if new_raw:
                self._downloader.save_raw_csvs(new_raw)
                updated_symbols.update(new_raw.keys())
                logger.info(f"  Saved {len(new_raw)} new stock raw CSV(s).")
            else:
                logger.warning("  No data returned for new stocks.")

        # ------------------------------------------------------------------
        # 4. Phase B: Existing stocks — download INCREMENTAL window
        # ------------------------------------------------------------------
        last_date = self._downloader.get_last_date_in_raw()
        if last_date is None:
            if not new_stocks:
                logger.warning("No raw data at all. Switching to initial mode.")
                self.run_initial()
                return
            # Only new stocks were processed — skip incremental phase
            logger.info("Only new stocks present; skipping incremental window download.")
        else:
            start_date = (
                datetime.strptime(last_date, "%Y-%m-%d") - timedelta(days=5)
            ).strftime("%Y-%m-%d")
            end_date = datetime.now().strftime("%Y-%m-%d")

            if start_date < end_date and existing_stocks:
                logger.info(
                    f"Phase B: {len(existing_stocks)} existing stock(s) — "
                    f"incremental window {start_date} → {end_date}"
                )
                inc_raw = self._downloader.download_all(existing_stocks, start_date, end_date)
                if inc_raw:
                    self._downloader.merge_incremental_raw(inc_raw)
                    updated_symbols.update(inc_raw.keys())
                    logger.info(f"  Merged incremental data for {len(inc_raw)} stock(s).")
                else:
                    logger.info("  No new market data for existing stocks.")
            else:
                logger.info(
                    f"Data is already up to date (last_date={last_date}, "
                    f"start_date={start_date}, end_date={end_date})."
                )

        if not updated_symbols:
            logger.info("No stock received new data. Pipeline complete.")
            return

        # ------------------------------------------------------------------
        # 5. Normalize: only process stocks that received new raw data
        # ------------------------------------------------------------------
        logger.info(f"Normalizing {len(updated_symbols)} updated stock(s) ...")
        norm_new: dict = {}
        for qlib_sym in updated_symbols:
            fname = qlib_code_to_fname(qlib_sym)
            fp = self._cfg.raw_dir / f"{fname}.csv"
            if not fp.exists():
                logger.warning(f"Raw file missing for {qlib_sym}, skipping.")
                continue
            try:
                result = self._normalizer.normalize_single_incremental(fp)
                if result is not None and not result.empty:
                    norm_new[qlib_sym] = result
            except Exception as e:
                logger.error(f"Normalize failed for {fp.name}: {e}")

        if norm_new:
            self._normalizer.merge_incremental_normalized(norm_new)
            logger.info(f"Normalized data merged for {len(norm_new)} stock(s).")
        else:
            logger.info("No new data to normalize (all stocks already up to date).")
            return

        # ------------------------------------------------------------------
        # 6. Dump incremental binary
        # ------------------------------------------------------------------
        self._dumper.dump_incremental()

        logger.info("=" * 60)
        logger.info("INCREMENTAL PIPELINE COMPLETE")
        logger.info("=" * 60)

    # ==================================================================
    # Stage-only modes
    # ==================================================================

    def run_download(self) -> None:
        """Download only: fetch raw data from Tushare and save CSV files."""
        stock_codes = self._read_selected_stocks_from_sqlite()
        logger.info(f"Total stocks: {len(stock_codes)}")

        start = self._cfg.start_date or "2000-01-01"
        end = self._cfg.end_date or datetime.now().strftime("%Y-%m-%d")
        logger.info(f"Downloading {start} → {end} ...")

        raw_data = self._downloader.download_all(stock_codes, start, end)
        self._downloader.save_raw_csvs(raw_data)
        logger.info(f"Download complete: {len(raw_data)} stocks in {self._cfg.raw_dir}")

    def run_normalize(self) -> None:
        """Normalize only: convert raw CSV to Qlib-format CSV."""
        if self._cfg.mode == "incremental":
            raw_files = list(self._cfg.raw_dir.glob("*.csv"))
            norm_new: dict = {}
            for fp in raw_files:
                result = self._normalizer.normalize_single_incremental(fp)
                if result is not None and not result.empty:
                    norm_new[result["symbol"].iloc[0]] = result
            if norm_new:
                self._normalizer.merge_incremental_normalized(norm_new)
                logger.info(f"Incremental normalized: {len(norm_new)} stocks.")
            else:
                logger.info("No new data to normalize.")
        else:
            self._normalizer.normalize_all()

    def run_dump(self) -> None:
        """Dump only: convert normalized CSV to Qlib binary format."""
        # Detect incremental by checking if binary data already exists
        calendars_path = self._cfg.qlib_dir / "calendars" / f"{self._cfg.dump.freq}.txt"
        # Use original mode from config to decide
        logger.info(f"Dumping data to {self._cfg.qlib_dir} ...")
        self._dumper.dump_initial()

    # ==================================================================
    # Dispatch
    # ==================================================================

    def run(self) -> None:
        """Dispatch based on the configured mode in config.yaml."""
        mode = self._cfg.mode
        logger.info(f"Running in '{mode}' mode")

        if mode == "init_stockcode":
            self.run_init_stockcode()
        elif mode == "initial":
            self.run_initial()
        elif mode == "incremental":
            self.run_incremental()
        elif mode == "download":
            self.run_download()
        elif mode == "normalize":
            self.run_normalize()
        elif mode == "dump":
            self.run_dump()
        else:
            raise ValueError(f"Unknown mode '{mode}'.")
