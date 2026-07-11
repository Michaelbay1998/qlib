# -*- coding: utf-8 -*-
"""
Qlib data normalizer for Tushare A-share daily data.

Converts raw Tushare CSV (qfq prices + adj_factor) into Qlib-compatible
format where:
  - close on the first trading day = 1.0
  - adjclose = actual historical closing price
  - factor  = close / adjclose (constant = 1 / first_adjclose)
  - volume is scaled inversely to maintain VWAP consistency

Normalization follows the two-stage pipeline from Qlib's YahooNormalize1d:
  1. adjusted_price()  - factor = adjclose/close, prices *= factor, vol /= factor
  2. _manual_adj_data() - prices /= first_close, vol *= first_close

For incremental updates, follows YahooNormalize1dExtend:
  - Scale-align new data to existing data at the overlapping date.

Reference:
  scripts/data_collector/yahoo/collector.py : YahooNormalize1d, YahooNormalize1dExtend
  handledata.py : save_for_qlib
"""

import gc
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
from loguru import logger
from tqdm import tqdm

from .config_loader import PipelineConfig
from .code_utils import fname_to_qlib_code


class QlibNormalizer:
    """Converts raw Tushare CSV → Qlib-normalized CSV."""

    # Column names in the raw Tushare CSV
    RAW_COLS = [
        "ts_code", "trade_date", "open", "high", "low", "close",
        "vol", "amount", "adj_factor", "vwap", "pct_chg", "adjclose",
    ]

    # Output Qlib column order (matches dump_bin expectations)
    QLIB_COLS = [
        "symbol", "date", "open", "high", "low", "close",
        "adjclose", "factor", "volume", "amount", "vwap", "change",
    ]

    # Price columns (scaled by factor and first_close)
    PRICE_COLS = ["open", "high", "low", "close", "vwap"]

    # Columns to scale during incremental alignment
    SCALE_COLS = ["open", "high", "low", "close", "vwap", "amount", "factor", "volume"]

    def __init__(self, config: PipelineConfig):
        self._cfg = config
        self._raw_dir = config.raw_dir
        self._norm_dir = config.normalized_dir
        self._norm_dir.mkdir(parents=True, exist_ok=True)

    # ==================================================================
    # Per-stock normalization (initial mode)
    # ==================================================================

    def normalize_single(self, file_path: Path) -> Optional[pd.DataFrame]:
        """
        Normalize a single raw CSV file to Qlib format.

        Normalization steps:
        1. Read, deduplicate, sort raw CSV.
        2. adjusted_price: factor = adjclose/close, prices *= factor, vol /= factor.
        3. _manual_adj_data: prices /= first_close, vol *= first_close.
           adjclose stays as actual price, factor /= first_close.
        4. Reorder/Rename to Qlib output format.

        Returns:
            DataFrame with QLIB_COLS, or None on failure/skip.
        """
        try:
            df = pd.read_csv(file_path, low_memory=False)
        except Exception as e:
            logger.error(f"Failed to read {file_path.name}: {e}")
            return None

        if df.empty:
            return None

        # --- Pre-processing ---
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.drop_duplicates("trade_date", keep="first")
        df = df.sort_values("trade_date").reset_index(drop=True)

        symbol = fname_to_qlib_code(file_path.stem)

        # --- Step 1: adjusted_price ---
        # For Tushare qfq: close is already forward-adjusted.
        # adjclose = close * adj_factor gives the actual historical close.
        # factor = adjclose / close = adj_factor (ratio to restore actual price)
        df["factor"] = (df["adjclose"] / df["close"]).ffill()

        # Adjust OHLCV with the factor
        for col in self.PRICE_COLS:
            if col in df.columns:
                df[col] = df[col] * df["factor"]
        df["vol"] = df["vol"] / df["factor"]

        # --- Step 2: _manual_adj_data ---
        # Normalize all prices so first trading day's close = 1.0
        valid_mask = df["close"].notna() & (df["close"] > 0)
        if not valid_mask.any():
            logger.warning(f"{symbol}: no valid close values, skipping")
            return None

        first_idx = valid_mask.idxmax()
        first_close = df.loc[first_idx, "close"]

        # Scale all price columns
        for col in self.PRICE_COLS:
            if col in df.columns:
                df[col] = df[col] / first_close

        # Scale volume inversely
        df["vol"] = df["vol"] * first_close

        # Scale amount (maintains ratio consistency)
        if "amount" in df.columns:
            df["amount"] = df["amount"] / first_close

        # Scale factor (becomes 1/first_adjclose constant)
        # After step 1, factor = adjclose/close = adj_factor.
        # After step 2, close /= first_close, so factor /= first_close.
        df["factor"] = df["factor"] / first_close

        # --- Step 3: Build Qlib-format output ---
        df_out = pd.DataFrame()
        df_out["symbol"] = symbol
        df_out["date"] = df["trade_date"].dt.strftime("%Y-%m-%d")
        df_out["open"] = df["open"].round(6)
        df_out["high"] = df["high"].round(6)
        df_out["low"] = df["low"].round(6)
        df_out["close"] = df["close"].round(6)
        df_out["adjclose"] = df["adjclose"].round(2)  # actual price, not scaled
        df_out["factor"] = df["factor"].round(6)
        df_out["volume"] = df["vol"].round(2)
        df_out["amount"] = df["amount"].round(2)
        df_out["vwap"] = df["vwap"].round(4)
        # change = pct_chg / 100 (ratio form)
        df_out["change"] = (df["pct_chg"] / 100.0).round(6)

        return df_out[self.QLIB_COLS]

    # ==================================================================
    # Batch normalization
    # ==================================================================

    def normalize_all(self) -> None:
        """
        Normalize all raw CSV files to normalized/ directory.

        Processes files in batches to limit memory pressure.
        Each batch submits up to batch_size files to ProcessPoolExecutor,
        collects results, writes output, then runs gc.collect() before
        the next batch.
        """
        csv_files = list(self._raw_dir.glob("*.csv"))
        if not csv_files:
            logger.error(f"No CSV files found in {self._raw_dir}")
            return

        batch_size = self._cfg.normalize.batch_size
        max_workers = self._cfg.normalize.max_workers
        total = len(csv_files)
        success = 0
        failed = 0

        logger.info(f"Normalizing {total} stocks (batch={batch_size}, workers={max_workers}) ...")

        # Process in batches to avoid memory exhaustion
        for batch_start in range(0, total, batch_size):
            batch_end = min(batch_start + batch_size, total)
            batch_files = csv_files[batch_start:batch_end]
            batch_num = batch_start // batch_size + 1
            total_batches = (total + batch_size - 1) // batch_size

            logger.debug(f"Batch {batch_num}/{total_batches}: {len(batch_files)} files")

            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                future_to_fp = {
                    executor.submit(self.normalize_single, fp): fp
                    for fp in batch_files
                }

                for future in as_completed(future_to_fp):
                    fp = future_to_fp[future]
                    try:
                        df = future.result()
                        if df is not None and not df.empty:
                            out_path = self._norm_dir / fp.name
                            df.to_csv(out_path, index=False, encoding="utf-8")
                            success += 1
                        else:
                            if fp.stat().st_size > 0:
                                failed += 1
                    except Exception as e:
                        logger.error(f"Normalize failed for {fp.name}: {e}")
                        failed += 1

            # Free memory between batches
            gc.collect()

        logger.info(f"Normalization complete: {success} succeeded, {failed} failed.")

    # ==================================================================
    # Incremental normalization
    # ==================================================================

    def get_existing_normalized(self, qlib_code: str) -> Optional[pd.DataFrame]:
        """Read existing normalized CSV for a stock, or None if new."""
        fname = qlib_code.lower()
        fp = self._norm_dir / f"{fname}.csv"
        if not fp.exists():
            return None
        df = pd.read_csv(fp, parse_dates=["date"])
        return df

    def normalize_single_incremental(self, file_path: Path) -> Optional[pd.DataFrame]:
        """
        Normalize new data for a single stock, aligning scale with existing data.

        Follows YahooNormalize1dExtend pattern:
        1. Normalize new data independently (same as initial).
        2. Find the latest overlapping date with existing normalized data.
        3. Compute scale ratio at overlap for each field.
        4. Apply ratio to align new data with old data scale.
        5. Return only rows strictly after the overlap date.

        Returns:
            Aligned DataFrame with QLIB_COLS, or None.
        """
        # Step 1: Normalize new data independently
        df_new_norm = self.normalize_single(file_path)
        if df_new_norm is None or df_new_norm.empty:
            return None

        symbol = df_new_norm["symbol"].iloc[0]

        # Step 2: Get existing normalized data
        df_old = self.get_existing_normalized(symbol)
        if df_old is None or df_old.empty:
            # New stock — no alignment needed
            return df_new_norm

        # Step 3: Find overlapping date
        df_new_norm["date"] = pd.to_datetime(df_new_norm["date"])
        df_old["date"] = pd.to_datetime(df_old["date"])

        overlap_dates = set(df_old["date"]) & set(df_new_norm["date"])
        if not overlap_dates:
            # No overlap — unexpected but safe: treat as new
            logger.warning(f"{symbol}: no overlap dates, treating as new stock")
            df_new_norm["date"] = df_new_norm["date"].dt.strftime("%Y-%m-%d")
            return df_new_norm

        # Use the most recent overlapping date for scale alignment
        overlap_date = max(overlap_dates)
        new_row = df_new_norm[df_new_norm["date"] == overlap_date].iloc[0]
        old_row = df_old[df_old["date"] == overlap_date].iloc[0]

        # Step 4: Scale new data to match old data scale at overlap
        for col in self.SCALE_COLS:
            if col not in new_row.index or col not in old_row.index:
                continue
            old_val = old_row[col]
            new_val = new_row[col]
            if new_val == 0 or pd.isna(new_val) or pd.isna(old_val):
                continue
            if col == "volume":
                # volume scales inversely
                df_new_norm.loc[:, col] = df_new_norm[col] / (new_val / old_val)
            else:
                df_new_norm.loc[:, col] = df_new_norm[col] * (old_val / new_val)

        # Step 5: Return only new data (after overlap date)
        df_new_norm = df_new_norm[df_new_norm["date"] > overlap_date]
        df_new_norm["date"] = df_new_norm["date"].dt.strftime("%Y-%m-%d")

        return df_new_norm

    def merge_incremental_normalized(self, new_data: Dict[str, pd.DataFrame]) -> None:
        """
        Append incremental normalized data to existing normalized CSV files.

        Args:
            new_data: Dict mapping Qlib code → normalized DataFrame.
        """
        for qlib_code, df_new in new_data.items():
            if df_new is None or df_new.empty:
                continue
            fname = qlib_code.lower()
            fp = self._norm_dir / f"{fname}.csv"

            if fp.exists():
                df_old = pd.read_csv(fp, parse_dates=["date"])
                df_merged = pd.concat([df_old, df_new], ignore_index=True)
                df_merged = df_merged.drop_duplicates("date", keep="last")
                df_merged = df_merged.sort_values("date")
            else:
                df_merged = df_new

            df_merged.to_csv(fp, index=False, encoding="utf-8")
        logger.info(f"Merged incremental normalized data for {len(new_data)} stocks.")
