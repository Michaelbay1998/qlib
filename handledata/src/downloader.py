# -*- coding: utf-8 -*-
"""
Tushare A-share stock data downloader.

Downloads daily OHLCV data with adjustment factors from Tushare pro_bar,
computes VWAP and adjclose, and saves per-stock raw CSV files.

Key references:
  - handledata.py: get_daily_data_with_adj_vwap, save_for_qlib
  - qlib_tushare.py: DateBasedDataUpdater
"""

import time
import pandas as pd
import tushare as ts
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger
from tqdm import tqdm

from .config_loader import PipelineConfig
from .code_utils import (
    tushare_to_qlib_code,
    pad_ts_code,
    qlib_code_to_fname,
)
from .rate_limiter import TokenBucketRateLimiter


class TushareDownloader:
    """
    Downloads A-share daily data from Tushare pro_bar API.

    Writes per-stock raw CSV files to {raw_dir}/{symbol}.csv with columns:
        ts_code, trade_date, open, high, low, close,
        vol, amount, adj_factor, vwap, pct_chg, adjclose
    """

    RAW_COLUMNS = [
        "ts_code", "trade_date", "open", "high", "low", "close",
        "vol", "amount", "adj_factor", "vwap", "pct_chg", "adjclose",
    ]

    def __init__(self, config: PipelineConfig):
        self._cfg = config
        self._raw_dir = config.raw_dir
        self._raw_dir.mkdir(parents=True, exist_ok=True)
        self._limiter = TokenBucketRateLimiter(
            rate=config.download.requests_per_minute / 60.0,
            burst=10,
        )
        ts.set_token(config.tushare_token)
        self._pro = ts.pro_api()

    # ------------------------------------------------------------------
    # Stock list
    # ------------------------------------------------------------------

    def get_stock_list(self) -> List[str]:
        """
        Fetch all currently listed A-share stock codes.

        Returns:
            List of Tushare-style codes like ['000001.SZ', '600000.SH', ...].
        """
        logger.info("Fetching A-share stock list from Tushare ...")
        fields = "ts_code,symbol,name,area,industry,list_date"
        df = self._pro.stock_basic(exchange="", list_status="L", fields=fields)
        if df is None or df.empty:
            raise RuntimeError("Failed to fetch stock list from Tushare — check token and network.")
        codes = sorted(df["ts_code"].tolist())
        logger.info(f"Got {len(codes)} listed stocks.")
        return codes

    def fetch_stock_basic_full(self) -> "pd.DataFrame":
        """
        Fetch full A-share stock basic info from Tushare stock_basic API.

        Returns all listed stocks with complete fields including:
            ts_code, symbol, name, area, industry, fullname, enname, cnspell,
            market, exchange, curr_type, list_status, list_date, delist_date, is_hs

        Returns:
            DataFrame with all stock_basic fields.
        """
        logger.info("Fetching full A-share stock basic info from Tushare ...")
        fields = (
            "ts_code,symbol,name,area,industry,fullname,enname,cnspell,"
            "market,exchange,curr_type,list_status,list_date,delist_date,is_hs"
        )
        df = self._pro.stock_basic(exchange="", list_status="L", fields=fields)
        if df is None or df.empty:
            raise RuntimeError("Failed to fetch stock basic info from Tushare — check token and network.")
        logger.info(f"Fetched basic info for {len(df)} stocks.")
        return df

    # ------------------------------------------------------------------
    # Single-stock download
    # ------------------------------------------------------------------

    def download_single(
        self,
        ts_code: str,
        start_date: str,
        end_date: str,
    ) -> Optional[pd.DataFrame]:
        """
        Download one stock's daily data via pro_bar.

        Args:
            ts_code: Tushare code, e.g. '000001.SZ'.
            start_date: Start date as 'YYYYMMDD' or 'YYYY-MM-DD'.
            end_date: End date as 'YYYYMMDD' or 'YYYY-MM-DD'.

        Returns:
            DataFrame with RAW_COLUMNS, or None on failure.
        """
        start_date = start_date.replace("-", "")
        end_date = end_date.replace("-", "")

        for attempt in range(self._cfg.download.retry_count):
            try:
                with self._limiter:
                    df = ts.pro_bar(
                        ts_code=ts_code,
                        start_date=start_date,
                        end_date=end_date,
                        asset="E",
                        adj=self._cfg.normalize.adj_type,  # 'qfq'
                        adjfactor=True,
                    )
                if df is not None and not df.empty:
                    return self._process_raw_df(df, ts_code)
                else:
                    logger.debug(f"{ts_code}: no data (attempt {attempt + 1})")
            except Exception as e:
                logger.warning(f"{ts_code}: attempt {attempt + 1} failed — {e}")
                if attempt < self._cfg.download.retry_count - 1:
                    time.sleep(self._cfg.download.retry_delay)

        logger.error(f"{ts_code}: all {self._cfg.download.retry_count} attempts failed")
        return None

    def _process_raw_df(self, df: pd.DataFrame, ts_code: str) -> pd.DataFrame:
        """
        Post-process a raw Tushare pro_bar response.

        Steps:
        1. Convert ts_code to Qlib format (000001.SZ → SZ000001).
        2. Parse trade_date as YYYY-MM-DD string.
        3. Compute VWAP: (amount*1000) / (vol*100).
        4. Compute adjclose: close * adj_factor.
        5. Deduplicate and sort by date.
        """
        # Code conversion
        df["ts_code"] = tushare_to_qlib_code(ts_code)

        # Date parsing
        df["trade_date"] = (
            pd.to_datetime(df["trade_date"], format="%Y%m%d")
            .dt.strftime("%Y-%m-%d")
        )

        # VWAP = turnover / shares_traded
        # amount is in 千元 (1000 CNY), vol is in 手 (100 shares)
        df["vwap"] = (df["amount"] * 1000) / (df["vol"] * 100 + 1e-12)
        df["vwap"] = df["vwap"].round(3)

        # adjclose = qfq-adjusted close * adj_factor
        df["adjclose"] = (df["close"] * df["adj_factor"]).round(2)

        # Sort and deduplicate
        df = df.sort_values("trade_date").reset_index(drop=True)
        df = df.drop_duplicates("trade_date", keep="first")

        return df[self.RAW_COLUMNS]

    # ------------------------------------------------------------------
    # Batch download
    # ------------------------------------------------------------------

    def download_all(
        self,
        stock_codes: List[str],
        start_date: str,
        end_date: str,
    ) -> Dict[str, pd.DataFrame]:
        """
        Download data for a list of stocks in parallel.

        Args:
            stock_codes: List of Tushare codes.
            start_date / end_date: Date range strings.

        Returns:
            Dict mapping Qlib-style code → DataFrame.
        """
        results: Dict[str, pd.DataFrame] = {}
        failed: List[str] = []

        with ThreadPoolExecutor(max_workers=self._cfg.download.max_workers) as executor:
            futures = {
                executor.submit(self.download_single, code, start_date, end_date): code
                for code in stock_codes
            }
            with tqdm(total=len(futures), desc="Downloading") as pbar:
                for future in as_completed(futures):
                    code = futures[future]
                    try:
                        df = future.result()
                        if df is not None and not df.empty:
                            qlib_code = tushare_to_qlib_code(code)
                            results[qlib_code] = df
                        else:
                            failed.append(code)
                    except Exception as e:
                        logger.error(f"{code}: unexpected error — {e}")
                        failed.append(code)
                    pbar.update(1)

        if failed:
            logger.warning(
                f"Failed to download {len(failed)} stocks: "
                f"{failed[:20]}{'...' if len(failed) > 20 else ''}"
            )
        logger.info(f"Successfully downloaded {len(results)} stocks.")
        return results

    # ------------------------------------------------------------------
    # File I/O
    # ------------------------------------------------------------------

    def save_raw_csvs(self, data: Dict[str, pd.DataFrame]) -> None:
        """Save each stock's DataFrame to raw/{qlib_code_lower}.csv"""
        for qlib_code, df in data.items():
            fname = qlib_code_to_fname(qlib_code)
            filepath = self._raw_dir / f"{fname}.csv"
            df.to_csv(filepath, index=False, encoding="utf-8")
            logger.debug(f"Saved {filepath} ({len(df)} rows)")
        logger.info(f"Saved {len(data)} raw CSV files to {self._raw_dir}")

    # ------------------------------------------------------------------
    # Incremental helpers
    # ------------------------------------------------------------------

    def get_last_date_in_raw(self) -> Optional[str]:
        """
        Find the latest trade_date across all existing raw CSV files.

        Returns:
            YYYY-MM-DD string, or None if no raw files exist.
        """
        csv_files = list(self._raw_dir.glob("*.csv"))
        if not csv_files:
            return None

        max_date = None
        for fp in csv_files:
            try:
                df = pd.read_csv(fp, usecols=["trade_date"])
                if df.empty:
                    continue
                file_max = df["trade_date"].max()
                if max_date is None or file_max > max_date:
                    max_date = file_max
            except Exception:
                continue

        return max_date

    def merge_incremental_raw(self, new_data: Dict[str, pd.DataFrame]) -> None:
        """
        Merge incremental download results into existing raw CSV files.

        - Existing file: concatenate, deduplicate by trade_date, sort.
        - New file: create.
        """
        for qlib_code, df_new in new_data.items():
            fname = qlib_code_to_fname(qlib_code)
            filepath = self._raw_dir / f"{fname}.csv"

            if filepath.exists():
                df_old = pd.read_csv(filepath, encoding="utf-8")
                df_merged = pd.concat([df_old, df_new], ignore_index=True)
                df_merged = df_merged.drop_duplicates("trade_date", keep="last")
                df_merged = df_merged.sort_values("trade_date")
            else:
                df_merged = df_new

            df_merged.to_csv(filepath, index=False, encoding="utf-8")
        logger.info(f"Merged incremental data for {len(new_data)} stocks into {self._raw_dir}")
