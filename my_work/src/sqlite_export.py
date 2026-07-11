#!/usr/bin/env python3
"""
SQLite 导出模块。

将回测结果导入到 C:/sqlite/qlib.db，创建三张表：
  - fund_report         : 每日收益汇总
  - fund_daily_scores   : 每基金每日得分/排名/状态
  - daily_trades        : 每日交易明细

每张表包含 model_name 和 factor_library 字段，用于区分不同运行。
"""

import sqlite3
import pandas as pd
from pathlib import Path


DB_PATH = "C:/sqlite/qlib.db"


def export_to_sqlite(
    model_name: str,
    factor_library: str,
    report_df: pd.DataFrame,
    fund_daily_detail: pd.DataFrame,
    daily_trades: pd.DataFrame,
    db_path: str = DB_PATH,
) -> None:
    """
    将回测结果写入 SQLite 数据库。

    Parameters
    ----------
    model_name : str
        模型名称（如 "LightGBM"）。
    factor_library : str
        因子库名称（如 "Alpha158"）。
    report_df : pd.DataFrame
        日收益报告（index=date）。
    fund_daily_detail : pd.DataFrame
        每基金每日得分详情。
    daily_trades : pd.DataFrame
        每日交易明细。
    db_path : str
        SQLite 数据库路径。
    """
    conn = sqlite3.connect(db_path)

    # ── 1. fund_report ───────────────────────────────
    df_report = report_df.reset_index().copy()
    df_report["date"] = df_report["date"].astype(str)
    df_report["model_name"] = model_name
    df_report["factor_library"] = factor_library

    df_report.to_sql("fund_report", conn, if_exists="append", index=False)
    print(f"    fund_report: {len(df_report)} 行已写入")

    # ── 2. fund_daily_scores ─────────────────────────
    if not fund_daily_detail.empty:
        df_scores = fund_daily_detail.copy()
        df_scores["model_name"] = model_name
        df_scores["factor_library"] = factor_library

        df_scores.to_sql("fund_daily_scores", conn, if_exists="append", index=False)
        print(f"    fund_daily_scores: {len(df_scores)} 行已写入")

    # ── 3. daily_trades ──────────────────────────────
    if not daily_trades.empty:
        df_trades = daily_trades.copy()
        df_trades["model_name"] = model_name
        df_trades["factor_library"] = factor_library

        df_trades.to_sql("daily_trades", conn, if_exists="append", index=False)
        print(f"    daily_trades: {len(df_trades)} 行已写入")

    conn.commit()
    conn.close()


def recreate_tables(db_path: str = DB_PATH) -> None:
    """
    删除并重建三张表（清空旧数据）。

    首次导入前调用，确保表结构一致。
    """
    conn = sqlite3.connect(db_path)

    conn.execute("DROP TABLE IF EXISTS fund_report")
    conn.execute("DROP TABLE IF EXISTS fund_daily_scores")
    conn.execute("DROP TABLE IF EXISTS daily_trades")

    conn.execute("""
        CREATE TABLE fund_report (
            date TEXT,
            return REAL,
            cost REAL,
            turnover REAL,
            portfolio_value REAL,
            n_buy INTEGER,
            n_sell INTEGER,
            n_hold INTEGER,
            bench REAL,
            model_name TEXT,
            factor_library TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE fund_daily_scores (
            date TEXT,
            fund_code TEXT,
            fund_name TEXT,
            factor_score REAL,
            rank INTEGER,
            selected INTEGER,
            status TEXT,
            model_name TEXT,
            factor_library TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE daily_trades (
            date TEXT,
            action TEXT,
            fund_code TEXT,
            fund_name TEXT,
            nav REAL,
            fund_return REAL,
            commission_pct REAL,
            rank_before INTEGER,
            reason TEXT,
            model_name TEXT,
            factor_library TEXT
        )
    """)

    conn.commit()
    conn.close()
    print("SQLite 表已重建: fund_report, fund_daily_scores, daily_trades")
