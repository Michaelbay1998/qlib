#!/usr/bin/env python3
"""
SQLite 数据读取层。

从 C:/sqlite/qlib.db 读取：
  - 股票自选已选 → 股票池（ts_code → Qlib instrument）
  - 全部自选评分已选 → 基金列表（含成立日）
  - 全部自选评分已选持仓股票 → 基金持仓映射（含模拟占比）
  - 基金分析指标 → 基金净值历史（accum_nav, nav_date）
"""

import sqlite3
from datetime import date as date_type
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pandas as pd


# ============================================================
# 代码转换
# ============================================================

def tushare_to_qlib(ts_code: str) -> Optional[str]:
    """
    将 Tushare 格式代码转换为 Qlib 格式。
    '000063.SZ' → 'SZ000063'
    '600000.SH' → 'SH600000'
    """
    if not ts_code or "." not in ts_code:
        return None
    parts = ts_code.split(".")
    if len(parts) != 2:
        return None
    market = parts[1]
    if market not in ("SZ", "SH", "BJ"):
        return None
    return market + parts[0]


def qlib_to_tushare(qlib_code: str) -> str:
    """Qlib → Tushare: 'SZ000063' → '000063.SZ'"""
    market = qlib_code[:2]
    symbol = qlib_code[2:]
    return f"{symbol}.{market}"


# ============================================================
# 数据库读取器
# ============================================================

class DBReader:
    """SQLite 数据库读取器，封装所有数据查询逻辑。

    表名通过构造参数注入，支持配置文件自定义。
    """

    def __init__(self, db_path: str | Path, stock_pool_table: str = "股票自选已选",
                 fund_list_table: str = "全部自选评分已选",
                 fund_holdings_table: str = "全部自选评分已选持仓股票",
                 fund_nav_table: str = "基金分析指标"):
        self._db_path = str(db_path)
        self._conn: Optional[sqlite3.Connection] = None
        # 表名配置
        self._tbl_stock_pool = stock_pool_table
        self._tbl_fund_list = fund_list_table
        self._tbl_fund_holdings = fund_holdings_table
        self._tbl_fund_nav = fund_nav_table

    # ── 连接管理 ────────────────────────────────────

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path)
        return self._conn

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ── 股票池 ──────────────────────────────────────

    @lru_cache(maxsize=1)
    def get_stock_pool(self) -> list:
        """
        从「股票自选已选」读取股票池，返回 Qlib 格式代码列表。

        Returns
        -------
        list[str]
            ['SZ000063', 'SH600000', ...]
        """
        df = pd.read_sql_query(
            f'SELECT DISTINCT ts_code FROM "{self._tbl_stock_pool}"', self.conn
        )
        codes = []
        for ts_code in df["ts_code"]:
            qlib_code = tushare_to_qlib(ts_code)
            if qlib_code:
                codes.append(qlib_code)
        return sorted(codes)

    # ── 基金列表 ────────────────────────────────────

    @lru_cache(maxsize=1)
    def get_fund_list(self) -> pd.DataFrame:
        """
        从「全部自选评分已选」读取基金列表（去重取最新记录）。

        Returns
        -------
        pd.DataFrame
            columns: 代码, 名称, 成立日, 类型
        """
        df = pd.read_sql_query(
            f"""
            SELECT 代码, 名称, 成立日, 类型
            FROM "{self._tbl_fund_list}"
            """,
            self.conn,
        )
        # 去重：每个基金保留第一条
        df = df.drop_duplicates(subset=["代码"], keep="first")
        df["成立日"] = pd.to_datetime(df["成立日"], errors="coerce")
        return df.reset_index(drop=True)

    # ── 基金持仓映射 ────────────────────────────────

    @lru_cache(maxsize=1)
    def get_fund_holdings(self) -> pd.DataFrame:
        """
        从「全部自选评分已选持仓股票」读取基金→股票持仓映射。

        Returns
        -------
        pd.DataFrame
            columns: 代码(基金), 名称(基金), 报告名称, 股票代码,
                     股票名称, 模拟占比
        """
        df = pd.read_sql_query(
            f"""
            SELECT 代码, 名称, 报告名称, 股票代码, 股票名称, 模拟占比
            FROM "{self._tbl_fund_holdings}"
            WHERE 模拟占比 IS NOT NULL AND 模拟占比 > 0
            """,
            self.conn,
        )
        df["股票代码_qlib"] = df["股票代码"].apply(tushare_to_qlib)
        return df

    def build_fund_stock_map(
        self, stock_pool_qlib: list
    ) -> dict:
        """
        构建基金→{股票Qlib代码: 权重} 的映射字典。

        Parameters
        ----------
        stock_pool_qlib : list[str]
            Qlib 格式股票池。

        Returns
        -------
        dict
            {fund_code: {qlib_stock_code: weight_percentage, ...}, ...}
            其中 weight 为模拟占比值（0-100），使用时需 /100。
        """
        holdings = self.get_fund_holdings()
        stock_set = set(stock_pool_qlib)

        fund_map: dict[str, dict[str, float]] = {}
        for _, row in holdings.iterrows():
            fund_code = row["代码"]
            stock_qlib = row["股票代码_qlib"]
            weight = row["模拟占比"]

            if fund_code not in fund_map:
                fund_map[fund_code] = {}
            if stock_qlib and stock_qlib in stock_set:
                fund_map[fund_code][stock_qlib] = float(weight)

        return fund_map

    # ── 基金净值数据 ────────────────────────────────

    def get_fund_nav(
        self,
        fund_codes: list,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """
        从「基金分析指标」读取基金净值历史。

        Parameters
        ----------
        fund_codes : list[str]
            基金代码列表（Tushare 格式，如 '001407.OF'）。
        start_date : str, optional
            起始日期 'YYYY-MM-DD'。
        end_date : str, optional
            结束日期 'YYYY-MM-DD'。

        Returns
        -------
        pd.DataFrame
            columns: ts_code, nav_date, accum_nav, unit_nav
            index: default RangeIndex
        """
        if not fund_codes:
            return pd.DataFrame(columns=["ts_code", "nav_date", "accum_nav", "unit_nav"])

        # 构建 IN 子句（参数化查询对 IN 不友好，用占位符拼接）
        placeholders = ",".join(["?"] * len(fund_codes))
        sql = f"""
            SELECT ts_code, nav_date, accum_nav, unit_nav
            FROM "{self._tbl_fund_nav}"
            WHERE ts_code IN ({placeholders})
        """
        params = list(fund_codes)

        conditions = []
        if start_date:
            # Convert YYYY-MM-DD to YYYYMMDD for database query
            start_fmt = start_date.replace("-", "")
            conditions.append("nav_date >= ?")
            params.append(start_fmt)
        if end_date:
            end_fmt = end_date.replace("-", "")
            conditions.append("nav_date <= ?")
            params.append(end_fmt)

        if conditions:
            sql += " AND " + " AND ".join(conditions)

        sql += " ORDER BY ts_code, nav_date"

        df = pd.read_sql_query(sql, self.conn, params=params)
        # nav_date stored as YYYYMMDD text (e.g. "20250701")
        df["nav_date"] = pd.to_datetime(df["nav_date"], format="%Y%m%d", errors="coerce")
        df["accum_nav"] = pd.to_numeric(df["accum_nav"], errors="coerce")
        df["unit_nav"] = pd.to_numeric(df["unit_nav"], errors="coerce")
        return df

    def get_fund_nav_pivot(
        self,
        fund_codes: list,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """
        获取基金净值透视表：行=日期，列=基金代码，值=accum_nav。

        Returns
        -------
        pd.DataFrame
            index: datetime, columns: fund_code, values: accum_nav
        """
        df = self.get_fund_nav(fund_codes, start_date, end_date)
        if df.empty:
            return pd.DataFrame()

        pivot = df.pivot_table(
            index="nav_date", columns="ts_code", values="accum_nav", aggfunc="last"
        )
        return pivot.sort_index()

    # ── 基金成立日 ──────────────────────────────────

    @lru_cache(maxsize=1)
    def get_fund_inception_dates(self) -> dict:
        """
        获取基金成立日映射。

        Returns
        -------
        dict[str, pd.Timestamp]
            {fund_code: inception_date}
        """
        fund_list = self.get_fund_list()
        result = {}
        for _, row in fund_list.iterrows():
            code = row["代码"]
            date_val = row["成立日"]
            if pd.notna(date_val):
                result[code] = date_val
        return result

    # ── 股票池转 Tushare 格式 ───────────────────────

    def get_stock_pool_tushare(self) -> list:
        """获取 Tushare 格式的股票池代码。"""
        df = pd.read_sql_query(
            f'SELECT DISTINCT ts_code FROM "{self._tbl_stock_pool}"', self.conn
        )
        return sorted(df["ts_code"].tolist())
