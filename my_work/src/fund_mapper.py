#!/usr/bin/env python3
"""
股票因子 → 基金因子映射器。

核心逻辑：
  1. 读取基金持仓映射（基金代码 → {股票代码: 模拟占比}）
  2. 对于每个交易日的每只基金，取持仓股票的预测得分加权平均
  3. 缺失处理：
     - 全部持仓不在股票池 → 排除该基金
     - 部分持仓不在 → 用该基金其他在池股票得分均值替代
  4. 返回 (datetime, fund_code) MultiIndex 的基金因子 DataFrame
"""

from typing import Optional

import numpy as np
import pandas as pd

from .db_reader import DBReader, qlib_to_tushare


# ============================================================
# 报告期 → 日期映射
# ============================================================

def _report_to_date(report_name: str) -> pd.Timestamp:
    """
    将报告名称转换为对应季末日期。

    '2026年一季报' → 2026-03-31
    '2025年年报'   → 2025-12-31
    '2025年三季报' → 2025-09-30
    '2025年中报'   → 2025-06-30
    """
    import re

    name = str(report_name).strip()
    m = re.match(r"(\d{4})年(.+?)$", name)
    if not m:
        return pd.Timestamp("2000-01-01")

    year = int(m.group(1))
    period = m.group(2)

    if "一季" in period:
        return pd.Timestamp(f"{year}-03-31")
    elif "中报" in period or "半年" in period or "二季" in period:
        return pd.Timestamp(f"{year}-06-30")
    elif "三季" in period:
        return pd.Timestamp(f"{year}-09-30")
    elif "年报" in period or "四季" in period:
        return pd.Timestamp(f"{year}-12-31")
    else:
        return pd.Timestamp(f"{year}-12-31")


# ============================================================
# 基金因子映射器
# ============================================================

class FundMapper:
    """
    将股票预测得分映射为基金因子得分。

    Parameters
    ----------
    db_reader : DBReader
        SQLite 数据库读取器。
    stock_pool_qlib : list[str]
        Qlib 格式的股票池列表。
    """

    def __init__(self, db_reader: DBReader, stock_pool_qlib: list):
        self._db = db_reader
        self._stock_pool = set(stock_pool_qlib)

        # 基金 → {股票qlib代码: 模拟占比} 映射
        self._fund_holdings: dict = db_reader.build_fund_stock_map(stock_pool_qlib)
        print(f"  基金持仓映射: {len(self._fund_holdings)} 只基金有持仓数据")

        # 基金成立日
        self._inception_dates: dict = db_reader.get_fund_inception_dates()

        # 所有持仓数据（含报告期，用于时间感知映射）
        self._holdings_df: pd.DataFrame = db_reader.get_fund_holdings()
        self._holdings_df["报告日期"] = self._holdings_df["报告名称"].apply(
            _report_to_date
        )

    # ── 基金列表 ────────────────────────────────────

    @property
    def fund_codes(self) -> list:
        """有持仓数据的基金代码列表。"""
        return sorted(self._fund_holdings.keys())

    def get_valid_funds_for_date(self, date: pd.Timestamp) -> list:
        """
        获取指定日期可交易的基金列表（已成立 + 有持仓数据）。

        Parameters
        ----------
        date : pd.Timestamp
            交易日。

        Returns
        -------
        list[str]
            有效的基金代码列表。
        """
        valid = []
        for code in self.fund_codes:
            inception = self._inception_dates.get(code)
            if inception is None:
                continue
            if date < inception:
                continue
            valid.append(code)
        return valid

    # ── 核心映射逻辑 ────────────────────────────────

    def map_stock_scores_to_funds(
        self,
        stock_scores: pd.DataFrame,
        test_dates: Optional[list] = None,
    ) -> pd.DataFrame:
        """
        将股票预测得分映射为基金因子得分。

        Parameters
        ----------
        stock_scores : pd.DataFrame
            索引 (datetime, instrument)，列 score, label。
            这是模型对股票的预测结果。
        test_dates : list, optional
            指定计算日期列表，默认使用 stock_scores 中的所有日期。

        Returns
        -------
        pd.DataFrame
            索引 (datetime, fund_code)，列 factor_score。
            factor_score 越大表示基金越优。
        """
        if test_dates is None:
            test_dates = sorted(
                stock_scores.index.get_level_values("datetime").unique()
            )

        # 将 stock_scores 转为 pivot：index=datetime, columns=stock, values=score
        score_pivot = stock_scores["score"].unstack("instrument")

        all_rows = []
        skipped_funds = set()

        for date in test_dates:
            if date not in score_pivot.index:
                continue

            day_scores = score_pivot.loc[date]  # Series: instrument → score
            valid_funds = self.get_valid_funds_for_date(date)

            for fund_code in valid_funds:
                holding = self._fund_holdings.get(fund_code, {})
                if not holding:
                    skipped_funds.add(fund_code)
                    continue

                # 计算基金因子 = Σ(股票score × 模拟占比)
                weighted_sum = 0.0
                total_weight = 0.0
                missing_weight = 0.0
                present_scores = []

                for stock_qlib, weight in holding.items():
                    if stock_qlib in day_scores.index:
                        s = day_scores[stock_qlib]
                        if pd.notna(s) and np.isfinite(s):
                            weighted_sum += s * weight
                            total_weight += weight
                            present_scores.append(s)
                    else:
                        missing_weight += weight

                if total_weight == 0:
                    # 全部持仓不在股票池 → 排除
                    skipped_funds.add(fund_code)
                    continue

                # 部分缺失：用该基金在池股票的平均 score 填补
                if missing_weight > 0 and present_scores:
                    avg_score = np.mean(present_scores)
                    weighted_sum += avg_score * missing_weight
                    total_weight += missing_weight

                factor_score = weighted_sum / total_weight if total_weight > 0 else 0.0
                all_rows.append({
                    "datetime": date,
                    "fund_code": fund_code,
                    "factor_score": factor_score,
                })

        result = pd.DataFrame(all_rows)
        if result.empty:
            print("  [警告] 基金因子映射结果为空！")
            return pd.DataFrame(columns=["datetime", "fund_code", "factor_score"])

        result = result.set_index(["datetime", "fund_code"]).sort_index()
        if skipped_funds:
            print(f"  被排除的基金（无有效持仓）: {len(skipped_funds)} 只")
        print(f"  基金因子映射完成: {len(result)} 条记录，"
              f"覆盖 {result.index.get_level_values('datetime').nunique()} 个交易日，"
              f"{result.index.get_level_values('fund_code').nunique()} 只基金")
        return result

    def get_fund_returns(
        self,
        fund_codes: list,
        start_date: str,
        end_date: str,
        pred_days: int,
    ) -> pd.DataFrame:
        """
        获取基金的 T+pred_days 累计净值收益率。

        Parameters
        ----------
        fund_codes : list[str]
            基金代码列表（Tushare 格式）。
        start_date : str
            起始日期。
        end_date : str
            结束日期。
        pred_days : int
            预测周期（交易日）。

        Returns
        -------
        pd.DataFrame
            索引 (datetime, fund_code)，列 return, accum_nav。
        """
        # 需要更大的日期范围以计算远期收益
        import pandas.tseries.offsets as offsets

        buf_end = pd.Timestamp(end_date) + offsets.BDay(pred_days + 10)
        nav_df = self._db.get_fund_nav(
            fund_codes,
            start_date=start_date,
            end_date=buf_end.strftime("%Y-%m-%d"),
        )

        if nav_df.empty:
            print("  [警告] 无法获取基金净值数据！")
            return pd.DataFrame()

        # Pivot: index=nav_date, columns=fund_code, values=accum_nav
        nav_pivot = nav_df.pivot_table(
            index="nav_date", columns="ts_code", values="accum_nav", aggfunc="last"
        ).sort_index()

        # 计算收益率：ret(T) = NAV(T+pred_days) / NAV(T) - 1
        # 使用 shift：T 行需要看 pred_days 行之后的价格
        # fwd_ret[i] = nav[i+pred_days] / nav[i] - 1
        fwd_nav = nav_pivot.shift(-pred_days)
        returns = fwd_nav / nav_pivot - 1.0

        # Unstack back to (date, fund_code) format
        returns_stacked = returns.stack().rename("return").reset_index()
        returns_stacked = returns_stacked.rename(
            columns={"nav_date": "datetime", "ts_code": "fund_code"}
        )
        returns_stacked = returns_stacked.dropna(subset=["return"])
        returns_stacked = returns_stacked.set_index(["datetime", "fund_code"])

        return returns_stacked


# ============================================================
# 基金预测标签（fund_pred_label）
# ============================================================

def compute_fund_pred_label(
    fund_scores: pd.DataFrame,
    fund_nav: pd.DataFrame,
    fund_codes: list,
    pred_days: int,
) -> pd.DataFrame:
    """
    计算基金级别的预测标签 DataFrame。

    对每个(日期, 基金)对：
      - score = fund_scores 中的 factor_score（模型预测的基金得分）
      - label = accum_nav(T+pred_days) / accum_nav(T+1) - 1（实际收益）

    Parameters
    ----------
    fund_scores : pd.DataFrame
        索引 (datetime, fund_code), 列 factor_score。
    fund_nav : pd.DataFrame
        index=nav_date, columns=fund_code, values=accum_nav。
    fund_codes : list[str]
        基金代码列表。
    pred_days : int
        预测周期。

    Returns
    -------
    pd.DataFrame
        索引 (datetime, fund_code), 列 score, label。
    """
    from .fund_backtest import _safe_get_nav

    score_dates = sorted(fund_scores.index.get_level_values("datetime").unique())
    all_dates = sorted(fund_nav.index)
    date_idx = {d: i for i, d in enumerate(all_dates)}

    rows = []
    for score_date in score_dates:
        # T+1 日
        if score_date not in date_idx:
            continue
        t_idx = date_idx[score_date]
        t1_idx = t_idx + 1
        tn_idx = t1_idx + pred_days
        if tn_idx >= len(all_dates):
            continue
        t1_date = all_dates[t1_idx]
        tn_date = all_dates[tn_idx]

        if score_date not in fund_scores.index:
            continue
        day_scores = fund_scores.loc[score_date]

        for fund in fund_codes:
            if fund not in day_scores.index:
                continue
            score = day_scores.loc[fund, "factor_score"] if isinstance(day_scores, pd.DataFrame) else day_scores[fund]

            nav_t1 = _safe_get_nav(fund_nav, t1_date, fund)
            nav_tn = _safe_get_nav(fund_nav, tn_date, fund)
            if nav_t1 is None or nav_tn is None or nav_t1 <= 0:
                continue

            label = float(nav_tn / nav_t1 - 1.0)
            if not np.isfinite(label):
                continue

            rows.append({
                "datetime": score_date,
                "fund_code": fund,
                "score": round(float(score), 6),
                "label": round(label, 6),
            })

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.set_index(["datetime", "fund_code"]).sort_index()
