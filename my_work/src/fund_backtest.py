#!/usr/bin/env python3
"""
基金自定义回测引擎。

与 qlib 股票回测不同，本引擎针对基金特点：
  - 使用 accum_nav（累计净值）定价
  - 买入佣金 0%，卖出佣金 0.15%
  - Top-K 等权日频调仓 + n_drop 限制换仓
  - 生成与 qlib 格式兼容的回测报告 DataFrame
  - 输出每日每基金得分/排名/买卖标记 CSV
  - 输出每日交易明细 CSV
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from .config_loader import CommissionConfig


# ============================================================
# 回测引擎
# ============================================================

def run_fund_backtest(
    fund_scores: pd.DataFrame,
    fund_nav: pd.DataFrame,
    fund_codes: list,
    topk: int = 30,
    n_drop: int = 2,
    commission: CommissionConfig = None,
    account: float = 1_000_000.0,
    start_time: str = "2025-07-01",
    end_time: str = "2026-06-10",
    fund_names: dict = None,
) -> Tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    """
    基金 Top-K 策略回测。

    Parameters
    ----------
    fund_scores : pd.DataFrame
        索引 (datetime, fund_code)，列 factor_score。
    fund_nav : pd.DataFrame
        index=nav_date, columns=fund_code, values=accum_nav。
    fund_codes : list[str]
        基金代码列表。
    topk : int
        每日持仓基金数量。
    n_drop : int
        每日最多换仓数量。
    commission : CommissionConfig
        交易佣金配置。
    account : float
        初始资金。
    start_time : str
        回测起始日期。
    end_time : str
        回测结束日期。
    fund_names : dict, optional
        {fund_code: fund_name} 映射。

    Returns
    -------
    report_df : pd.DataFrame
        日收益报告。
    positions : dict
        每日持仓。
    fund_daily_detail : pd.DataFrame
        每日每基金得分/排名/状态。
    daily_trades : pd.DataFrame
        每日交易明细（买入/卖出/持仓盈亏）。
    """
    if commission is None:
        commission = CommissionConfig(open_cost=0.0, close_cost=0.0015)
    if fund_names is None:
        fund_names = {}

    # ── 准备日期序列 ───────────────────────────────
    all_dates = sorted(fund_nav.index)
    dates = [d for d in all_dates if str(d.date()) >= start_time and str(d.date()) <= end_time]
    if not dates:
        raise ValueError(f"回测日期范围 {start_time}→{end_time} 内无数据")

    # ── 准备因子得分 lookup ────────────────────────
    score_lookup: dict = {}
    for (dt, fc), row in fund_scores.iterrows():
        score_lookup[(dt, fc)] = row["factor_score"]
    score_dates = sorted(fund_scores.index.get_level_values("datetime").unique())

    # ── 运行回测 ──────────────────────────────────
    daily_records = []          # 日收益记录
    positions = {}              # 每日持仓
    fund_detail_rows = []       # 每基金每日详情
    trade_rows = []             # 每日交易明细
    prev_holdings: list = []
    portfolio_value = account
    cash = account

    for i, date in enumerate(dates):
        date_str = str(date.date())

        # 查找最近可用的 factor_score（≤ 当前日期，避免未来信息）
        available_scores = [sd for sd in score_dates if sd <= date]
        score_date = max(available_scores) if available_scores else None

        # 获取当日所有基金的得分和排名
        day_scores = {}
        if score_date:
            for fc in fund_codes:
                key = (score_date, fc)
                if key in score_lookup:
                    day_scores[fc] = score_lookup[key]

        # 按得分排名
        if day_scores:
            ranked = sorted(day_scores.items(), key=lambda x: x[1], reverse=True)
            ranked_codes = [f for f, _ in ranked]
            rank_map = {f: r + 1 for r, (f, _) in enumerate(ranked)}  # 1-based
        else:
            ranked_codes = []
            rank_map = {}

        # ── 生成买卖信号 ──────────────────────────
        if not day_scores:
            today_holdings = prev_holdings.copy() if prev_holdings else []
            to_buy = []
            to_sell = []
        elif not prev_holdings or i == 0:
            today_holdings = ranked_codes[:topk]
            to_buy = today_holdings
            to_sell = []
        else:
            prev_set = set(prev_holdings)
            topk_set = set(ranked_codes[:topk])

            # 卖出候选：昨日持仓中不在今日 Top-K 的
            to_sell_candidates = [f for f in prev_holdings if f not in topk_set]
            sell_rank = {f: rank for rank, f in enumerate(ranked_codes)}
            to_sell_candidates.sort(key=lambda f: sell_rank.get(f, 9999), reverse=True)
            to_sell = to_sell_candidates[:n_drop]

            # 买入候选：今日 Top-K 中不在昨日持仓的
            to_buy_candidates = [f for f in ranked_codes if f not in prev_set]
            to_buy = to_buy_candidates[:len(to_sell)]

            today_holdings = [f for f in prev_holdings if f not in to_sell]
            today_holdings.extend(to_buy)
            today_holdings = today_holdings[:topk]

        # ── 标记每只基金的状态 ─────────────────────
        buy_set = set(to_buy)
        sell_set = set(to_sell)
        hold_set = set(today_holdings)

        for fc in fund_codes:
            if fc in day_scores:
                status = "hold" if fc in hold_set else "sell" if fc in sell_set else "none"
                if fc in buy_set:
                    status = "buy"
                fund_detail_rows.append({
                    "date": date_str,
                    "fund_code": fc,
                    "fund_name": fund_names.get(fc, ""),
                    "factor_score": round(day_scores[fc], 6),
                    "rank": rank_map.get(fc, 0),
                    "selected": 1 if fc in hold_set else 0,
                    "status": status,
                })

        # ── 计算当日收益 ───────────────────────────
        if i == 0:
            port_return = 0.0
            cost = 0.0
            turnover = 0.0
        else:
            prev_date = dates[i - 1]
            held_returns = []
            fund_daily_ret = {}  # 每只基金当日收益率
            for fund in today_holdings:
                nav_today = _safe_get_nav(fund_nav, date, fund)
                nav_prev = _safe_get_nav(fund_nav, prev_date, fund)
                if nav_today is not None and nav_prev is not None and nav_prev > 0:
                    r = float(nav_today) / float(nav_prev) - 1.0
                    held_returns.append(r)
                    fund_daily_ret[fund] = r

            if held_returns:
                port_return = float(np.mean(held_returns))
            else:
                port_return = 0.0

            # 换手成本
            if prev_holdings:
                sold = set(prev_holdings) - set(today_holdings)
                turnover = len(sold) / len(today_holdings) if today_holdings else 0.0
                cost = turnover * commission.close_cost
            else:
                turnover = 0.0
                cost = 0.0

        net_return = port_return - cost
        portfolio_value *= (1.0 + net_return)

        # ── 记录每日交易明细 ────────────────────────
        prev_date_str = str(dates[i - 1].date()) if i > 0 else date_str

        # 卖出记录
        for fund in to_sell:
            nav_sell = _safe_get_nav(fund_nav, date, fund)
            nav_prev_fund = _safe_get_nav(fund_nav, dates[i - 1], fund) if i > 0 else nav_sell
            fund_ret = 0.0
            if nav_sell is not None and nav_prev_fund is not None and nav_prev_fund > 0:
                fund_ret = float(nav_sell) / float(nav_prev_fund) - 1.0
            trade_rows.append({
                "date": date_str,
                "action": "卖出",
                "fund_code": fund,
                "fund_name": fund_names.get(fund, ""),
                "nav": round(nav_sell, 4) if nav_sell else 0,
                "fund_return": round(fund_ret, 6),
                "commission_pct": round(commission.close_cost * 100, 3),
                "rank_before": rank_map.get(fund, 0),
                "reason": f"排名{rank_map.get(fund, 0)}跌出Top{topk}",
            })

        # 买入记录
        for fund in to_buy:
            nav_buy = _safe_get_nav(fund_nav, date, fund)
            trade_rows.append({
                "date": date_str,
                "action": "买入",
                "fund_code": fund,
                "fund_name": fund_names.get(fund, ""),
                "nav": round(nav_buy, 4) if nav_buy else 0,
                "fund_return": 0.0,
                "commission_pct": round(commission.open_cost * 100, 3),
                "rank_before": rank_map.get(fund, 0),
                "reason": f"排名{rank_map.get(fund, 0)}进入Top{topk}",
            })

        # 持仓记录（记录每只持仓基金的当日盈亏）
        for fund in today_holdings:
            if i > 0:
                nav_t = _safe_get_nav(fund_nav, date, fund)
                nav_p = _safe_get_nav(fund_nav, dates[i - 1], fund)
                fr = 0.0
                if nav_t is not None and nav_p is not None and nav_p > 0:
                    fr = float(nav_t) / float(nav_p) - 1.0
                trade_rows.append({
                    "date": date_str,
                    "action": "持仓",
                    "fund_code": fund,
                    "fund_name": fund_names.get(fund, ""),
                    "nav": round(nav_t, 4) if nav_t else 0,
                    "fund_return": round(fr, 6),
                    "commission_pct": 0.0,
                    "rank_before": rank_map.get(fund, 0),
                    "reason": f"继续持有(排名{rank_map.get(fund, 0)})",
                })

        # ── 日汇总 ──────────────────────────────────
        daily_records.append({
            "date": date,
            "return": round(net_return, 8),
            "cost": round(cost, 8),
            "turnover": round(turnover, 6),
            "portfolio_value": round(portfolio_value, 2),
            "n_buy": len(to_buy),
            "n_sell": len(to_sell),
            "n_hold": len(today_holdings) - len(to_buy) if today_holdings else 0,
        })
        positions[date_str] = today_holdings
        prev_holdings = today_holdings

    # ── 构建 DataFrame ─────────────────────────────
    report_df = pd.DataFrame(daily_records).set_index("date")
    report_df["bench"] = 0.0

    fund_daily_detail = pd.DataFrame(fund_detail_rows)
    daily_trades = pd.DataFrame(trade_rows)

    print(f"  回测完成: {len(report_df)} 个交易日")
    print(f"  累计收益: {(1 + report_df['return']).prod() - 1:.2%}")
    print(f"  日均换手率: {report_df['turnover'].mean():.2%}")

    return report_df, positions, fund_daily_detail, daily_trades


def _safe_get_nav(
    nav_pivot: pd.DataFrame, date, fund_code: str
) -> Optional[float]:
    """安全获取某日某基金的净值。"""
    try:
        if fund_code not in nav_pivot.columns:
            return None
        val = nav_pivot.loc[date, fund_code]
        if isinstance(val, pd.Series):
            val = val.iloc[0]
        if pd.isna(val):
            return None
        return float(val)
    except (KeyError, IndexError, TypeError):
        return None


# ============================================================
# 回测收益统计
# ============================================================

def compute_backtest_stats(report_df: pd.DataFrame) -> dict:
    """计算回测收益统计指标。"""
    ret = report_df["return"].values
    n_years = len(ret) / 252.0

    cumulative = np.cumprod(1.0 + ret)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = cumulative / running_max - 1.0

    total_return = float(cumulative[-1] - 1.0)
    annualized_return = float((1.0 + total_return) ** (1.0 / max(n_years, 0.01)) - 1.0)
    max_drawdown = float(drawdown.min())
    sharpe = float(np.mean(ret) / (np.std(ret) + 1e-10) * np.sqrt(252))
    annual_vol = float(np.std(ret) * np.sqrt(252))

    return {
        "annualized_return": round(annualized_return, 4),
        "total_return": round(total_return, 4),
        "max_drawdown": round(max_drawdown, 4),
        "sharpe": round(sharpe, 4),
        "annual_volatility": round(annual_vol, 4),
        "n_trading_days": len(report_df),
        "n_years": round(n_years, 2),
    }
