#!/usr/bin/env python3
"""
分析模块 — IC分析、准确率分析、因子重要性分析、可视化。

v2: 新增 fund_pred_label 直接分析函数，简化 IC/准确率计算。
"""

import json
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config_loader import CommissionConfig


# ============================================================
# IC 分析
# ============================================================

def analyze_ic(
    fund_scores: pd.DataFrame,
    fund_nav: pd.DataFrame,
    fund_codes: list,
    pred_days: int,
    cache_dir: Path,
) -> dict:
    """
    计算基金因子得分与实际收益之间的 IC。

    fund_scores: 索引 (datetime, fund_code), 列 factor_score
    fund_nav: index=nav_date, columns=fund_code, values=accum_nav
    实际收益 = NAV(T+pred_days) / NAV(T+1) - 1
    """
    cache_path = cache_dir / "ic_analysis.json"
    if cache_path.exists():
        with open(cache_path, "r") as f:
            return json.load(f)

    print("  计算基金 IC/ICIR...")

    # 构建收益率
    score_dates = sorted(fund_scores.index.get_level_values("datetime").unique())
    all_dates = sorted(fund_nav.index)

    ic_records = []
    for score_date in score_dates:
        # T+1 日期（买入日）
        future_dates = [d for d in all_dates if d > score_date]
        if len(future_dates) < 2:
            continue
        t1_date = future_dates[0]  # T+1
        # T+1+pred_days 日期
        future2 = [d for d in all_dates if d >= t1_date]
        if len(future2) <= pred_days:
            continue
        tn_date = future2[pred_days]  # T+1+pred_days

        scores = fund_scores.loc[score_date] if score_date in fund_scores.index else None
        if scores is None or scores.empty:
            continue

        daily_scores = []
        daily_rets = []
        for fund, row in scores.iterrows():
            score = row["factor_score"]
            nav_t1 = _safe_nav(fund_nav, t1_date, fund)
            nav_tn = _safe_nav(fund_nav, tn_date, fund)
            if nav_t1 is not None and nav_tn is not None and nav_t1 > 0:
                ret = float(nav_tn / nav_t1 - 1.0)
                if np.isfinite(ret) and np.isfinite(score):
                    daily_scores.append(score)
                    daily_rets.append(ret)

        if len(daily_scores) >= 10:
            ic = pd.Series(daily_scores).corr(pd.Series(daily_rets), method="pearson")
            rank_ic = pd.Series(daily_scores).corr(pd.Series(daily_rets), method="spearman")
            if np.isfinite(ic) and np.isfinite(rank_ic):
                ic_records.append({
                    "datetime": score_date,
                    "IC": float(ic),
                    "Rank_IC": float(rank_ic),
                })

    ic_df = pd.DataFrame(ic_records)
    if ic_df.empty:
        result = {"IC_mean": 0, "IC_std": 0, "ICIR": 0, "error": "no valid IC"}
    else:
        result = {
            "IC_mean": round(float(ic_df["IC"].mean()), 6),
            "IC_std": round(float(ic_df["IC"].std()), 6),
            "ICIR": round(float(ic_df["IC"].mean() / (ic_df["IC"].std() + 1e-10)), 4),
            "Rank_IC_mean": round(float(ic_df["Rank_IC"].mean()), 6),
            "Rank_IC_std": round(float(ic_df["Rank_IC"].std()), 6),
            "Rank_ICIR": round(float(ic_df["Rank_IC"].mean() / (ic_df["Rank_IC"].std() + 1e-10)), 4),
            "IC_positive_ratio": round(float((ic_df["IC"] > 0).mean()), 4),
            "n_days": len(ic_df),
        }

    with open(cache_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"  已保存: {cache_path}")

    return result


def _safe_nav(nav_pivot, date, fund_code) -> Optional[float]:
    """安全获取某日某基金净值。"""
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
# v2: 基于 fund_pred_label 的 IC/准确率分析
# ============================================================

def analyze_ic_from_pred_label(
    fund_pred_label: pd.DataFrame, cache_dir: Path
) -> dict:
    """
    从 fund_pred_label (score, label) 直接计算 IC。

    fund_pred_label: 索引 (datetime, fund_code), 列 score, label
    """
    cache_path = cache_dir / "ic_analysis.json"
    if cache_path.exists():
        with open(cache_path, "r") as f:
            return json.load(f)

    print("  计算基金 IC/ICIR...")
    if fund_pred_label.empty:
        return {"IC_mean": 0, "IC_std": 0, "ICIR": 0, "error": "empty"}

    ic_records = []
    for dt, group in fund_pred_label.groupby("datetime"):
        if len(group) < 10:
            continue
        ic = group["score"].corr(group["label"], method="pearson")
        rank_ic = group["score"].corr(group["label"], method="spearman")
        if np.isfinite(ic) and np.isfinite(rank_ic):
            ic_records.append({
                "datetime": dt, "IC": float(ic), "Rank_IC": float(rank_ic),
            })

    ic_df = pd.DataFrame(ic_records)
    if ic_df.empty:
        result = {"IC_mean": 0, "IC_std": 0, "ICIR": 0, "error": "no valid IC"}
    else:
        result = {
            "IC_mean": round(float(ic_df["IC"].mean()), 6),
            "IC_std": round(float(ic_df["IC"].std()), 6),
            "ICIR": round(float(ic_df["IC"].mean() / (ic_df["IC"].std() + 1e-10)), 4),
            "Rank_IC_mean": round(float(ic_df["Rank_IC"].mean()), 6),
            "Rank_IC_std": round(float(ic_df["Rank_IC"].std()), 6),
            "Rank_ICIR": round(float(ic_df["Rank_IC"].mean() / (ic_df["Rank_IC"].std() + 1e-10)), 4),
            "IC_positive_ratio": round(float((ic_df["IC"] > 0).mean()), 4),
            "n_days": len(ic_df),
        }

    with open(cache_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"  已保存: {cache_path}")
    return result


def analyze_prediction_accuracy_from_pred_label(
    fund_pred_label: pd.DataFrame,
    quantiles: list = None,
) -> dict:
    """
    从 fund_pred_label (score, label) 计算分位数准确率。
    """
    if quantiles is None:
        quantiles = [0.9, 0.7, 0.5, 0.0]

    if fund_pred_label.empty:
        return {"error": "empty"}

    daily_stats = []
    for dt, group in fund_pred_label.groupby("datetime"):
        day_sorted = group.sort_values("score", ascending=False)
        total_n = len(day_sorted)
        day_result = {"datetime": str(dt.date()) if hasattr(dt, 'date') else str(dt)}
        for q in quantiles:
            if q == 0.0:
                subset = day_sorted
                group_name = "all"
            else:
                n_top = max(1, round(total_n * (1 - q)))
                subset = day_sorted.head(n_top)
                group_name = f"top_{round((1 - q) * 100)}%"
            accuracy = (subset["label"] > 0).mean() * 100
            day_result[group_name] = round(accuracy, 2)
        daily_stats.append(day_result)

    daily_df = pd.DataFrame(daily_stats)
    if daily_df.empty:
        return {"error": "no valid accuracy data"}

    metric_cols = [c for c in daily_df.columns if c != "datetime"]
    return {
        "overall_mean": {c: round(daily_df[c].mean(), 2) for c in metric_cols},
        "data_start": daily_df["datetime"].iloc[0] if "datetime" in daily_df.columns else "",
        "data_end": daily_df["datetime"].iloc[-1] if "datetime" in daily_df.columns else "",
        "trading_days": len(daily_df),
    }


# ============================================================
# 准确率分析
# ============================================================

def analyze_prediction_accuracy(
    fund_scores: pd.DataFrame,
    fund_nav: pd.DataFrame,
    fund_codes: list,
    pred_days: int,
) -> dict:
    """按天计算分位数预测准确率。"""
    score_dates = sorted(fund_scores.index.get_level_values("datetime").unique())
    all_dates = sorted(fund_nav.index)
    quantiles = [0.9, 0.7, 0.5, 0.0]

    daily_stats = []
    for score_date in score_dates:
        # T+1+pred_days 收益
        future = [d for d in all_dates if d > score_date]
        if len(future) < pred_days + 2:
            continue
        t1_date = future[0]
        tn_date = future[pred_days]

        scores = fund_scores.loc[score_date] if score_date in fund_scores.index else None
        if scores is None or scores.empty:
            continue

        pairs = []
        for fund, row in scores.iterrows():
            nav_t1 = _safe_nav(fund_nav, t1_date, fund)
            nav_tn = _safe_nav(fund_nav, tn_date, fund)
            if nav_t1 is not None and nav_tn is not None and nav_t1 > 0:
                ret = float(nav_tn / nav_t1 - 1.0)
                if np.isfinite(ret):
                    pairs.append({
                        "fund": fund,
                        "score": row["factor_score"],
                        "ret": ret,
                    })

        if not pairs:
            continue

        day_df = pd.DataFrame(pairs).sort_values("score", ascending=False)
        total_n = len(day_df)
        day_result = {"datetime": str(score_date.date())}
        for q in quantiles:
            if q == 0.0:
                subset = day_df
                group_name = "all"
            else:
                n_top = max(1, round(total_n * (1 - q)))
                subset = day_df.head(n_top)
                group_name = f"top_{round((1 - q) * 100)}%"

            accuracy = (subset["ret"] > 0).mean() * 100
            day_result[group_name] = round(accuracy, 2)
        daily_stats.append(day_result)

    daily_df = pd.DataFrame(daily_stats)
    if daily_df.empty:
        return {"error": "no valid accuracy data"}

    # 汇总
    metric_cols = [c for c in daily_df.columns if c != "datetime"]
    summary = daily_df[metric_cols].agg(["mean", "std", "min", "max"]).round(2)

    return {
        "overall_mean": {c: round(daily_df[c].mean(), 2) for c in metric_cols},
        "data_start": daily_df["datetime"].iloc[0] if "datetime" in daily_df.columns else "",
        "data_end": daily_df["datetime"].iloc[-1] if "datetime" in daily_df.columns else "",
        "trading_days": len(daily_df),
        "summary": summary.to_dict(),
    }


# ============================================================
# 因子重要性
# ============================================================

FEATURE_158 = [
    'KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2',
    'OPEN0', 'HIGH0', 'LOW0', 'VWAP0', 'ROC5', 'ROC10', 'ROC20', 'ROC30', 'ROC60',
    'MA5', 'MA10', 'MA20', 'MA30', 'MA60', 'STD5', 'STD10', 'STD20', 'STD30', 'STD60',
    'BETA5', 'BETA10', 'BETA20', 'BETA30', 'BETA60', 'RSQR5', 'RSQR10', 'RSQR20',
    'RSQR30', 'RSQR60', 'RESI5', 'RESI10', 'RESI20', 'RESI30', 'RESI60', 'MAX5',
    'MAX10', 'MAX20', 'MAX30', 'MAX60', 'MIN5', 'MIN10', 'MIN20', 'MIN30', 'MIN60',
    'QTLU5', 'QTLU10', 'QTLU20', 'QTLU30', 'QTLU60', 'QTLD5', 'QTLD10', 'QTLD20',
    'QTLD30', 'QTLD60', 'RANK5', 'RANK10', 'RANK20', 'RANK30', 'RANK60', 'RSV5',
    'RSV10', 'RSV20', 'RSV30', 'RSV60', 'IMAX5', 'IMAX10', 'IMAX20', 'IMAX30',
    'IMAX60', 'IMIN5', 'IMIN10', 'IMIN20', 'IMIN30', 'IMIN60', 'IMXD5', 'IMXD10',
    'IMXD20', 'IMXD30', 'IMXD60', 'CORR5', 'CORR10', 'CORR20', 'CORR30', 'CORR60',
    'CORD5', 'CORD10', 'CORD20', 'CORD30', 'CORD60', 'CNTP5', 'CNTP10', 'CNTP20',
    'CNTP30', 'CNTP60', 'CNTN5', 'CNTN10', 'CNTN20', 'CNTN30', 'CNTN60', 'CNTD5',
    'CNTD10', 'CNTD20', 'CNTD30', 'CNTD60', 'SUMP5', 'SUMP10', 'SUMP20', 'SUMP30',
    'SUMP60', 'SUMN5', 'SUMN10', 'SUMN20', 'SUMN30', 'SUMN60', 'SUMD5', 'SUMD10',
    'SUMD20', 'SUMD30', 'SUMD60', 'VMA5', 'VMA10', 'VMA20', 'VMA30', 'VMA60',
    'VSTD5', 'VSTD10', 'VSTD20', 'VSTD30', 'VSTD60', 'WVMA5', 'WVMA10', 'WVMA20',
    'WVMA30', 'WVMA60', 'VSUMP5', 'VSUMP10', 'VSUMP20', 'VSUMP30', 'VSUMP60',
    'VSUMN5', 'VSUMN10', 'VSUMN20', 'VSUMN30', 'VSUMN60', 'VSUMD5', 'VSUMD10',
    'VSUMD20', 'VSUMD30', 'VSUMD60', 'LABEL0',
]


def analyze_factor_importance(model, model_cfg: dict, model_name: str, cache_dir: Path) -> pd.DataFrame:
    """从树模型提取因子重要性。"""
    cache_path = cache_dir / "factor_importance.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)

    print("  计算因子重要性...")
    try:
        if model_name in ("LightGBM", "XGBoost", "CatBoost"):
            importances = _tree_importance(model, model_name)
        else:
            return pd.DataFrame({"feature_name": [], "importance": []})

        feature_names = FEATURE_158[:-1]  # 去掉 LABEL0
        n = min(len(feature_names), len(importances))
        imp_df = pd.DataFrame({
            "feature_name": [feature_names[i] for i in range(n)],
            "importance": importances[:n],
        }).sort_values("importance", ascending=False)

        total = imp_df["importance"].sum()
        if total > 0:
            imp_df["importance"] = imp_df["importance"] / total
        imp_df.to_csv(cache_path, index=False)
        return imp_df
    except Exception as e:
        print(f"  [警告] 因子重要性计算失败: {e}")
        return pd.DataFrame({"feature_name": [], "importance": []})


def _tree_importance(model, model_name: str) -> np.ndarray:
    """树模型内置特征重要性。"""
    if model_name == "XGBoost":
        imp = model.get_feature_importance()
        return np.asarray(imp.values if hasattr(imp, "values") else imp, dtype=float).flatten()
    else:  # LightGBM
        return np.asarray(model.model.feature_importance(), dtype=float).flatten()


# ============================================================
# 可视化
# ============================================================

def plot_factor_bar(imp_df: pd.DataFrame, model_name: str, cache_dir: Path, top_n: int = 20):
    """因子重要性柱状图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    data = imp_df.head(top_n).copy().iloc[::-1]
    fig, ax = plt.subplots(figsize=(12, 8))

    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(data)))
    bars = ax.barh(range(len(data)), data["importance"].values, color=colors, edgecolor="white", height=0.7)

    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(data["feature_name"].values, fontsize=9)
    ax.set_xlabel("重要性（归一化）", fontsize=11)
    ax.set_title(f"{model_name} - 因子重要性排名 (Top {top_n})", fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    chart_path = cache_dir / "factor_importance.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  因子重要性图已保存: {chart_path}")


def plot_cumulative_return(
    report_df: pd.DataFrame, model_name: str, cache_dir: Path,
    commission: CommissionConfig,
):
    """累计收益走势图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import matplotlib.dates as mdates

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cum_ret = (1 + report_df["return"]).cumprod()
    if not isinstance(cum_ret.index, pd.DatetimeIndex):
        cum_ret.index = pd.to_datetime(cum_ret.index)

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(cum_ret.index, cum_ret.values, label=model_name, linewidth=1.8, color="#E74C3C")

    ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.5)
    fee_label = f"已扣除手续费 (买入{commission.open_cost*100:.2f}% + 卖出{commission.close_cost*100:.2f}%)"
    ax.set_title(f"{model_name} 基金组合累计收益\n{fee_label}", fontsize=14, fontweight="bold")
    ax.set_ylabel("净值", fontsize=11)
    ax.set_xlabel("日期", fontsize=11)
    ax.legend(fontsize=11, loc="upper left")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(True, alpha=0.3)

    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()

    chart_path = cache_dir / "cumulative_return.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  累计收益图已保存: {chart_path}")
