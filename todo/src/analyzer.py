#!/usr/bin/env python3
"""分析模块 —— IC/IC衰减/准确率/因子重要性/回测统计/跨模型对比/可视化。"""

import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import FEATURE_158, ensure_dir


# ============================================================
# 预测准确率分析
# ============================================================

def daily_accuracy_by_quantile(
    df: pd.DataFrame, quantiles: list = None
) -> pd.DataFrame:
    """按天统计不同分位数组的正确率。"""
    if quantiles is None:
        quantiles = [0.9, 0.7, 0.5, 0.0]

    result = []
    for date, day_data in df.groupby("datetime"):
        day_sorted = day_data.sort_values("score", ascending=False)
        total_n = len(day_sorted)
        day_result = {"datetime": date}
        for q in quantiles:
            if q == 0.0:
                subset = day_sorted
                group_name = "all"
            else:
                n_top = round(total_n * (1 - q))
                if n_top == 0:
                    continue
                subset = day_sorted.head(n_top)
                group_name = f"top_{round((1 - q) * 100)}%"
            accuracy = subset["correct"].mean() * 100
            day_result[group_name] = round(accuracy, 2)
        result.append(day_result)
    return pd.DataFrame(result)


def analyze_prediction_accuracy(pred_label: pd.DataFrame) -> dict:
    """预测准确率完整分析，返回汇总统计。"""
    df = pred_label.copy()
    df["correct"] = (df["score"] * df["label"]) > 0

    daily_stats = daily_accuracy_by_quantile(df)
    summary = daily_stats.drop("datetime", axis=1).agg(["mean", "std", "min", "max"])

    dt_idx = df.index.get_level_values("datetime")

    return {
        "daily_stats": daily_stats,
        "summary": summary.round(2),
        "overall_mean": daily_stats.drop("datetime", axis=1).mean().to_dict(),
        "data_start": str(dt_idx.min()),
        "data_end": str(dt_idx.max()),
        "trading_days": int(dt_idx.nunique()),
        "stock_count": int(df.index.get_level_values("instrument").nunique()),
    }


# ============================================================
# IC 分析
# ============================================================

def analyze_ic(pred_label: pd.DataFrame, cache_dir: Path) -> dict:
    """计算 IC 序列和统计指标。"""
    cache_path = cache_dir / "ic_analysis.json"
    if cache_path.exists():
        print(f"  [缓存] 加载IC分析: {cache_path}")
        with open(cache_path, "r") as f:
            return json.load(f)

    print("  计算IC/ICIR...")
    ic_series = []
    for date, group in pred_label.groupby("datetime"):
        if len(group) < 10:
            continue
        ic_series.append({
            "datetime": date,
            "IC": group["score"].corr(group["label"], method="pearson"),
            "Rank_IC": group["score"].corr(group["label"], method="spearman"),
        })

    ic_df = pd.DataFrame(ic_series)
    result = {
        "IC_mean": round(float(ic_df["IC"].mean()), 6),
        "IC_std": round(float(ic_df["IC"].std()), 6),
        "ICIR": round(
            float(ic_df["IC"].mean() / (ic_df["IC"].std() + 1e-10)), 4
        ),
        "Rank_IC_mean": round(float(ic_df["Rank_IC"].mean()), 6),
        "Rank_IC_std": round(float(ic_df["Rank_IC"].std()), 6),
        "Rank_ICIR": round(
            float(ic_df["Rank_IC"].mean() / (ic_df["Rank_IC"].std() + 1e-10)), 4
        ),
        "IC_positive_ratio": round(float((ic_df["IC"] > 0).mean()), 4),
        "IC_series": [
            {"date": str(r["datetime"]), "ic": round(float(r["IC"]), 6),
             "rank_ic": round(float(r["Rank_IC"]), 6)}
            for r in ic_series
        ],
    }

    with open(cache_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"  已保存: {cache_path}")
    return result


# ============================================================
# IC 衰减曲线分析
# ============================================================

def analyze_ic_decay(
    pred_label: pd.DataFrame, instruments: list, pred_days: int, cache_dir: Path
) -> dict:
    """计算 IC 衰减曲线 —— 模型预测对不同持有期的 IC。"""
    cache_path = cache_dir / "ic_decay.json"
    chart_path = cache_dir / "ic_decay.png"

    if cache_path.exists() and chart_path.exists():
        print(f"  [缓存] 加载IC衰减分析: {cache_path}")
        with open(cache_path, "r") as f:
            return json.load(f)

    print("  计算IC衰减曲线...")
    horizons = [1, 2, 3, 5, 10, 15, 20]

    try:
        from qlib.data import D
        import pandas.tseries.offsets as offsets

        dates = pred_label.index.get_level_values("datetime")
        data_start = dates.min().strftime("%Y-%m-%d")
        data_end = dates.max().strftime("%Y-%m-%d")
        buf_end = pd.Timestamp(data_end) + offsets.BDay(max(horizons) + 10)
        buf_end_str = buf_end.strftime("%Y-%m-%d")

        close_df = D.features(
            instruments, ["$close"],
            start_time=data_start, end_time=buf_end_str
        )
        if close_df.empty:
            print("  [警告] 无法获取收盘价数据，跳过IC衰减分析")
            return {}

        close_pivot = close_df["$close"].unstack("instrument")

        scores = pred_label[["score"]].copy()
        ret_cols = {}
        for h in horizons:
            col = f"ret_{h}d"
            ret_h = close_pivot.shift(-(h + 1)) / close_pivot.shift(-1) - 1
            ret_h = ret_h.stack().rename(col)
            ret_cols[h] = ret_h

        analysis_df = scores.copy()
        for h in horizons:
            analysis_df = analysis_df.join(ret_cols[h], how="inner", rsuffix="")

        ic_decay = {
            "horizons": horizons,
            "ic_mean": [], "ic_std": [],
            "rank_ic_mean": [], "rank_ic_std": [],
            "pred_days": pred_days,
        }

        for h in horizons:
            col = f"ret_{h}d"
            daily_ic = (
                analysis_df.groupby("datetime")
                .apply(lambda g: g["score"].corr(g[col], method="pearson"))
                .dropna()
            )
            daily_rank_ic = (
                analysis_df.groupby("datetime")
                .apply(lambda g: g["score"].corr(g[col], method="spearman"))
                .dropna()
            )
            ic_decay["ic_mean"].append(round(float(daily_ic.mean()), 6))
            ic_decay["ic_std"].append(round(float(daily_ic.std()), 6))
            ic_decay["rank_ic_mean"].append(round(float(daily_rank_ic.mean()), 6))
            ic_decay["rank_ic_std"].append(round(float(daily_rank_ic.std()), 6))

        with open(cache_path, "w") as f:
            json.dump(ic_decay, f, indent=2)
        print(f"  已保存: {cache_path}")

        _plot_ic_decay(ic_decay, chart_path)
        print(f"  IC衰减图已保存: {chart_path}")
        return ic_decay

    except Exception as e:
        print(f"  [警告] IC衰减分析失败: {e}")
        traceback.print_exc()
        return {}


def _plot_ic_decay(ic_decay: dict, output_path: Path) -> None:
    """绘制 IC 衰减曲线图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    horizons = ic_decay["horizons"]
    ic_mean = np.array(ic_decay["ic_mean"])
    ic_std = np.array(ic_decay["ic_std"])
    rank_ic_mean = np.array(ic_decay["rank_ic_mean"])
    rank_ic_std = np.array(ic_decay["rank_ic_std"])
    pred_days = ic_decay.get("pred_days", 1)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(horizons, ic_mean, "o-", color="#E74C3C", linewidth=2,
            markersize=8, label="Pearson IC")
    ax.fill_between(horizons, ic_mean - ic_std, ic_mean + ic_std,
                    color="#E74C3C", alpha=0.15)
    ax.plot(horizons, rank_ic_mean, "s--", color="#3498DB", linewidth=2,
            markersize=8, label="Rank IC")
    ax.fill_between(horizons, rank_ic_mean - rank_ic_std, rank_ic_mean + rank_ic_std,
                    color="#3498DB", alpha=0.15)

    if pred_days in horizons:
        idx = horizons.index(pred_days)
        ax.annotate(
            f"训练周期\n(pred_days={pred_days})",
            xy=(pred_days, ic_mean[idx]),
            xytext=(pred_days + 2, ic_mean[idx] + 0.002),
            arrowprops=dict(arrowstyle="->", color="gray"),
            fontsize=9, color="gray",
        )

    ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("持有期（交易日）", fontsize=12)
    ax.set_ylabel("IC", fontsize=12)
    ax.set_title(
        f"IC 衰减曲线 (训练 pred_days={pred_days})\n模型预测能力随持有期延长而衰减",
        fontsize=14, fontweight="bold",
    )
    ax.set_xticks(horizons)
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 回测收益统计
# ============================================================

def compute_backtest_stats(report_normal_df: pd.DataFrame) -> dict:
    """计算回测收益统计指标。"""
    ret = report_normal_df["return"]
    bench_ret = report_normal_df.get("bench", pd.Series(0.0, index=ret.index))
    n_years = len(report_normal_df) / 252

    return {
        "annualized_return": round(
            float((1 + ret).prod() ** (1 / max(n_years, 0.01)) - 1), 4
        ),
        "max_drawdown": round(
            float((ret.cumsum() - ret.cumsum().cummax()).min()), 4
        ),
        "sharpe": round(
            float(ret.mean() / (ret.std() + 1e-10) * np.sqrt(252)), 4
        ),
        "excess_return": round(
            float(
                (1 + ret).prod() ** (1 / max(n_years, 0.01))
                - (1 + bench_ret).prod() ** (1 / max(n_years, 0.01))
            ),
            4,
        ),
        "total_return": round(float((1 + ret).prod() - 1), 4),
    }


# ============================================================
# 因子重要性分析
# ============================================================

def _get_feature_names_from_config(model_cfg: dict) -> list:
    """从模型配置推断特征名列表。"""
    ds_class = model_cfg.get("dataset", {}).get("class", "DatasetH")

    if ds_class in ("TSDatasetH", "MTSDatasetH"):
        extra = model_cfg.get("dataset", {}).get("extra_handler_kwargs", {})
        infer_procs = extra.get("infer_processors", [])
        for proc in infer_procs:
            if isinstance(proc, dict) and proc.get("class") == "FilterCol":
                col_list = proc.get("kwargs", {}).get("col_list", [])
                if col_list:
                    return list(col_list)
        return FEATURE_158[:20]  # fallback: 前20个
    else:
        return FEATURE_158[:-1]  # 去掉 LABEL0


def analyze_factor_importance(
    model, model_cfg: dict, model_name: str, cache_dir: Path
) -> pd.DataFrame:
    """因子重要性分析（树模型/Linear/DoubleEnsemble/深度学习）。"""
    cache_path = cache_dir / "factor_importance.csv"
    chart_path = cache_dir / "factor_importance.png"
    if cache_path.exists() and chart_path.exists():
        print(f"  [缓存] 加载因子重要性: {cache_path}")
        return pd.read_csv(cache_path)

    print("  计算因子重要性...")
    feature_names = _get_feature_names_from_config(model_cfg)
    print(f"  特征数: {len(feature_names)}")

    TREE_MODELS = {"LightGBM", "XGBoost", "CatBoost"}

    try:
        if model_name in TREE_MODELS:
            imp_df = _tree_importance(model, feature_names, model_name)
        elif model_name == "Linear":
            imp_df = _linear_importance(model, feature_names)
        elif model_name == "DoubleEnsemble":
            imp_df = _double_ensemble_importance(model, feature_names)
        else:
            imp_df = _pytorch_weight_importance(model, feature_names)

        if imp_df.empty:
            print("  [警告] 因子重要性为空")
            return imp_df

        total = imp_df["importance"].sum()
        if total > 0:
            imp_df["importance"] = imp_df["importance"] / total

        imp_df.to_csv(cache_path, index=False)
        print(f"  已保存: {cache_path}")
        return imp_df
    except Exception as e:
        print(f"  [警告] 因子重要性计算失败: {e}")
        traceback.print_exc()
        return pd.DataFrame({"feature_name": [], "importance": []})


def _tree_importance(model, feature_names: list, model_name: str) -> pd.DataFrame:
    """树模型: 内置特征重要性。"""
    if model_name == "CatBoost":
        importances = model.get_feature_importance()
    elif model_name == "XGBoost":
        imp = model.get_feature_importance()
        importances = imp.values if hasattr(imp, "values") else imp
    else:  # LightGBM
        importances = model.model.feature_importance()

    importances = np.asarray(importances, dtype=float).flatten()
    n = min(len(feature_names), len(importances))
    return pd.DataFrame({
        "feature_name": [feature_names[i] for i in range(n)],
        "importance": importances[:n],
    }).sort_values("importance", ascending=False)


def _linear_importance(model, feature_names: list) -> pd.DataFrame:
    """线性模型: |coefficients|。"""
    coef = None
    if hasattr(model, 'coef_'):
        coef = np.abs(model.coef_).flatten()
    elif hasattr(model, 'model') and hasattr(model.model, 'coef_'):
        coef = np.abs(model.model.coef_).flatten()

    if coef is None:
        return pd.DataFrame({"feature_name": [], "importance": []})

    n = min(len(feature_names), len(coef))
    return pd.DataFrame({
        "feature_name": [feature_names[i] for i in range(n)],
        "importance": coef[:n],
    }).sort_values("importance", ascending=False)


def _double_ensemble_importance(model, feature_names: list) -> pd.DataFrame:
    """DoubleEnsemble: N 个 LGBM 模型的平均 importance。"""
    ensemble = getattr(model, 'ensemble', None) or getattr(model, 'sub_models', None)
    if not ensemble:
        return pd.DataFrame({"feature_name": [], "importance": []})

    sub_features = getattr(model, 'sub_features', None) or []
    n_feat = len(feature_names)
    name_to_idx = {name: i for i, name in enumerate(feature_names)}

    full_imps = []
    for k, sub in enumerate(ensemble):
        if hasattr(sub, 'feature_importance'):
            imp = np.asarray(sub.feature_importance(), dtype=float).flatten()
        elif hasattr(sub, 'model') and hasattr(sub.model, 'feature_importance'):
            imp = np.asarray(sub.model.feature_importance(), dtype=float).flatten()
        else:
            continue

        if k < len(sub_features):
            sf = sub_features[k]
            if isinstance(sf, pd.Index):
                sf = list(sf)
        else:
            sf = feature_names[:len(imp)]

        full_imp = np.zeros(n_feat, dtype=float)
        for j, fname in enumerate(sf):
            if j < len(imp) and fname in name_to_idx:
                full_imp[name_to_idx[fname]] = imp[j]
        full_imps.append(full_imp)

    if not full_imps:
        return pd.DataFrame({"feature_name": [], "importance": []})

    avg_imp = np.mean(full_imps, axis=0)
    return pd.DataFrame({
        "feature_name": feature_names,
        "importance": avg_imp,
    }).sort_values("importance", ascending=False)


def _find_torch_model(model):
    """查找模型内部的 PyTorch 模型实例。"""
    import torch.nn as nn

    if isinstance(model, nn.Module):
        return model

    for attr in ['pt_model', 'model', '_model', 'gru_model', 'lstm_model',
                 '_lstm_model', 'fore_model', 'weight_model', 'tra_model',
                 'pt_model_arch']:
        obj = getattr(model, attr, None)
        if isinstance(obj, nn.Module):
            return obj

    for attr_name in dir(model):
        if attr_name.startswith('_'):
            continue
        try:
            obj = getattr(model, attr_name)
            if isinstance(obj, nn.Module):
                return obj
        except Exception:
            pass
    return None


def _pytorch_weight_importance(model, feature_names: list) -> pd.DataFrame:
    """从 PyTorch 模型第一层权重提取特征重要性。"""
    import torch.nn as nn

    pt = _find_torch_model(model)
    if pt is None:
        return pd.DataFrame({"feature_name": [], "importance": []})

    importances = None
    for _name, module in pt.named_modules():
        if isinstance(module, nn.Linear):
            w = module.weight.detach().cpu().numpy()
            importances = np.abs(w).sum(axis=0)
            break
        elif isinstance(module, (nn.LSTM, nn.GRU)):
            w = module.weight_ih_l0.detach().cpu().numpy()
            importances = np.abs(w).sum(axis=0)
            break
        elif isinstance(module, nn.Conv1d):
            w = module.weight.detach().cpu().numpy()
            importances = np.abs(w).sum(axis=(0, 2))
            break

    if importances is None:
        return pd.DataFrame({"feature_name": [], "importance": []})

    n = min(len(feature_names), len(importances))
    return pd.DataFrame({
        "feature_name": [feature_names[i] for i in range(n)],
        "importance": importances[:n],
    }).sort_values("importance", ascending=False)


def _plot_factor_bar(imp_df: pd.DataFrame, model_name: str, output_path: Path,
                     top_n: int = 20):
    """绘制因子重要性排名柱状图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    data = imp_df.head(top_n).copy()
    data = data.iloc[::-1]

    fig, ax = plt.subplots(figsize=(12, 8))

    feature_labels = []
    for name in data["feature_name"]:
        if name in FEATURE_158:
            idx = FEATURE_158.index(name)
            feature_labels.append(f"[{idx}] {name}")
        else:
            feature_labels.append(str(name))

    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(data)))
    bars = ax.barh(range(len(data)), data["importance"].values,
                   color=colors, edgecolor="white", height=0.7)

    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(feature_labels, fontsize=9)
    ax.set_xlabel("重要性（归一化）", fontsize=11)
    ax.set_title(f"{model_name} - 因子重要性排名 (Top {top_n})",
                 fontsize=14, fontweight="bold")

    for bar, val in zip(bars, data["importance"].values):
        ax.text(bar.get_width() + bar.get_width() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=7)

    ax.set_xlim(0, data["importance"].max() * 1.18)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  因子重要性图已保存: {output_path}")


# ============================================================
# 跨模型对比
# ============================================================

def compare_models(all_results: list, cache_dir: Path) -> pd.DataFrame:
    """横向对比所有 (模型, 因子库) 组合的预测准确率和回测表现。"""
    print(f"\n\n{'=' * 70}")
    print("  多模型 × 多因子库对比分析报告")
    print(f"{'=' * 70}")

    comp_dir = ensure_dir(cache_dir / "comparison")

    rows = []
    for r in all_results:
        acc = r["accuracy"]
        bt = r["backtest"]
        rows.append({
            "模型": r["model_name"],
            "因子库": r.get("factor_key", ""),          # ← 新增：区分 Alpha158 / Alpha158_101
            "pred_days": r.get("pred_days", 1),
            "IC均值": r["ic"]["IC_mean"],
            "ICIR": r["ic"]["ICIR"],
            "Rank_IC均值": r["ic"]["Rank_IC_mean"],
            "Rank_ICIR": r["ic"]["Rank_ICIR"],
            "IC胜率": r["ic"]["IC_positive_ratio"],
            "Top10%准确率(%)": round(acc["overall_mean"].get("top_10%", 0), 2),
            "Top30%准确率(%)": round(acc["overall_mean"].get("top_30%", 0), 2),
            "Top50%准确率(%)": round(acc["overall_mean"].get("top_50%", 0), 2),
            "全部准确率(%)": round(acc["overall_mean"].get("all", 0), 2),
            "年化收益": bt["annualized_return"],
            "夏普比率": bt["sharpe"],
            "最大回撤": bt["max_drawdown"],
            "超额收益": bt["excess_return"],
            "总收益": bt["total_return"],
        })

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(comp_dir / "model_comparison.csv", index=False)
    print("\n", comp_df.to_string(index=False))
    print(f"\n对比报告已保存: {comp_dir / 'model_comparison.csv'}")

    if len(comp_df) > 0:
        print("\n  ── 综合评价 ──")
        print(f"  最佳预测能力(ICIR):       {comp_df.loc[comp_df['ICIR'].idxmax(), '模型']}"
              f" ({comp_df.loc[comp_df['ICIR'].idxmax(), '因子库']})")
        print(f"  最佳风险调整收益(Sharpe):  {comp_df.loc[comp_df['夏普比率'].idxmax(), '模型']}"
              f" ({comp_df.loc[comp_df['夏普比率'].idxmax(), '因子库']})")
        print(f"  最佳高分准确率(Top10%):    {comp_df.loc[comp_df['Top10%准确率(%)'].idxmax(), '模型']}"
              f" ({comp_df.loc[comp_df['Top10%准确率(%)'].idxmax(), '因子库']})")

    with open(comp_dir / "all_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str, ensure_ascii=False)

    return comp_df


# ============================================================
# 跨模型因子重要性综合分析
# ============================================================

def analyze_cross_model_factors(all_results: list, cache_dir: Path):
    """跨模型因子重要性综合分析，结果存入 cache_dir/comparison/。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    comp_dir = ensure_dir(cache_dir / "comparison")

    # ── 1. 收集所有 (模型,因子库) 的因子重要性 ──
    model_factors = {}
    for r in all_results:
        fi = r.get("factor_importance", [])
        if not fi:
            continue
        key = f"{r['model_name']}({r.get('factor_key', '')})"
        model_factors[key] = {item["feature_name"]: item["importance"] for item in fi}

    if len(model_factors) < 2:
        print("  [因子综合分析] 组合数不足(<2)，跳过")
        return

    # ── 2. 构建统一的因子×模型矩阵 ──
    all_factor_names = set()
    for mf in model_factors.values():
        all_factor_names.update(mf.keys())
    all_factor_names = sorted(all_factor_names)
    model_names = sorted(model_factors.keys())

    matrix = pd.DataFrame(0.0, index=all_factor_names, columns=model_names)
    for mname, mf in model_factors.items():
        for fname, imp in mf.items():
            if fname in matrix.index:
                matrix.loc[fname, mname] = imp

    # ── 3. 计算共识统计 ──
    stats = pd.DataFrame(index=all_factor_names)
    stats["avg_importance"] = matrix.mean(axis=1)
    stats["std_importance"] = matrix.std(axis=1)
    stats["cv"] = stats["std_importance"] / (stats["avg_importance"] + 1e-10)
    stats["nonzero_models"] = (matrix > 0).sum(axis=1)
    stats["rank_avg"] = stats["avg_importance"].rank(ascending=False)
    stats = stats.sort_values("avg_importance", ascending=False)

    stats["consensus_score"] = stats["avg_importance"] / (stats["cv"] + 0.1)
    stats["consensus_rank"] = stats["consensus_score"].rank(ascending=False)

    stats.to_csv(comp_dir / "factor_consensus.csv")
    print(f"  因子共识分析已保存: {comp_dir / 'factor_consensus.csv'}")

    # ── 4. 各模型 Top10 因子汇总 ──
    top10_rows = []
    for mname in model_names:
        col = matrix[mname].sort_values(ascending=False).head(10)
        for rank, (fname, imp) in enumerate(col.items()):
            top10_rows.append({
                "模型": mname, "排名": rank + 1,
                "因子": fname, "重要性": round(imp, 6),
            })
    top10_df = pd.DataFrame(top10_rows)
    top10_df.to_csv(comp_dir / "factor_top10_by_model.csv", index=False)
    print(f"  各模型Top10因子已保存: {comp_dir / 'factor_top10_by_model.csv'}")

    # ── 5. 共识因子柱状图 ──
    top_consensus = stats.head(20)
    fig, ax = plt.subplots(figsize=(12, 8))
    data = top_consensus.iloc[::-1]
    labels = []
    for name in data.index:
        if name in FEATURE_158:
            labels.append(f"[{FEATURE_158.index(name)}] {name}")
        else:
            labels.append(str(name))

    colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(data)))
    bars = ax.barh(range(len(data)), data["avg_importance"].values,
                   color=colors, edgecolor="white", height=0.7)
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("平均重要性（跨模型）", fontsize=11)
    ax.set_title("因子重要性跨模型共识 Top 20\n(按所有组合平均重要性排名)",
                 fontsize=14, fontweight="bold")
    for bar, val in zip(bars, data["avg_importance"].values):
        ax.text(bar.get_width() + bar.get_width() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=7)
    ax.set_xlim(0, data["avg_importance"].max() * 1.18)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    chart = comp_dir / "factor_consensus_top20.png"
    fig.savefig(chart, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  共识因子图已保存: {chart}")

    # ── 6. 热力图：Top20因子 × 所有模型 ──
    top20 = stats.head(20).index.tolist()
    heatmap_data = matrix.loc[top20, model_names]

    fig, ax = plt.subplots(figsize=(max(12, len(model_names) * 1.1),
                                    max(7, len(top20) * 0.35)))
    im = ax.imshow(heatmap_data.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(model_names, rotation=45, ha="right")
    ax.set_yticks(range(len(top20)))
    y_labels = []
    for name in top20:
        if name in FEATURE_158:
            y_labels.append(f"[{FEATURE_158.index(name)}] {name}")
        else:
            y_labels.append(name)
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_title("各组合 Top20 共识因子重要性热力图", fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax, label="重要性（归一化）")
    plt.tight_layout()
    chart = comp_dir / "factor_importance_heatmap.png"
    fig.savefig(chart, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  因子重要性热力图已保存: {chart}")

    # ── 7. 组合间因子重要性相关性 ──
    if len(model_names) >= 3:
        corr = matrix[model_names].corr()
        fig, ax = plt.subplots(figsize=(max(8, len(model_names) * 0.8),
                                        max(7, len(model_names) * 0.7)))
        im = ax.imshow(corr.values, cmap="RdYlBu_r", aspect="auto", vmin=-1, vmax=1)
        ax.set_xticks(range(len(model_names)))
        ax.set_xticklabels(model_names, rotation=45, ha="right")
        ax.set_yticks(range(len(model_names)))
        ax.set_yticklabels(model_names)
        ax.set_title("组合间因子重要性相关性\n(Pearson相关，值越高表示因子偏好越相似)",
                     fontsize=13, fontweight="bold")
        for i in range(len(model_names)):
            for j in range(len(model_names)):
                ax.text(j, i, f'{corr.iloc[i, j]:.2f}',
                        ha='center', va='center', fontsize=7)
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        chart = comp_dir / "factor_model_correlation.png"
        fig.savefig(chart, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  组合因子相关性图已保存: {chart}")

    print("  跨模型因子综合分析完成!")


# ============================================================
# 可视化
# ============================================================

def visualize_comparison(comp_df: pd.DataFrame, cache_dir: Path):
    """生成模型性能对比图表。"""
    print(f"\n\n{'=' * 70}")
    print("  生成可视化对比图表")
    print(f"{'=' * 70}")

    comp_dir = ensure_dir(cache_dir / "comparison")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        # 用 "模型(因子库)" 作为标签，避免不同因子库同名模型混淆
        labels = comp_df.apply(
            lambda r: f"{r['模型']}({r['因子库']})", axis=1
        ).tolist()
        n = len(labels)
        colors = plt.cm.Set2(np.linspace(0, 1, n))

        # ── 图1: 综合性能面板 ──
        fig, axes = plt.subplots(2, 2, figsize=(max(14, n * 0.5), 11))
        fig.suptitle("多模型 × 多因子库性能对比", fontsize=16, fontweight="bold")

        ax = axes[0, 0]
        bars = ax.bar(range(n), comp_df["ICIR"], color=colors, edgecolor="white")
        ax.set_title("预测能力 (ICIR)", fontsize=12)
        ax.set_ylabel("ICIR")
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        for bar, val in zip(bars, comp_df["ICIR"]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=7)

        ax = axes[0, 1]
        bars = ax.bar(range(n), comp_df["夏普比率"], color=colors, edgecolor="white")
        ax.set_title("风险调整收益 (Sharpe)", fontsize=12)
        ax.set_ylabel("Sharpe")
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        for bar, val in zip(bars, comp_df["夏普比率"]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=7)

        ax = axes[1, 0]
        bars = ax.bar(range(n), comp_df["Top10%准确率(%)"], color=colors, edgecolor="white")
        ax.set_title("Top10% 预测准确率", fontsize=12)
        ax.set_ylabel("准确率 (%)")
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        for bar, val in zip(bars, comp_df["Top10%准确率(%)"]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=7)

        ax = axes[1, 1]
        for i in range(n):
            ax.scatter(comp_df.iloc[i]["最大回撤"], comp_df.iloc[i]["年化收益"],
                       color=colors[i], s=120, label=labels[i], edgecolors='black')
        ax.set_title("年化收益 vs 最大回撤", fontsize=12)
        ax.set_xlabel("最大回撤")
        ax.set_ylabel("年化收益")
        ax.legend(fontsize=6, loc='best')
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)

        plt.tight_layout()
        chart1 = comp_dir / "model_comparison_panel.png"
        fig.savefig(chart1, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  综合面板图已保存: {chart1}")

        # ── 图2: 预测指标对比 ──
        fig, axes = plt.subplots(1, 2, figsize=(max(13, n * 0.5), 5))
        x = np.arange(n)
        width = 0.35
        ax = axes[0]
        ax.bar(x - width/2, comp_df["IC均值"], width, label="Pearson IC",
               color="#5B9BD5", edgecolor="white")
        ax.bar(x + width/2, comp_df["Rank_IC均值"], width, label="Rank IC",
               color="#ED7D31", edgecolor="white")
        ax.set_title("IC 均值对比", fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.legend()

        ax = axes[1]
        ax.plot(range(n), comp_df["Top10%准确率(%)"], 'o-', label="Top10%", color="#E74C3C", linewidth=2)
        ax.plot(range(n), comp_df["Top30%准确率(%)"], 's-', label="Top30%", color="#3498DB", linewidth=2)
        ax.plot(range(n), comp_df["全部准确率(%)"], '^-', label="全部", color="#2ECC71", linewidth=2)
        ax.set_title("分层预测准确率", fontsize=12)
        ax.set_ylabel("准确率 (%)")
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.legend()

        plt.tight_layout()
        chart2 = comp_dir / "model_prediction_metrics.png"
        fig.savefig(chart2, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  预测指标图已保存: {chart2}")

        print("  可视化完成!")

    except Exception as e:
        print(f"  可视化生成失败: {e}")
        traceback.print_exc()


# ============================================================
# 累计收益走势图
# ============================================================

def plot_single_cumulative_return(
    report_df: pd.DataFrame, model_name: str, factor_key: str, m_cache: Path,
    open_cost: float = 0.0005, close_cost: float = 0.0015
):
    """为单个 (模型,因子库) 绘制累计收益走势图（含 benchmark 对比）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import matplotlib.dates as mdates

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cum_ret = (1 + report_df["return"]).cumprod()
    cum_bench = (1 + report_df["bench"]).cumprod()

    if not isinstance(cum_ret.index, pd.DatetimeIndex):
        cum_ret.index = pd.to_datetime(cum_ret.index)
        cum_bench.index = pd.to_datetime(cum_bench.index)

    title_name = f"{model_name} ({factor_key})"
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(cum_ret.index, cum_ret.values, label=title_name, linewidth=1.8, color="#E74C3C")
    ax.plot(cum_bench.index, cum_bench.values, label="沪深300", linewidth=1.5,
            color="#3498DB", linestyle="--", alpha=0.8)

    ax.fill_between(cum_ret.index, cum_ret.values, cum_bench.values,
                    where=(cum_ret.values >= cum_bench.values),
                    color="#E74C3C", alpha=0.08, interpolate=True)
    ax.fill_between(cum_ret.index, cum_ret.values, cum_bench.values,
                    where=(cum_ret.values < cum_bench.values),
                    color="#3498DB", alpha=0.08, interpolate=True)

    ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.5)
    fee_label = f"已扣除手续费 (买入{open_cost*100:.2f}% + 卖出{close_cost*100:.2f}%)"
    ax.set_title(f"{title_name} 累计收益走势\n{fee_label}", fontsize=14, fontweight="bold")
    ax.set_ylabel("净值", fontsize=11)
    ax.set_xlabel("日期", fontsize=11)
    ax.legend(fontsize=11, loc="upper left")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    final_model = cum_ret.iloc[-1]
    final_bench = cum_bench.iloc[-1]
    ax.annotate(f"{title_name}: {final_model:.3f}",
                xy=(cum_ret.index[-1], final_model),
                xytext=(10, 10), textcoords="offset points",
                fontsize=10, color="#E74C3C", fontweight="bold")
    ax.annotate(f"沪深300: {final_bench:.3f}",
                xy=(cum_bench.index[-1], final_bench),
                xytext=(10, -15), textcoords="offset points",
                fontsize=10, color="#3498DB", fontweight="bold")

    fig.autofmt_xdate()
    plt.tight_layout()
    chart_path = m_cache / "cumulative_return.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  累计收益图已保存: {chart_path}")


def plot_comparison_cumulative_return(all_results: list, cache_dir: Path):
    """绘制所有 (模型,因子库) 累计收益曲线对比图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import matplotlib.dates as mdates

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    comp_dir = ensure_dir(cache_dir / "comparison")
    n = len(all_results)
    colors = plt.cm.tab10(np.linspace(0, 1, max(n, 10)))

    fig, ax = plt.subplots(figsize=(16, 9))
    bench_data = None

    for i, r in enumerate(all_results):
        m_cache = cache_dir / f"{r['model_key']}_{r.get('factor_key','')}_pred{r.get('pred_days',1)}d"
        report_path = m_cache / "report_normal_df.csv"
        if not report_path.exists():
            print(f"  [跳过] {r['model_name']}({r.get('factor_key','')}) 回测报告不存在: {report_path}")
            continue

        report_df = pd.read_csv(report_path, index_col=0)
        report_df.index = pd.to_datetime(report_df.index)
        cum_ret = (1 + report_df["return"]).cumprod()
        label = f"{r['model_name']}({r.get('factor_key','')})"
        ax.plot(cum_ret.index, cum_ret.values, label=label,
                linewidth=1.5, color=colors[i % len(colors)], alpha=0.85)

        if bench_data is None:
            bench_data = (1 + report_df["bench"]).cumprod()

    if bench_data is not None:
        ax.plot(bench_data.index, bench_data.values, label="沪深300",
                linewidth=2.5, color="black", linestyle="--", alpha=0.9)

    ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.4)
    ax.set_title("各组合累计收益曲线对比 (已扣除手续费)", fontsize=16, fontweight="bold")
    ax.set_ylabel("净值", fontsize=12)
    ax.set_xlabel("日期", fontsize=12)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    chart_path = comp_dir / "all_models_cumulative_return.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n各组合累计收益对比图已保存: {chart_path}")
