#!/usr/bin/env python3
"""单 (模型, 因子库) 组合运行器。

核心：apply_factor_lib_overrides 按因子库自动切换 d_feat / mlp_input_dim / extra_infer_processors，
使一次 Pipeline.run 可跑完整 (模型 × 因子库) 矩阵。
"""

import copy
import json
import traceback
from pathlib import Path

import pandas as pd
from qlib.contrib.evaluate import backtest_daily
from qlib.utils import init_instance_by_config

from .config_loader import PipelineConfig, FactorLibraryConfig, build_handler_config
from .factor_engine import build_dataset_config, train_and_predict
from .utils import ensure_dir, clear_model_cache
from .analyzer import (
    analyze_ic, analyze_ic_decay, analyze_prediction_accuracy,
    analyze_factor_importance, _plot_factor_bar,
    compute_backtest_stats, plot_single_cumulative_return,
)


# ============================================================
# 因子库覆盖：按因子库切换 d_feat / input_dim / 处理器
# ============================================================

# 直接在 model.kwargs["d_feat"] 取维度的模型
_D_FEAT_MODELS = {"SFM", "HIST", "IGMTF", "TCTS"}
# 在 model.kwargs["pt_model_kwargs"]["input_dim"] 取维度的模型
_MLP_MODELS = {"DNNModelPytorch"}


def _merge_processors(existing: list, extras: list) -> None:
    """按 class 去重合并；插在最后一个 DropCol 之后（无则插在开头）。

    用于把因子库的 extra_infer_processors（如 RobustZScoreNorm）合并进模型已有
    infer_processors，位置在 DropCol 之后、Fillna 之前。
    """
    existing_classes = {
        (p.get("class") if isinstance(p, dict) else p) for p in existing
    }
    insert_idx = 0
    for i, p in enumerate(existing):
        if isinstance(p, dict) and p.get("class") == "DropCol":
            insert_idx = i + 1
    for proc in extras:
        pclass = proc.get("class") if isinstance(proc, dict) else proc
        if pclass in existing_classes:
            continue  # 去重：SFM/HIST/IGMTF/TCTS 已有 RobustZScoreNorm 则跳过
        existing.insert(insert_idx, proc)
        insert_idx += 1
        existing_classes.add(pclass)


def apply_factor_lib_overrides(
    model_cfg: dict, factor_lib: FactorLibraryConfig
) -> dict:
    """按因子库注入 d_feat / mlp_input_dim / extra_infer_processors。

    - SFM/HIST/IGMTF/TCTS: kwargs["d_feat"] = factor_lib.d_feat
    - MLP (DNNModelPytorch): pt_model_kwargs["input_dim"] = factor_lib.mlp_input_dim
    - TS 模型 (LSTM/GRU/ALSTM/GATs/TRA, d_feat=20 via FilterCol) + 树/线性: 不变
    - extra_infer_processors: 仅合并进已有 dataset.extra_handler_kwargs 的模型（即非树模型）
    """
    cfg = copy.deepcopy(model_cfg)
    mclass = cfg["model"]["class"]
    mkwargs = cfg["model"]["kwargs"]

    if mclass in _D_FEAT_MODELS:
        assert factor_lib.d_feat == factor_lib.n_features, (
            f"d_feat({factor_lib.d_feat}) 必须等于 n_features({factor_lib.n_features}) for {mclass}"
        )
        mkwargs["d_feat"] = factor_lib.d_feat
        print(f"  [d_feat] {mclass} on {factor_lib.key}: d_feat={mkwargs['d_feat']}")
    elif mclass in _MLP_MODELS:
        mkwargs.setdefault("pt_model_kwargs", {})["input_dim"] = factor_lib.mlp_input_dim
        print(f"  [d_feat] {mclass} on {factor_lib.key}: input_dim={factor_lib.mlp_input_dim}")
    else:
        # TS 模型（FilterCol 选 20 列）与树/线性模型：维度不变
        print(f"  [d_feat] {mclass} on {factor_lib.key}: 无需维度切换")

    # 合并 extra_infer_processors（仅非树模型，即 dataset 已有 extra_handler_kwargs 的模型）
    if factor_lib.extra_infer_processors:
        ds_cfg = cfg.get("dataset", {})
        if "extra_handler_kwargs" in ds_cfg:
            extra = ds_cfg["extra_handler_kwargs"]
            infer = extra.setdefault("infer_processors", [])
            _merge_processors(infer, factor_lib.extra_infer_processors)
            print(f"  [processors] {mclass} on {factor_lib.key}: 合并 extra_infer_processors "
                  f"{[p.get('class') if isinstance(p, dict) else p for p in factor_lib.extra_infer_processors]}")

    return cfg


# ============================================================
# 单组合完整流水线
# ============================================================

def run_single_model(
    model_key: str,
    model_cfg: dict,
    factor_key: str,
    factor_lib: FactorLibraryConfig,
    config: PipelineConfig,
    instruments: list,
) -> dict:
    """运行单个 (模型, 因子库) 组合的完整流水线。

    流程: 数据准备 → 训练 → 预测 → 回测 → IC分析 → IC衰减 → 准确率 → 因子重要性。
    各步骤缓存到 cache/{model_key}_{factor_key}_pred{N}d/。
    """
    g = config.global_cfg
    ctrl = config.model_controls.get(model_key)
    pred_days = ctrl.pred_days if ctrl else 1
    force_retrain = ctrl.force_retrain if ctrl else False
    model_name = model_cfg["name"]

    m_cache = ensure_dir(g.cache_dir / f"{model_key}_{factor_key}_pred{pred_days}d")

    if force_retrain:
        print(f"  [强制重新训练] 清除 {model_name}({factor_key}) 缓存...")
        clear_model_cache(m_cache)

    print(f"\n{'=' * 60}")
    print(f"  [{model_name}] 因子库={factor_key}  pred_days={pred_days}")
    print(f"{'=' * 60}")

    # ── 1. 因子库覆盖 + 数据集配置 ──────────────
    model_cfg = apply_factor_lib_overrides(model_cfg, factor_lib)
    handler_cfg = build_handler_config(
        factor_lib, config.common_data, instruments, pred_days
    )
    dataset_conf = build_dataset_config(
        model_cfg, handler_cfg, config.common_data.segments,
        instruments, pred_days=pred_days,
    )

    print("  初始化数据集...")
    dataset = init_instance_by_config(dataset_conf)

    # ── 2. 训练 + 预测 ──────────────────────────
    pred_label, model = train_and_predict(
        model_cfg=model_cfg,
        dataset=dataset,
        m_cache=m_cache,
        use_gpu=g.use_gpu,
        force_retrain=force_retrain,
    )

    # ── 3. 回测 ─────────────────────────────────
    cb = config.common_backtest
    report_cache = m_cache / "report_normal_df.csv"
    positions_cache = m_cache / "positions.json"

    if report_cache.exists() and positions_cache.exists() and not force_retrain:
        print("  [缓存] 加载回测报告")
        report_normal_df = pd.read_csv(report_cache, index_col=0)
        report_normal_df.index = pd.to_datetime(report_normal_df.index)
        with open(positions_cache, "r") as f:
            positions = json.load(f)
    else:
        print("  回测中...")
        strategy_config = {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy.signal_strategy",
            "kwargs": {
                "signal": pred_label["score"],
                "topk": cb.topk,
                "n_drop": cb.n_drop,
            },
        }

        report_normal_df, positions = backtest_daily(
            start_time=cb.start_time,
            end_time=cb.end_time,
            strategy=strategy_config,
            account=cb.account,
            benchmark=cb.benchmark,
        )

        report_normal_df.to_csv(report_cache)
        if isinstance(positions, dict):
            positions = {str(k): v for k, v in positions.items()}
        with open(positions_cache, "w") as f:
            json.dump(positions, f, indent=2, default=str)
        print(f"  回测报告已保存: {report_cache}")

    # ── 3b. 累计收益走势图 ──────────────────────
    exchange_kw = cb.exchange_kwargs
    plot_single_cumulative_return(
        report_normal_df, model_name, factor_key, m_cache,
        open_cost=exchange_kw.get("open_cost", 0.0005),
        close_cost=exchange_kw.get("close_cost", 0.0015),
    )

    # ── 4. IC 分析 ──────────────────────────────
    ic_result = analyze_ic(pred_label, m_cache)

    # ── 4b. IC 衰减曲线 ─────────────────────────
    ic_decay_result = analyze_ic_decay(
        pred_label, instruments, pred_days, m_cache
    )

    # ── 5. 准确率分析 ───────────────────────────
    acc_cache = m_cache / "accuracy_analysis.json"
    if acc_cache.exists() and not force_retrain:
        print("  [缓存] 加载准确率分析")
        with open(acc_cache, "r") as f:
            acc_result = json.load(f)
    else:
        raw = analyze_prediction_accuracy(pred_label)
        acc_result = {
            "overall_mean": raw["overall_mean"],
            "data_start": raw["data_start"],
            "data_end": raw["data_end"],
            "trading_days": raw["trading_days"],
            "stock_count": raw["stock_count"],
            "summary": raw["summary"].to_dict(),
        }
        with open(acc_cache, "w") as f:
            json.dump(acc_result, f, indent=2, default=str)
        print(f"  已保存: {acc_cache}")

    # ── 6. 因子重要性 ───────────────────────────
    imp_df = analyze_factor_importance(model, model_cfg, model_name, m_cache)
    if not imp_df.empty:
        chart_path = m_cache / "factor_importance.png"
        _plot_factor_bar(imp_df, model_name, chart_path)

    # ── 7. 回测收益统计 ─────────────────────────
    backtest_stats = compute_backtest_stats(report_normal_df)

    # ── 汇总 ────────────────────────────────────
    result = {
        "model_key": model_key,
        "model_name": model_name,
        "factor_key": factor_key,
        "pred_days": pred_days,
        "ic": ic_result,
        "ic_decay": ic_decay_result,
        "accuracy": acc_result,
        "backtest": backtest_stats,
        "factor_importance": (
            imp_df.to_dict("records") if not imp_df.empty else []
        ),
    }

    print(f"  [{model_name}({factor_key})] 完成!")
    _print_model_summary(result)
    return result


def _print_model_summary(r: dict):
    """打印单个组合的关键指标摘要。"""
    ic = r["ic"]
    bt = r["backtest"]
    acc = r["accuracy"]
    pd_info = f"pred_days={r.get('pred_days', 1)}"
    print(f"  ── {r['model_name']}({r.get('factor_key', '')}) 关键指标 ({pd_info}) ──")
    print(f"  IC均值: {ic.get('IC_mean', 0):.4f}  ICIR: {ic.get('ICIR', 0):.2f}"
          f"  Rank_IC均值: {ic.get('Rank_IC_mean', 0):.4f}")
    print(f"  年化收益: {bt.get('annualized_return', 0):.2%}"
          f"  夏普: {bt.get('sharpe', 0):.2f}"
          f"  最大回撤: {bt.get('max_drawdown', 0):.2%}")
    print(f"  Top10%准确率: {acc.get('overall_mean', {}).get('top_10%', 0):.1f}%"
          f"  Top30%准确率: {acc.get('overall_mean', {}).get('top_30%', 0):.1f}%"
          f"  全量准确率: {acc.get('overall_mean', {}).get('all', 0):.1f}%")
    icd = r.get("ic_decay", {})
    if icd and icd.get("ic_mean"):
        peak_h = icd["horizons"][icd["ic_mean"].index(max(icd["ic_mean"]))]
        last_h = icd["horizons"][-1]
        last_ic = icd["ic_mean"][-1]
        print(f"  IC衰减: 峰值在{peak_h}日(IC={max(icd['ic_mean']):.4f})  "
              f"{last_h}日IC={last_ic:.4f}")
