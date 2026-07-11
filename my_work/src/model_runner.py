#!/usr/bin/env python3
"""
单模型运行器 v2。

为单个 (模型, 因子库) 组合执行完整流水线：
  1. 股票因子计算 + 模型训练
  2. 股票预测得分
  3. 股票得分 → 基金因子映射
  4. 基金预测标签（fund_pred_label）
  5. 基金回测
  6. IC/准确率分析
  7. SQLite 导出

所有中间结果缓存在 cache/ 目录。
"""

import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from qlib.utils import init_instance_by_config

from .config_loader import (
    PipelineConfig, ModelControl, FactorLibraryConfig,
    build_handler_config,
)
from .db_reader import DBReader
from .factor_engine import build_dataset_config, train_and_predict
from .fund_mapper import FundMapper, compute_fund_pred_label
from .fund_backtest import run_fund_backtest, compute_backtest_stats
from .sqlite_export import export_to_sqlite
from .analyzer import (
    analyze_ic_from_pred_label,
    analyze_prediction_accuracy_from_pred_label,
    analyze_factor_importance,
    plot_factor_bar,
    plot_cumulative_return,
)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_single_model(
    model_key: str,
    model_cfg: dict,
    factor_key: str,
    factor_lib: FactorLibraryConfig,
    config: PipelineConfig,
    instruments: list,
    db_reader: DBReader,
    fund_mapper: FundMapper,
    fund_nav: pd.DataFrame,
    fund_codes: list,
    do_sqlite_export: bool = True,
) -> dict:
    """
    运行单个 (模型, 因子库) 组合的完整流水线。
    """
    g = config.global_cfg
    ctrl = config.model_controls.get(model_key, ModelControl(True, False, 5, ["Alpha158"]))
    model_name = model_cfg["name"]
    pred_days = ctrl.pred_days

    # ── 缓存目录（含因子库名称） ────────────────────
    m_cache = ensure_dir(g.cache_dir / f"{model_key}_{factor_key}_pred{pred_days}d")

    print(f"\n{'=' * 60}")
    print(f"  [{model_name}] 因子库={factor_key}  pred_days={pred_days}")
    print(f"{'=' * 60}")

    # ── 获取基金名称映射 ──────────────────────────
    fund_list = db_reader.get_fund_list()
    fund_names = dict(zip(fund_list["代码"], fund_list["名称"]))

    # ── 1. 构建 handler + 数据集 ────────────────────
    handler_cfg = build_handler_config(
        factor_lib, config.common_data, instruments, pred_days
    )
    dataset_conf = build_dataset_config(
        model_cfg, handler_cfg, config.common_data.segments,
        instruments, pred_days=pred_days,
    )
    print("  初始化数据集...")
    dataset = init_instance_by_config(dataset_conf)

    # ── 2. 训练 + 预测 ────────────────────────────
    pred_label, model, model_cache = train_and_predict(
        model_cfg=model_cfg,
        dataset=dataset,
        model_key=f"{model_key}_{factor_key}",
        pred_days=pred_days,
        cache_dir=g.cache_dir,
        force_retrain=ctrl.force_retrain,
    )
    print(f"  股票预测样本: {len(pred_label)}")

    # ── 3. 股票得分 → 基金因子 ────────────────────
    fund_scores = fund_mapper.map_stock_scores_to_funds(pred_label)
    if fund_scores.empty:
        print(f"  [错误] 基金因子映射为空")
        return {"model_key": model_key, "model_name": model_name,
                "factor_key": factor_key, "error": "no fund scores"}

    # ── 4. 基金预测标签 ───────────────────────────
    pred_label_cache = m_cache / "fund_pred_label.csv"
    if pred_label_cache.exists() and not ctrl.force_retrain:
        print(f"  [缓存] 加载基金预测标签: {pred_label_cache}")
        fund_pred_label = pd.read_csv(pred_label_cache, index_col=[0, 1])
        fund_pred_label.index = pd.MultiIndex.from_arrays(
            [pd.to_datetime(fund_pred_label.index.get_level_values(0)),
             fund_pred_label.index.get_level_values(1)],
            names=["datetime", "fund_code"],
        )
    else:
        fund_pred_label = compute_fund_pred_label(
            fund_scores, fund_nav, fund_codes, pred_days
        )
        if not fund_pred_label.empty:
            fund_pred_label.to_csv(pred_label_cache)
            print(f"  基金预测标签已保存: {pred_label_cache} ({len(fund_pred_label)} 条)")
        else:
            print("  [警告] 基金预测标签为空")

    # ── 5. 基金回测 ───────────────────────────────
    fb = config.fund_backtest
    report_cache = m_cache / "fund_report.csv"
    positions_cache = m_cache / "fund_positions.json"
    detail_cache = m_cache / "fund_daily_scores.csv"
    trades_cache = m_cache / "daily_trades.csv"

    if (report_cache.exists() and positions_cache.exists()
            and detail_cache.exists() and trades_cache.exists()
            and not ctrl.force_retrain):
        print("  [缓存] 加载回测报告")
        report_df = pd.read_csv(report_cache, index_col=0)
        report_df.index = pd.to_datetime(report_df.index)
        with open(positions_cache, "r") as f:
            positions = json.load(f)
        fund_daily_detail = pd.read_csv(detail_cache)
        daily_trades = pd.read_csv(trades_cache)
    else:
        report_df, positions, fund_daily_detail, daily_trades = run_fund_backtest(
            fund_scores=fund_scores, fund_nav=fund_nav, fund_codes=fund_codes,
            topk=fb.topk, n_drop=fb.n_drop, commission=fb.commission,
            account=fb.account, start_time=fb.start_time, end_time=fb.end_time,
            fund_names=fund_names,
        )
        report_df.to_csv(report_cache)
        with open(positions_cache, "w") as f:
            json.dump(positions, f, indent=2, default=str)
        if not fund_daily_detail.empty:
            fund_daily_detail.to_csv(detail_cache, index=False, encoding="utf-8-sig")
            print(f"  每基金每日得分已保存: {detail_cache} ({len(fund_daily_detail)} 条)")
        if not daily_trades.empty:
            daily_trades.to_csv(trades_cache, index=False, encoding="utf-8-sig")
            print(f"  每日交易明细已保存: {trades_cache} ({len(daily_trades)} 条)")

    # ── 6. SQLite 导出 ────────────────────────────
    if do_sqlite_export:
        export_to_sqlite(
            model_name=model_name,
            factor_library=factor_key,
            report_df=report_df,
            fund_daily_detail=fund_daily_detail,
            daily_trades=daily_trades,
        )

    # ── 7. IC 分析 ────────────────────────────────
    ic_result = analyze_ic_from_pred_label(fund_pred_label, m_cache)

    # ── 8. 准确率分析 ────────────────────────────
    acc_cache = m_cache / "accuracy_analysis.json"
    if acc_cache.exists() and not ctrl.force_retrain:
        with open(acc_cache, "r") as f:
            acc_result = json.load(f)
    else:
        acc_result = analyze_prediction_accuracy_from_pred_label(fund_pred_label)
        with open(acc_cache, "w") as f:
            json.dump(acc_result, f, indent=2, default=str)

    # ── 9. 因子重要性 ─────────────────────────────
    imp_df = analyze_factor_importance(model, model_cfg, model_name, m_cache)
    if not imp_df.empty:
        plot_factor_bar(imp_df, f"{model_name}_{factor_key}", m_cache)

    # ── 10. 累计收益图 ─────────────────────────────
    plot_cumulative_return(report_df, f"{model_name} ({factor_key})", m_cache, fb.commission)

    # ── 11. 回测统计 ──────────────────────────────
    backtest_stats = compute_backtest_stats(report_df)

    # ── 汇总 ──────────────────────────────────────
    result = {
        "model_key": model_key,
        "model_name": model_name,
        "factor_key": factor_key,
        "pred_days": pred_days,
        "ic": ic_result,
        "accuracy": acc_result,
        "backtest": backtest_stats,
        "factor_importance": imp_df.to_dict("records") if not imp_df.empty else [],
    }

    _print_summary(result)
    return result


def _print_summary(r: dict) -> None:
    ic = r["ic"]
    bt = r["backtest"]
    acc = r.get("accuracy", {})
    print(f"\n  ── {r['model_name']} ({r['factor_key']}) 关键指标 ──")
    print(f"  IC均值: {ic.get('IC_mean', 0):.4f}  ICIR: {ic.get('ICIR', 0):.2f}"
          f"  Rank_IC均值: {ic.get('Rank_IC_mean', 0):.4f}")
    print(f"  年化收益: {bt.get('annualized_return', 0):.2%}"
          f"  夏普: {bt.get('sharpe', 0):.2f}"
          f"  最大回撤: {bt.get('max_drawdown', 0):.2%}")
    if acc:
        overall = acc.get("overall_mean", {})
        print(f"  Top10%准确率: {overall.get('top_10%', 0):.1f}%"
              f"  Top30%准确率: {overall.get('top_30%', 0):.1f}%"
              f"  全量准确率: {overall.get('all', 0):.1f}%")
