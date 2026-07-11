#!/usr/bin/env python3
"""
主流水线编排器 v2。

支持多模型 × 多因子库的矩阵式运行。
每个 (模型, 因子库) 组合独立训练、回测、输出。
"""

import json
import traceback
from datetime import datetime
from pathlib import Path
from collections import defaultdict

import pandas as pd

from .config_loader import PipelineConfig, load_config
from .db_reader import DBReader
from .factor_engine import init_qlib, patch_xgboost_fit
from .fund_mapper import FundMapper
from .model_runner import run_single_model, ensure_dir
from .sqlite_export import recreate_tables


class Pipeline:
    """基金因子选基系统主流水线 v2。"""

    def __init__(self, config_path: str):
        self._cfg = load_config(config_path)
        db_cfg = self._cfg.database
        self._db = DBReader(
            self._cfg.global_cfg.db_path,
            stock_pool_table=db_cfg.stock_pool,
            fund_list_table=db_cfg.fund_list,
            fund_holdings_table=db_cfg.fund_holdings,
            fund_nav_table=db_cfg.fund_nav,
        )
        self._instruments: list = []
        self._fund_mapper = None
        self._fund_nav = None
        self._fund_codes: list = []

    # ── 准备阶段 ──────────────────────────────────

    def prepare(self) -> None:
        g = self._cfg.global_cfg
        print("=" * 60)
        print("  基金因子选基 + ML模型交易系统 v2")
        print(f"  模型: {[k for k,v in self._cfg.model_controls.items() if v.enabled]}")
        print(f"  因子库: {list(self._cfg.factor_libraries.keys())}")
        print(f"  启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)

        # 1. Qlib
        print("\n[1/5] 初始化 Qlib...")
        init_qlib(g.provider_uri)

        # 2. 股票池
        print("\n[2/5] 读取股票池...")
        self._instruments = self._db.get_stock_pool()
        print(f"  股票池: {len(self._instruments)} 只")

        # 3. 基金数据
        print("\n[3/5] 读取基金数据...")
        fund_list = self._db.get_fund_list()
        print(f"  基金列表: {len(fund_list)} 只")

        # 4. 映射器
        print("\n[4/5] 构建基金映射器...")
        self._fund_mapper = FundMapper(self._db, self._instruments)
        self._fund_codes = self._fund_mapper.fund_codes
        print(f"  有效基金: {len(self._fund_codes)} 只")

        # 5. 净值
        print("\n[5/5] 加载基金净值...")
        fb = self._cfg.fund_backtest
        train_start = self._cfg.common_data.segments["train"][0]
        nav_df = self._db.get_fund_nav(
            self._fund_codes, start_date=train_start, end_date=fb.end_time
        )
        if not nav_df.empty:
            self._fund_nav = nav_df.pivot_table(
                index="nav_date", columns="ts_code",
                values="accum_nav", aggfunc="last",
            ).sort_index()
            print(f"  净值: {len(self._fund_nav)} 天 × {len(self._fund_nav.columns)} 基金")
        else:
            raise RuntimeError("基金净值数据为空！")

        patch_xgboost_fit()

    # ── 运行 ──────────────────────────────────────

    def run(self) -> None:
        self.prepare()
        g = self._cfg.global_cfg
        ensure_dir(g.cache_dir)
        ensure_dir(g.output_dir)

        # ── 重建 SQLite 表 ──────────────────────────
        recreate_tables()

        # ── 遍历 (模型, 因子库) 组合 ──────────────
        all_results = []
        total_runs = 0

        for model_key, model_cfg in self._cfg.models.items():
            ctrl = self._cfg.model_controls.get(model_key)
            if ctrl is None or not ctrl.enabled:
                continue

            for factor_key in ctrl.factors:
                if factor_key not in self._cfg.factor_libraries:
                    print(f"  [警告] 因子库 {factor_key} 未定义，跳过")
                    continue

                total_runs += 1
                factor_lib = self._cfg.factor_libraries[factor_key]

                try:
                    result = run_single_model(
                        model_key=model_key,
                        model_cfg=model_cfg,
                        factor_key=factor_key,
                        factor_lib=factor_lib,
                        config=self._cfg,
                        instruments=self._instruments,
                        db_reader=self._db,
                        fund_mapper=self._fund_mapper,
                        fund_nav=self._fund_nav,
                        fund_codes=self._fund_codes,
                    )
                    all_results.append(result)
                except Exception as e:
                    print(f"\n  [错误] {model_key}/{factor_key} 失败: {e}")
                    traceback.print_exc()

        # ── 对比报告 ──────────────────────────────
        if len(all_results) >= 2:
            self._compare_models(all_results)
        else:
            print(f"\n仅 {len(all_results)} 个组合成功，跳过对比")

        self._db.close()
        print(f"\n全部完成! 共运行 {total_runs} 个组合, {len(all_results)} 成功")

    # ── 对比 ──────────────────────────────────────

    def _compare_models(self, all_results: list) -> None:
        g = self._cfg.global_cfg
        comp_dir = ensure_dir(g.output_dir / "comparison")

        print(f"\n{'=' * 60}")
        print("  多模型 × 多因子库对比分析")
        print(f"{'=' * 60}")

        rows = []
        for r in all_results:
            ic = r.get("ic", {})
            bt = r.get("backtest", {})
            acc = r.get("accuracy", {})
            overall = acc.get("overall_mean", {})

            rows.append({
                "模型": r["model_name"],
                "因子库": r.get("factor_key", ""),
                "pred_days": r.get("pred_days", 5),
                "IC均值": ic.get("IC_mean", 0),
                "ICIR": ic.get("ICIR", 0),
                "Rank_IC均值": ic.get("Rank_IC_mean", 0),
                "Rank_ICIR": ic.get("Rank_ICIR", 0),
                "Top10%准确率(%)": overall.get("top_10%", 0),
                "Top30%准确率(%)": overall.get("top_30%", 0),
                "全部准确率(%)": overall.get("all", 0),
                "年化收益": bt.get("annualized_return", 0),
                "夏普比率": bt.get("sharpe", 0),
                "最大回撤": bt.get("max_drawdown", 0),
                "总收益": bt.get("total_return", 0),
            })

        comp_df = pd.DataFrame(rows)
        comp_df.to_csv(comp_dir / "model_comparison.csv", index=False)
        print("\n" + comp_df.to_string(index=False))
        print(f"\n对比报告: {comp_dir / 'model_comparison.csv'}")

        # 按因子库分组对比
        for factor_key in self._cfg.factor_libraries:
            subset = comp_df[comp_df["因子库"] == factor_key]
            if len(subset) >= 2:
                print(f"\n  ── {factor_key} 因子库 ──")
                if subset["ICIR"].max() > 0:
                    print(f"  最佳ICIR: {subset.loc[subset['ICIR'].idxmax(), '模型']}")
                if subset["夏普比率"].max() > 0:
                    print(f"  最佳Sharpe: {subset.loc[subset['夏普比率'].idxmax(), '模型']}")

        with open(comp_dir / "all_results.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, default=str, ensure_ascii=False)
