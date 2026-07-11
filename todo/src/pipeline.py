#!/usr/bin/env python3
"""主流水线编排器 —— (模型 × 因子库) 矩阵运行。

支持多模型 × 多因子库的矩阵式运行。每个 (模型, 因子库) 组合独立训练、回测、输出。
运行顺序：树/线性 → 快 DL → 慢 DL（放最后，中断时重要对比已完成）。
"""

import traceback
from datetime import datetime

from .config_loader import PipelineConfig, load_config
from .factor_engine import init_qlib, patch_xgboost_fit, patch_catboost_fit
from .hist_prep import prepare_hist_files
from .model_runner import run_single_model
from .analyzer import (
    compare_models, analyze_cross_model_factors,
    visualize_comparison, plot_comparison_cumulative_return,
)
from .utils import get_instruments, ensure_dir, check_gpu_available


# 运行顺序：快模型在前，慢模型（TRA/GATs/HIST/IGMTF/TCTS）在后
_RUN_ORDER = [
    # 树 / 线性（最快）
    "lightgbm", "xgboost", "catboost", "linear", "double_ensemble",
    # 快 DL
    "mlp", "sfm", "lstm", "gru", "alstm",
    # 慢 DL（放最后）
    "igmtf", "tcts", "hist", "tra", "gats",
]


class Pipeline:
    """多模型 × 多因子库基准测试主流水线。"""

    def __init__(self, config_path: str):
        self._cfg: PipelineConfig = load_config(config_path)
        self._instruments: list = []

    # ── 准备阶段 ──────────────────────────────────

    def prepare(self) -> None:
        g = self._cfg.global_cfg
        enabled_models = [
            k for k, v in self._cfg.model_controls.items()
            if v.enabled and k in self._cfg.models
        ]
        print("=" * 60)
        print("  多模型量化基准测试（矩阵流水线）")
        print(f"  启用模型: {enabled_models}")
        print(f"  因子库: {list(self._cfg.factor_libraries.keys())}")
        print(f"  启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 60)

        # 1. Qlib
        print("\n[1/4] 初始化 Qlib...")
        init_qlib(g.provider_uri)

        # 2. 股票池
        print("\n[2/4] 读取股票池...")
        self._instruments = get_instruments(
            g.instruments_db, table_name=g.instruments_table
        )
        print(f"  股票池: {len(self._instruments)} 只")

        # 3. HIST 预处理
        print("\n[3/4] HIST 预处理...")
        prepare_hist_files(self._instruments, g.cache_dir)
        # 将 HIST 模型配置中的相对路径转为绝对路径
        if "hist" in self._cfg.models:
            hist_dir = g.cache_dir / "hist"
            hist_kwargs = self._cfg.models["hist"]["model"]["kwargs"]
            hist_kwargs["stock2concept"] = str(hist_dir / "stock2concept.npy")
            hist_kwargs["stock_index"] = str(hist_dir / "stock_index.npy")

        # 4. GPU + xgboost 修补
        print("\n[4/4] 环境检查...")
        has_gpu = check_gpu_available()
        print(f"  GPU: {'可用' if has_gpu else '不可用'} (use_gpu={g.use_gpu})")
        patch_xgboost_fit()
        patch_catboost_fit()

    # ── 运行 ──────────────────────────────────────

    def run(self) -> None:
        self.prepare()
        g = self._cfg.global_cfg
        ensure_dir(g.cache_dir)

        # ── 遍历 (模型, 因子库) 矩阵 ──────────────
        all_results = []
        total_runs = 0

        for model_key in _RUN_ORDER:
            if model_key not in self._cfg.models:
                continue
            ctrl = self._cfg.model_controls.get(model_key)
            if ctrl is None or not ctrl.enabled:
                continue

            model_cfg = self._cfg.models[model_key]

            for factor_key in ctrl.factors:
                if factor_key not in self._cfg.factor_libraries:
                    print(f"  [警告] 因子库 {factor_key} 未定义，跳过")
                    continue
                factor_lib = self._cfg.factor_libraries[factor_key]

                total_runs += 1
                try:
                    result = run_single_model(
                        model_key=model_key,
                        model_cfg=model_cfg,
                        factor_key=factor_key,
                        factor_lib=factor_lib,
                        config=self._cfg,
                        instruments=self._instruments,
                    )
                    all_results.append(result)
                except Exception as e:
                    print(f"\n  [错误] {model_key}/{factor_key} 失败: {e}")
                    traceback.print_exc()

        # ── 跨组合累计收益对比图 ──────────────────
        if len(all_results) >= 2:
            plot_comparison_cumulative_return(all_results, g.cache_dir)

        # ── 跨组合对比 ─────────────────────────────
        comp_df = None
        if len(all_results) >= 2:
            comp_df = compare_models(all_results, g.cache_dir)
            analyze_cross_model_factors(all_results, g.cache_dir)
        elif len(all_results) == 1:
            print("\n只有 1 个组合成功，跳过对比")
        else:
            print("\n所有组合均失败!")

        # ── 可视化 ─────────────────────────────────
        if g.visualize and comp_df is not None and len(comp_df) >= 2:
            visualize_comparison(comp_df, g.cache_dir)

        print(f"\n全部完成! 共运行 {total_runs} 个组合, {len(all_results)} 成功")
