#!/usr/bin/env python3
"""配置加载器 —— YAML → 结构化 dataclass。

支持 (模型 × 因子库) 矩阵：factor_libraries 段定义每个因子库的 handler 指针 +
维度元数据（d_feat / mlp_input_dim / extra_infer_processors），model_controls.<model>.factors
列出该模型要跑的因子库。一次运行即可跑完整矩阵。
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .utils import get_project_root


# ============================================================
# 配置数据类
# ============================================================

@dataclass(frozen=True)
class FactorLibraryConfig:
    """单个因子库定义。key 即 factor_libraries 的 dict key，用作缓存目录名。"""
    key: str
    handler_class: str
    handler_module: str
    n_features: int
    d_feat: int                      # SFM / HIST / IGMTF / TCTS 的 d_feat
    mlp_input_dim: int               # DNNModelPytorch 的 pt_model_kwargs.input_dim
    extra_infer_processors: list = field(default_factory=list)  # 自动合并进非树模型 infer_processors


@dataclass(frozen=True)
class GlobalConfig:
    provider_uri: str
    instruments_db: str
    instruments_table: str
    benchmark: str
    use_gpu: bool
    cache_dir: Path                  # 绝对路径
    visualize: bool


@dataclass(frozen=True)
class ModelControl:
    enabled: bool
    force_retrain: bool
    pred_days: int
    factors: list                    # list[str]，如 ["Alpha158", "Alpha158_101"]


@dataclass(frozen=True)
class CommonDataConfig:
    handler_kwargs: dict             # start_time / end_time 等
    segments: dict                   # train / valid / test


@dataclass(frozen=True)
class BacktestConfig:
    start_time: str
    end_time: str
    account: float
    topk: int
    n_drop: int
    exchange_kwargs: dict
    benchmark: str


@dataclass(frozen=True)
class PipelineConfig:
    global_cfg: GlobalConfig
    factor_libraries: dict           # str -> FactorLibraryConfig
    model_controls: dict             # str -> ModelControl
    common_data: CommonDataConfig
    common_backtest: BacktestConfig
    models: dict                     # 原始 models 段（含 model + dataset）
    _raw: dict


# ============================================================
# 环境变量解析
# ============================================================

def _resolve_env_vars(value: str) -> str:
    if not isinstance(value, str):
        return value

    def _replace(match):
        return os.environ.get(match.group(1), "")

    return re.sub(r"\$\{([^}]+)\}", _replace, value)


def _resolve_env_recursive(obj: Any) -> Any:
    if isinstance(obj, str):
        return _resolve_env_vars(obj)
    elif isinstance(obj, dict):
        return {k: _resolve_env_recursive(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env_recursive(item) for item in obj]
    return obj


# ============================================================
# 配置加载
# ============================================================

def load_config(config_path: str | Path) -> PipelineConfig:
    """加载 YAML 配置并构建 PipelineConfig。"""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw = _resolve_env_recursive(raw)

    todo_dir = get_project_root() / "todo"

    # ── global ─────────────────────────────────────
    g = raw["global"]
    global_cfg = GlobalConfig(
        provider_uri=g["provider_uri"],
        instruments_db=g["instruments_db"],
        instruments_table=g.get("instruments_table", "全部自选评分已选持仓股票"),
        benchmark=g.get("benchmark", "SH000300"),
        use_gpu=g.get("use_gpu", False),
        cache_dir=todo_dir / g["cache_dir"],
        visualize=g.get("visualize", False),
    )

    # ── factor_libraries ───────────────────────────
    factor_libraries = {}
    for key, fl in raw.get("factor_libraries", {}).items():
        factor_libraries[key] = FactorLibraryConfig(
            key=key,
            handler_class=fl["handler_class"],
            handler_module=fl["handler_module"],
            n_features=fl["n_features"],
            d_feat=fl["d_feat"],
            mlp_input_dim=fl["mlp_input_dim"],
            extra_infer_processors=fl.get("extra_infer_processors", []),
        )

    # ── model_controls ─────────────────────────────
    model_controls = {}
    for key, ctrl in raw.get("model_controls", {}).items():
        model_controls[key] = ModelControl(
            enabled=ctrl.get("enabled", True),
            force_retrain=ctrl.get("force_retrain", False),
            pred_days=ctrl.get("pred_days", 1),
            factors=ctrl.get("factors", list(factor_libraries.keys())),
        )

    # ── common_data ────────────────────────────────
    cd = raw["common_data"]
    common_data = CommonDataConfig(
        handler_kwargs=cd.get("handler_kwargs", {}),
        segments=cd["segments"],
    )

    # ── common_backtest ────────────────────────────
    cb = raw["common_backtest"]
    common_backtest = BacktestConfig(
        start_time=cb["start_time"],
        end_time=cb["end_time"],
        account=cb["account"],
        topk=cb["topk"],
        n_drop=cb["n_drop"],
        exchange_kwargs=cb.get("exchange_kwargs", {}),
        benchmark=cb.get("benchmark", global_cfg.benchmark),
    )

    return PipelineConfig(
        global_cfg=global_cfg,
        factor_libraries=factor_libraries,
        model_controls=model_controls,
        common_data=common_data,
        common_backtest=common_backtest,
        models=raw.get("models", {}),
        _raw=raw,
    )


# ============================================================
# 构建 handler 配置
# ============================================================

def build_handler_config(
    factor_lib: FactorLibraryConfig,
    common_data: CommonDataConfig,
    instruments: list,
    pred_days: int,
) -> dict:
    """根据因子库 + 通用数据配置组装 handler 配置字典。

    替换原 multi_model_benchmark.py 中读取 common_data["handler"] 的逻辑。
    handler 类与 module_path 来自 factor_lib；kwargs 来自 common_data.handler_kwargs
    并注入 instruments 与 pred_days。
    """
    kwargs = common_data.handler_kwargs.copy()
    kwargs["instruments"] = instruments
    kwargs["pred_days"] = pred_days
    return {
        "class": factor_lib.handler_class,
        "module_path": factor_lib.handler_module,
        "kwargs": kwargs,
    }
