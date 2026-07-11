#!/usr/bin/env python3
"""配置加载器 — YAML → 结构化配置对象。"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# ============================================================
# 配置数据类
# ============================================================

@dataclass(frozen=True)
class FactorLibraryConfig:
    key: str
    handler_class: str
    handler_module: str


@dataclass(frozen=True)
class GlobalConfig:
    provider_uri: str
    db_path: str
    use_gpu: bool
    cache_dir: Path
    output_dir: Path
    visualize: bool


@dataclass(frozen=True)
class ModelControl:
    enabled: bool
    force_retrain: bool
    pred_days: int
    factors: list  # list[str] e.g. ["Alpha158", "Alpha158_101"]


@dataclass(frozen=True)
class CommonDataConfig:
    handler_kwargs: dict
    segments: dict


@dataclass(frozen=True)
class CommissionConfig:
    open_cost: float
    close_cost: float


@dataclass(frozen=True)
class FundBacktestConfig:
    start_time: str
    end_time: str
    account: float
    topk: int
    n_drop: int
    commission: CommissionConfig
    benchmark: str


@dataclass(frozen=True)
class DatabaseConfig:
    stock_pool: str
    fund_list: str
    fund_holdings: str
    fund_nav: str


@dataclass(frozen=True)
class PipelineConfig:
    global_cfg: GlobalConfig
    database: DatabaseConfig
    factor_libraries: dict  # str -> FactorLibraryConfig
    model_controls: dict    # str -> ModelControl
    common_data: CommonDataConfig
    fund_backtest: FundBacktestConfig
    models: dict
    _raw: dict


# ============================================================
# 配置加载
# ============================================================

def _resolve_env_vars(value: str) -> str:
    if not isinstance(value, str):
        return value

    def _replace(match):
        var_name = match.group(1)
        return os.environ.get(var_name, "")

    return re.sub(r"\$\{([^}]+)\}", _replace, value)


def _resolve_env_recursive(obj: Any) -> Any:
    if isinstance(obj, str):
        return _resolve_env_vars(obj)
    elif isinstance(obj, dict):
        return {k: _resolve_env_recursive(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env_recursive(item) for item in obj]
    return obj


def load_config(config_path: str | Path) -> PipelineConfig:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw = _resolve_env_recursive(raw)

    # config_path 的父目录的父目录 = my_work/ 目录（转为绝对路径）
    # config_path 的父目录的父目录的父目录 = 项目根目录
    my_work_root = config_path.resolve().parent.parent
    project_root = my_work_root.parent

    # ── global ─────────────────────────────────────
    g = raw["global"]
    global_cfg = GlobalConfig(
        provider_uri=g["provider_uri"],
        db_path=g["db_path"],
        use_gpu=g["use_gpu"],
        cache_dir=my_work_root / g["cache_dir"],
        output_dir=my_work_root / g["output_dir"],
        visualize=g.get("visualize", False),
    )

    # ── database ───────────────────────────────────
    db = raw.get("database", {}).get("tables", {})
    database = DatabaseConfig(
        stock_pool=db.get("stock_pool", "股票自选已选"),
        fund_list=db.get("fund_list", "全部自选评分已选"),
        fund_holdings=db.get("fund_holdings", "全部自选评分已选持仓股票"),
        fund_nav=db.get("fund_nav", "基金分析指标"),
    )

    # ── factor_libraries ───────────────────────────
    factor_libraries = {}
    for key, fl in raw.get("factor_libraries", {}).items():
        factor_libraries[key] = FactorLibraryConfig(
            key=key,
            handler_class=fl["handler_class"],
            handler_module=fl["handler_module"],
        )

    # ── model_controls ─────────────────────────────
    model_controls = {}
    for key, ctrl in raw.get("model_controls", {}).items():
        model_controls[key] = ModelControl(
            enabled=ctrl.get("enabled", True),
            force_retrain=ctrl.get("force_retrain", False),
            pred_days=ctrl.get("pred_days", 5),
            factors=ctrl.get("factors", ["Alpha158"]),
        )

    # ── common_data ────────────────────────────────
    cd = raw["common_data"]
    common_data = CommonDataConfig(
        handler_kwargs=cd["handler"].get("kwargs", {}),
        segments=cd["segments"],
    )

    # ── fund_backtest ──────────────────────────────
    fb = raw["fund_backtest"]
    commission = CommissionConfig(
        open_cost=fb["commission"]["open_cost"],
        close_cost=fb["commission"]["close_cost"],
    )
    fund_backtest = FundBacktestConfig(
        start_time=fb["start_time"],
        end_time=fb["end_time"],
        account=fb["account"],
        topk=fb["topk"],
        n_drop=fb["n_drop"],
        commission=commission,
        benchmark=fb.get("benchmark", "SH000300"),
    )

    return PipelineConfig(
        global_cfg=global_cfg,
        database=database,
        factor_libraries=factor_libraries,
        model_controls=model_controls,
        common_data=common_data,
        fund_backtest=fund_backtest,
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
    """根据因子库选择构建 handler 配置字典。"""
    kwargs = common_data.handler_kwargs.copy()
    kwargs["instruments"] = instruments
    kwargs["pred_days"] = pred_days
    return {
        "class": factor_lib.handler_class,
        "module_path": factor_lib.handler_module,
        "kwargs": kwargs,
    }
