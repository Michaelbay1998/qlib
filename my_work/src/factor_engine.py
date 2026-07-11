#!/usr/bin/env python3
"""
股票因子计算引擎。

负责：
  1. Qlib 初始化
  2. 使用 MyAlpha158 handler 计算股票因子
  3. 创建 DatasetH 数据集
  4. 训练 ML 模型并预测股票得分
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ── 确保项目根目录在路径中 ────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import qlib
from qlib.constant import REG_CN
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.utils import init_instance_by_config


# ============================================================
# Qlib 初始化
# ============================================================

_qlib_initialized: bool = False


def init_qlib(provider_uri: str) -> None:
    """初始化 Qlib（仅执行一次）。"""
    global _qlib_initialized
    if not _qlib_initialized:
        provider_path = str(_PROJECT_ROOT / provider_uri)
        qlib.init(provider_uri=provider_path, region=REG_CN)
        _qlib_initialized = True
        print(f"  Qlib 已初始化: {provider_path}")


# ============================================================
# XGBoost NaN/inf 标签修补
# ============================================================

def patch_xgboost_fit() -> None:
    """为 XGBModel.fit 添加 NaN/inf 标签过滤。"""
    try:
        from qlib.contrib.model.xgboost import XGBModel
    except ImportError:
        return

    import xgboost as xgb
    from qlib.data.dataset.weight import Reweighter

    _original_fit = XGBModel.fit

    def _safe_fit(
        self,
        dataset,
        num_boost_round=1000,
        early_stopping_rounds=50,
        verbose_eval=20,
        evals_result=None,
        reweighter=None,
        **kwargs,
    ):
        if evals_result is None:
            evals_result = {}

        df_train, df_valid = dataset.prepare(
            ["train", "valid"],
            col_set=["feature", "label"],
            data_key=DataHandlerLP.DK_L,
        )
        x_train, y_train = df_train["feature"], df_train["label"]
        x_valid, y_valid = df_valid["feature"], df_valid["label"]

        if y_train.values.ndim == 2 and y_train.values.shape[1] == 1:
            y_train_1d = np.squeeze(y_train.values)
            y_valid_1d = np.squeeze(y_valid.values)
        else:
            raise ValueError("XGBoost doesn't support multi-label training")

        train_finite = np.isfinite(y_train_1d)
        valid_finite = np.isfinite(y_valid_1d)
        n_train_drop = int((~train_finite).sum())
        n_valid_drop = int((~valid_finite).sum())

        if n_train_drop > 0:
            print(f"    [xgboost] 训练集丢弃 {n_train_drop} 个 NaN/inf 标签样本")
            x_train = x_train.loc[train_finite]
            y_train_1d = y_train_1d[train_finite]
        if n_valid_drop > 0:
            print(f"    [xgboost] 验证集丢弃 {n_valid_drop} 个 NaN/inf 标签样本")
            x_valid = x_valid.loc[valid_finite]
            y_valid_1d = y_valid_1d[valid_finite]

        if reweighter is None:
            w_train, w_valid = None, None
        elif isinstance(reweighter, Reweighter):
            w_train = reweighter.reweight(df_train)
            w_valid = reweighter.reweight(df_valid)
            if n_train_drop > 0:
                w_train = w_train[train_finite]
            if n_valid_drop > 0:
                w_valid = w_valid[valid_finite]
        else:
            raise ValueError("Unsupported reweighter type.")

        dtrain = xgb.DMatrix(x_train.values, label=y_train_1d, weight=w_train)
        dvalid = xgb.DMatrix(x_valid.values, label=y_valid_1d, weight=w_valid)
        self.model = xgb.train(
            self._params,
            dtrain=dtrain,
            num_boost_round=num_boost_round,
            evals=[(dtrain, "train"), (dvalid, "valid")],
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=verbose_eval,
            evals_result=evals_result,
            **kwargs,
        )
        evals_result["train"] = list(evals_result["train"].values())[0]
        evals_result["valid"] = list(evals_result["valid"].values())[0]

    XGBModel.fit = _safe_fit


# ============================================================
# 数据集配置构建
# ============================================================

def build_dataset_config(
    model_cfg: dict,
    handler_cfg: dict,
    segments: dict,
    instruments: list,
    pred_days: int = 5,
) -> dict:
    """
    为指定模型构建完整数据集配置。

    Parameters
    ----------
    model_cfg : dict
        模型配置（包含 model 和 dataset 子项）。
    handler_cfg : dict
        已构建好的 handler 配置（含 class, module_path, kwargs）。
    segments : dict
        时间分段 {train, valid, test}。
    instruments : list[str]
        Qlib 格式股票代码列表（已注入 handler_cfg.kwargs）。
    pred_days : int
        预测周期（交易日间隔）。

    Returns
    -------
    dict
        数据集配置，可用 init_instance_by_config 创建。
    """
    ds_cfg = model_cfg["dataset"].copy()
    handler_cfg_copy = handler_cfg.copy()
    handler_kwargs = handler_cfg_copy.get("kwargs", {}).copy()

    # 合并额外处理器（如 FilterCol, RobustZScoreNorm 等）
    extra = ds_cfg.pop("extra_handler_kwargs", {})
    if extra:
        for key, val in extra.items():
            handler_kwargs[key] = val
        train_seg = segments["train"]
        handler_kwargs.setdefault("fit_start_time", train_seg[0])
        handler_kwargs.setdefault("fit_end_time", train_seg[1])

    handler_cfg_copy["kwargs"] = handler_kwargs

    kwargs = {
        "handler": handler_cfg_copy,
        "segments": segments,
    }

    if "step_len" in ds_cfg:
        kwargs["step_len"] = ds_cfg["step_len"]

    return {
        "class": ds_cfg["class"],
        "module_path": ds_cfg["module_path"],
        "kwargs": kwargs,
    }


# ============================================================
# GPU 参数注入
# ============================================================

def inject_gpu_params(model_cfg: dict) -> dict:
    """根据 GPU 可用性注入 GPU 参数。"""
    cfg = model_cfg.copy()
    kwargs = cfg.get("kwargs", {}).copy()
    model_class = cfg.get("class", "")

    if model_class == "LGBModel":
        kwargs["device"] = "gpu"
        kwargs["gpu_platform_id"] = 0
        kwargs["gpu_device_id"] = 0
    elif model_class == "XGBModel":
        kwargs["tree_method"] = "hist"
        kwargs["device"] = "cuda"

    cfg["kwargs"] = kwargs
    return cfg


def check_gpu_available() -> bool:
    """检测 GPU 是否可用。"""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# ============================================================
# 模型训练与预测
# ============================================================

def train_and_predict(
    model_cfg: dict,
    dataset: DatasetH,
    model_key: str,
    pred_days: int,
    cache_dir: Path,
    force_retrain: bool = False,
) -> pd.DataFrame:
    """
    训练模型并对测试集进行预测，返回 (score, label) DataFrame。

    结果缓存到 cache_dir 中以支持断点续跑。

    Parameters
    ----------
    model_cfg : dict
        模型配置。
    dataset : DatasetH
        数据集实例。
    model_key : str
        模型标识（用于缓存）。
    pred_days : int
        预测周期。
    cache_dir : Path
        模型缓存目录。
    force_retrain : bool
        是否强制重新训练。

    Returns
    -------
    pd.DataFrame
        索引 (datetime, instrument)，列 score, label。
    """
    import pickle

    m_cache = cache_dir / model_key
    if pred_days > 1:
        m_cache = cache_dir / f"{model_key}_pred{pred_days}d"
    m_cache.mkdir(parents=True, exist_ok=True)

    model_conf = model_cfg["model"].copy()

    # GPU
    has_gpu = check_gpu_available()
    if has_gpu:
        model_conf = inject_gpu_params(model_conf)

    # ── 训练 ──────────────────────────────────────
    train_done = m_cache / ".train_done"
    model_pkl = m_cache / "model.pkl"

    if force_retrain:
        for f in [train_done, model_pkl]:
            if f.exists():
                f.unlink()

    if train_done.exists():
        print(f"    [缓存] 训练已完成，跳过")
        model = init_instance_by_config(model_conf)
        if model_pkl.exists():
            with open(model_pkl, "rb") as f:
                model = pickle.load(f)
    else:
        print("    训练模型...")
        model = init_instance_by_config(model_conf)
        model.fit(dataset)
        train_done.touch()
        try:
            with open(model_pkl, "wb") as f:
                pickle.dump(model, f)
        except Exception as e:
            print(f"    模型保存失败(非致命): {e}")

    # ── 预测 ──────────────────────────────────────
    pred_cache = m_cache / "stock_pred_label.csv"
    if pred_cache.exists() and not force_retrain:
        print(f"    [缓存] 加载预测结果: {pred_cache}")
        pred_label = pd.read_csv(pred_cache, index_col=[0, 1])
        new_levels = [
            pd.to_datetime(pred_label.index.get_level_values(0)),
            pred_label.index.get_level_values(1),
        ]
        pred_label.index = pd.MultiIndex.from_arrays(
            new_levels, names=pred_label.index.names
        )
    else:
        print("    预测中...")
        pred = model.predict(dataset)
        pred_label = _extract_pred_label(pred, dataset)
        pred_label.to_csv(pred_cache)
        print(f"    已保存: {pred_cache}")

    return pred_label, model, m_cache


def _extract_pred_label(pred, dataset: DatasetH) -> pd.DataFrame:
    """从预测结果和数据集提取 score + label DataFrame。"""
    from qlib.data.dataset import TSDataSampler

    # 如果 pred 已经是 DataFrame
    if isinstance(pred, pd.DataFrame) and "label" in pred.columns:
        return pred[["score", "label"]].copy()

    # 统一预测为 Series
    if hasattr(pred, "columns"):
        pred = pred.iloc[:, 0]
    if not hasattr(pred, "name") or pred.name is None:
        pred.name = "score"

    # 获取 label
    label_df = dataset.prepare("test", col_set="label")
    if isinstance(label_df, TSDataSampler):
        raw_label = dataset.handler.fetch(col_set="label")
        label_df = raw_label.reindex(pred.index)
        label_df.columns = ["label"]
    elif isinstance(label_df.columns, pd.MultiIndex):
        label_df.columns = label_df.columns.droplevel(1)
    label_df.columns = ["label"]

    result = pd.concat([label_df, pred], axis=1, sort=True).reindex(label_df.index)
    return result
