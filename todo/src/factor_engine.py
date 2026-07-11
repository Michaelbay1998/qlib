#!/usr/bin/env python3
"""因子计算与模型训练引擎。

负责 Qlib 初始化、XGBoost 标签修补、数据集配置构建、GPU 参数注入、训练与预测。
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from qlib.data.dataset import TSDataSampler
from qlib.data.dataset.handler import DataHandlerLP
from qlib.utils import init_instance_by_config

from .utils import check_gpu_available, get_project_root


# ============================================================
# Qlib 初始化（幂等）
# ============================================================

_qlib_initialized: bool = False


def init_qlib(provider_uri: str) -> None:
    """初始化 Qlib（仅执行一次）。"""
    global _qlib_initialized
    if _qlib_initialized:
        return
    import qlib
    from qlib.constant import REG_CN
    provider_path = str(get_project_root() / provider_uri)
    qlib.init(provider_uri=provider_path, region=REG_CN)
    _qlib_initialized = True
    print(f"  Qlib 已初始化: {provider_path}")


# ============================================================
# XGBoost NaN/inf 标签修补
# ============================================================

def patch_xgboost_fit() -> None:
    """为 XGBModel.fit 添加 NaN/inf 标签过滤，避免 xgboost 因非法标签值崩溃。"""
    try:
        from qlib.contrib.model.xgboost import XGBModel
    except ImportError:
        return

    import xgboost as xgb
    from qlib.data.dataset.weight import Reweighter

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
            print(f"  [xgboost] 训练集丢弃 {n_train_drop} 个 NaN/inf 标签样本")
            x_train = x_train.loc[train_finite]
            y_train_1d = y_train_1d[train_finite]
        if n_valid_drop > 0:
            print(f"  [xgboost] 验证集丢弃 {n_valid_drop} 个 NaN/inf 标签样本")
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


def patch_catboost_fit() -> None:
    """为 CatBoostModel.fit 添加 NaN/inf 标签过滤。

    CatBoost 的 RMSE loss 不接受 NaN target（与 LightGBM 不同），Alpha158_101 的
    label 边缘有 NaN 会导致崩溃。本补丁镜像 patch_xgboost_fit，在训练前丢弃 NaN/inf 标签。
    """
    try:
        from qlib.contrib.model.catboost_model import CatBoostModel
    except ImportError:
        return

    import numpy as np
    from catboost import CatBoost, Pool
    from catboost.utils import get_gpu_device_count
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.data.dataset.weight import Reweighter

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
        if df_train.empty or df_valid.empty:
            raise ValueError("Empty data from dataset, please check your dataset config.")
        x_train, y_train = df_train["feature"], df_train["label"]
        x_valid, y_valid = df_valid["feature"], df_valid["label"]

        if y_train.values.ndim == 2 and y_train.values.shape[1] == 1:
            y_train_1d = np.squeeze(y_train.values)
            y_valid_1d = np.squeeze(y_valid.values)
        else:
            raise ValueError("CatBoost doesn't support multi-label training")

        # ── 过滤 NaN / inf 标签 ─────────────────
        train_finite = np.isfinite(y_train_1d)
        valid_finite = np.isfinite(y_valid_1d)
        n_train_drop = int((~train_finite).sum())
        n_valid_drop = int((~valid_finite).sum())
        if n_train_drop > 0:
            print(f"  [catboost] 训练集丢弃 {n_train_drop} 个 NaN/inf 标签样本")
            x_train = x_train.loc[train_finite]
            y_train_1d = y_train_1d[train_finite]
        if n_valid_drop > 0:
            print(f"  [catboost] 验证集丢弃 {n_valid_drop} 个 NaN/inf 标签样本")
            x_valid = x_valid.loc[valid_finite]
            y_valid_1d = y_valid_1d[valid_finite]

        if reweighter is None:
            w_train, w_valid = None, None
        elif isinstance(reweighter, Reweighter):
            w_train = reweighter.reweight(df_train).values
            w_valid = reweighter.reweight(df_valid).values
            if n_train_drop > 0:
                w_train = w_train[train_finite]
            if n_valid_drop > 0:
                w_valid = w_valid[valid_finite]
        else:
            raise ValueError("Unsupported reweighter type.")

        train_pool = Pool(data=x_train, label=y_train_1d, weight=w_train)
        valid_pool = Pool(data=x_valid, label=y_valid_1d, weight=w_valid)

        self._params["iterations"] = num_boost_round
        self._params["early_stopping_rounds"] = early_stopping_rounds
        self._params["verbose_eval"] = verbose_eval
        self._params["task_type"] = "GPU" if get_gpu_device_count() > 0 else "CPU"
        self.model = CatBoost(self._params, **kwargs)
        self.model.fit(train_pool, eval_set=valid_pool, use_best_model=True, **kwargs)

        er = self.model.get_evals_result()
        evals_result["train"] = list(er["learn"].values())[0]
        evals_result["valid"] = list(er["validation"].values())[0]

    CatBoostModel.fit = _safe_fit


# ============================================================
# 数据集配置构建
# ============================================================

def build_dataset_config(
    model_cfg: dict,
    handler_cfg: dict,
    segments: dict,
    instruments: list,
    pred_days: int = 1,
) -> dict:
    """为指定模型构建完整数据集配置。

    handler_cfg 已由 build_handler_config 组装（含 class/module_path/kwargs + instruments + pred_days）。
    本函数合并模型 dataset 段的 extra_handler_kwargs（FilterCol / RobustZScoreNorm 等）与
    TSDatasetH/MTSDatasetH 的 step_len 等参数。
    """
    ds_cfg = model_cfg["dataset"].copy()
    handler_cfg = handler_cfg.copy()
    handler_kwargs = handler_cfg["kwargs"].copy()
    # instruments + pred_days 已在 build_handler_config 注入；幂等再设一次
    handler_kwargs["instruments"] = instruments
    handler_kwargs["pred_days"] = pred_days

    ds_class = ds_cfg["class"]

    # 合并额外处理器（FilterCol / RobustZScoreNorm / Fillna 等）
    extra = ds_cfg.pop("extra_handler_kwargs", {})
    if extra:
        for key, val in extra.items():
            handler_kwargs[key] = val
        # TSDatasetH / MTSDatasetH 需要 fit_start_time / fit_end_time
        train_seg = segments["train"]
        handler_kwargs.setdefault("fit_start_time", train_seg[0])
        handler_kwargs.setdefault("fit_end_time", train_seg[1])

    handler_cfg["kwargs"] = handler_kwargs

    kwargs = {
        "handler": handler_cfg,
        "segments": segments,
    }

    # TSDatasetH: step_len；MTSDatasetH: seq_len + 额外参数
    if ds_class == "MTSDatasetH":
        kwargs["seq_len"] = ds_cfg.get("step_len", 60)
        kwargs["num_states"] = ds_cfg.get("num_states", 3)
        kwargs["batch_size"] = ds_cfg.get("batch_size", 1024)
        kwargs["memory_mode"] = ds_cfg.get("memory_mode", "sample")
        kwargs["drop_last"] = ds_cfg.get("drop_last", True)
    elif "step_len" in ds_cfg:
        kwargs["step_len"] = ds_cfg["step_len"]

    return {
        "class": ds_class,
        "module_path": ds_cfg["module_path"],
        "kwargs": kwargs,
    }


# ============================================================
# GPU 参数注入
# ============================================================

def inject_gpu_params(model_cfg: dict) -> dict:
    """根据 GPU 可用性注入 GPU 参数。"""
    cfg = model_cfg.copy()
    kwargs = cfg["kwargs"].copy()
    model_class = cfg["class"]

    if model_class == "LGBModel":
        kwargs["device"] = "gpu"
        kwargs["gpu_platform_id"] = 0
        kwargs["gpu_device_id"] = 0
    elif model_class == "XGBModel":
        kwargs["tree_method"] = "hist"
        kwargs["device"] = "cuda"
    elif model_class in ("LSTM", "GRU", "ALSTM", "SFM", "DNNModelPytorch"):
        kwargs["GPU"] = 0
    elif model_class == "TRAModel":
        # TRA 不使用 GPU 参数，由 PyTorch 内部管理
        pass
    # CatBoost, Linear, DoubleEnsemble 不需要 GPU 参数

    cfg["kwargs"] = kwargs
    return cfg


# ============================================================
# 训练与预测
# ============================================================

def train_and_predict(
    model_cfg: dict,
    dataset,
    m_cache: Path,
    use_gpu: bool,
    force_retrain: bool = False,
):
    """训练模型并对测试集预测，返回 (pred_label, model)。

    model_cfg 应已应用 apply_factor_lib_overrides（d_feat/input_dim/processors）。
    训练与预测结果缓存到 m_cache，支持断点续跑。
    """
    model_conf = model_cfg["model"].copy()

    has_gpu = check_gpu_available()
    if use_gpu and has_gpu:
        model_conf = inject_gpu_params(model_conf)

    # ── 训练 ──────────────────────────────────────
    train_done = m_cache / ".train_done"
    model_pkl = m_cache / "model.pkl"

    if force_retrain:
        for f in [train_done, model_pkl]:
            if f.exists():
                f.unlink()

    if train_done.exists():
        print("  [缓存] 训练已完成，跳过")
        model = init_instance_by_config(model_conf)
        if model_pkl.exists():
            try:
                with open(model_pkl, "rb") as f:
                    model = pickle.load(f)
                print(f"  [缓存] 模型已加载: {model_pkl}")
            except Exception as e:
                print(f"  模型加载失败: {e}，因子重要性将跳过")
    else:
        print("  训练模型...")
        model = init_instance_by_config(model_conf)
        model.fit(dataset)
        train_done.touch()
        try:
            with open(model_pkl, "wb") as f:
                pickle.dump(model, f)
            print(f"  模型已保存: {model_pkl}")
        except Exception as e:
            print(f"  模型保存失败(非致命): {e}")

    # ── 预测 ──────────────────────────────────────
    pred_cache = m_cache / "pred_label.csv"
    if pred_cache.exists() and not force_retrain:
        print(f"  [缓存] 加载预测结果: {pred_cache}")
        pred_label = pd.read_csv(pred_cache, index_col=[0, 1])
        new_levels = [
            pd.to_datetime(pred_label.index.get_level_values(0)),
            pred_label.index.get_level_values(1),
        ]
        pred_label.index = pd.MultiIndex.from_arrays(
            new_levels, names=pred_label.index.names
        )
    else:
        print("  预测中...")
        pred = model.predict(dataset)
        pred_label = _extract_pred_label(pred, dataset)
        pred_label.to_csv(pred_cache)
        print(f"  已保存: {pred_cache}")

    return pred_label, model


def _extract_pred_label(pred, dataset) -> pd.DataFrame:
    """从预测结果和数据集提取 score + label DataFrame。"""
    # TRA 模型: pred 已是带 score+label 列的 DataFrame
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
