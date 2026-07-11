#!/usr/bin/env python3
"""通用工具：股票池读取、GPU 检测、目录与缓存管理、特征名常量。"""

from pathlib import Path

import pandas as pd


# ============================================================
# 项目根目录
# ============================================================

# src/utils.py → src/ → todo/ → 项目根
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def get_project_root() -> Path:
    """获取项目根目录。"""
    return _PROJECT_ROOT


# ============================================================
# Alpha158 全部因子名（按顺序，含 LABEL0）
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


# ============================================================
# 股票池读取
# ============================================================

def get_instruments(conn_db: str, table_name: str = "全部自选评分已选持仓股票") -> list:
    """从 SQLite 数据库读取自定义股票池。

    将 '000001.SZ' 转换为 'SZ000001'，仅保留沪深两市代码。
    """
    import sqlite3

    conn = sqlite3.connect(conn_db)
    df = pd.read_sql_query(
        f'SELECT DISTINCT 股票代码 FROM "{table_name}"', conn
    )
    conn.close()

    def convert_code(x: str):
        if "." not in str(x):
            return None
        parts = str(x).split(".")
        if len(parts) != 2:
            return None
        market = parts[1]
        if market not in ("SZ", "SH"):
            return None
        return market + parts[0]

    return df["股票代码"].apply(convert_code).dropna().tolist()


# ============================================================
# GPU 检测
# ============================================================

def check_gpu_available() -> bool:
    """检测 GPU 是否可用。"""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# ============================================================
# 目录与缓存
# ============================================================

def ensure_dir(path: Path) -> Path:
    """确保目录存在。"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def clear_model_cache(m_cache: Path) -> None:
    """只删除模型训练/预测/回测缓存文件，保留其他文件（如 HIST 的 stock 文件）。"""
    cache_files = [
        ".train_done", "model.pkl", "pred_label.csv",
        "report_normal_df.csv", "positions.json",
        "ic_analysis.json", "accuracy_analysis.json",
        "factor_importance.csv", "cumulative_return.png",
    ]
    for fname in cache_files:
        fp = m_cache / fname
        if fp.exists():
            fp.unlink()
