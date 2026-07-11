#!/usr/bin/env python3
"""
基金因子选基 + ML模型交易系统 入口。

用法:
    cd qlib项目根目录
    python -m my_work.main

所有配置在 my_work/config/config.yaml 中设置。
"""

import multiprocessing as mp
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ── 限制并发 ────────────────────────────────────────
import os
os.environ["NUMEXPR_MAX_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["LOKY_MAX_CPU_COUNT"] = "2"

# ── 确保项目根目录在路径中 ─────────────────────────
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))
# 使 my_work 包可导入
_my_work_root = Path(__file__).resolve().parent.parent
if str(_my_work_root) not in sys.path:
    sys.path.insert(0, str(_my_work_root))


def main():
    from my_work.src.pipeline import Pipeline

    #pipeline = Pipeline("my_work/config/config.yaml")
    pipeline = Pipeline("config/config.yaml")
    pipeline.run()


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
