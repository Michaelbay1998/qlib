#!/usr/bin/env python3
"""
多模型量化基准测试入口。

用法:
    cd qlib 项目根目录
    python -m todo.main

所有配置在 todo/model_config.yaml 中设置。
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
os.environ["JOBLIB_NUM_CPU"] = "2"

# ── 确保项目根目录在路径中 ─────────────────────────
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def main():
    from todo.src.pipeline import Pipeline

    config_path = Path(__file__).resolve().parent / "model_config.yaml"
    pipeline = Pipeline(str(config_path))
    pipeline.run()


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
