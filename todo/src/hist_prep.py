#!/usr/bin/env python3
"""HIST 模型预处理：创建 stock2concept.npy 与 stock_index.npy。

HIST 需要股票→概念映射矩阵。本实现按股票代码尾号分 10 个合成概念（真实场景应替换为行业/概念板块）。
加入股票池尺寸守卫：若已有 npy 与当前股票池数量不一致，自动重建，避免维度错位。
"""

from pathlib import Path

import numpy as np

from .utils import ensure_dir


def prepare_hist_files(instruments: list, cache_dir: Path) -> None:
    """为 HIST 模型创建 stock2concept.npy 和 stock_index.npy（带池尺寸守卫）。"""
    hist_dir = ensure_dir(cache_dir / "hist")
    stock_index_path = hist_dir / "stock_index.npy"
    stock2concept_path = hist_dir / "stock2concept.npy"

    n_stocks = len(instruments)

    # ── 池尺寸守卫：若已有文件但股票数不符，删后重建 ──
    if stock_index_path.exists():
        try:
            existing = np.load(str(stock_index_path), allow_pickle=True).item()
            if len(existing) != n_stocks:
                print(f"  [HIST预处理] 股票池数量变化（{len(existing)}→{n_stocks}），重建映射文件")
                for fp in [stock_index_path, stock2concept_path]:
                    if fp.exists():
                        fp.unlink()
            elif stock2concept_path.exists():
                print(f"  [HIST预处理] 文件已存在且股票数匹配（{n_stocks}），跳过")
                return
        except Exception as e:
            print(f"  [HIST预处理] 校验旧文件失败({e})，重建")
            for fp in [stock_index_path, stock2concept_path]:
                if fp.exists():
                    fp.unlink()

    # ── 重建 ──────────────────────────────────────
    stock_index = {inst: i for i, inst in enumerate(instruments)}
    np.save(str(stock_index_path), stock_index)

    n_concepts = 10
    stock2concept = np.zeros((n_stocks + 1, n_concepts), dtype=np.float32)
    for i, inst in enumerate(instruments):
        # 取股票代码数字部分的最后一位作为概念 ID
        code_num = "".join(c for c in inst if c.isdigit())
        concept_id = int(code_num[-1]) if code_num else 0
        stock2concept[i, concept_id] = 1.0
    stock2concept[n_stocks, 0] = 1.0  # unknown stock → concept 0

    np.save(str(stock2concept_path), stock2concept)
    print(f"  [HIST预处理] 已创建: {stock_index_path} ({n_stocks} stocks)")
    print(f"  [HIST预处理] 已创建: {stock2concept_path} shape={stock2concept.shape}")
