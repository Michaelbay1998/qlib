#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基金持仓净值占比等比例放大工具
================================

功能: 读取 全部自选评分已选持仓股票 表，假设每只基金列出的股票即为其全部持仓，
      将"净值占比"等比例放大至合计 100%，写入"模拟占比"字段。

原理: 模拟占比 = (净值占比 / 该基金+报告期的净值占比之和) * 100

特性:
  - 分块读取，支持千万级数据量
  - 两遍扫描：第一遍聚合各组总和，第二遍计算并回写
  - 零和组（净值占比全为 0）统一设为 0，避免除零
  - 使用 序号 主键精确更新，避免整表覆写

用法: python handledata/scale_fund_holdings.py
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 配置
# ============================================================
DB_PATH = r"C:\sqlite\qlib.db"
TABLE_NAME = "全部自选评分备选持仓股票"
CHUNK_SIZE = 100_000  # 分块大小，可根据内存调整

# 列索引（由 PRAGMA table_info 确定，避免编码问题）
# idx=0:  序号        INTEGER  PRIMARY KEY (自增)
# idx=1:  代码        TEXT     基金代码
# idx=2:  名称        TEXT     基金名称
# idx=3:  报告名称    TEXT     报告期
# idx=4:  股票代码    TEXT     股票代码
# idx=5:  股票名称    TEXT     股票名称
# idx=11: 净值占比    REAL     净值占比（原始）
# idx=15: 模拟占比    REAL     模拟占比（目标字段）


def get_column_names(conn: sqlite3.Connection) -> list:
    """通过 PRAGMA 获取列名（避免硬编码中文产生编码问题）"""
    cols = conn.execute(f'PRAGMA table_info("{TABLE_NAME}")').fetchall()
    return [col[1] for col in cols]


def compute_group_sums(conn: sqlite3.Connection, col_names: list) -> dict:
    """
    第一遍扫描：分块读取，累加每个 (基金代码, 报告期) 组的净值占比之和。

    返回: {(fund_code, period): sum_of_ratios}
    """
    fund_col = col_names[1]    # 代码
    period_col = col_names[3]  # 报告名称
    ratio_col = col_names[11]  # 净值占比

    group_sums: dict[tuple, float] = {}

    sql = f'SELECT "{fund_col}", "{period_col}", "{ratio_col}" FROM "{TABLE_NAME}"'
    chunk_num = 0

    for chunk in pd.read_sql_query(sql, conn, chunksize=CHUNK_SIZE):
        chunk_num += 1
        # 按基金+报告期分组，累加净值占比
        grp = chunk.groupby([fund_col, period_col], sort=False)[ratio_col].sum()
        for (fund, period), s in grp.items():
            key = (fund, period)
            group_sums[key] = group_sums.get(key, 0.0) + s

        if chunk_num % 10 == 0:
            print(f"  [第一遍] 已处理 {chunk_num * CHUNK_SIZE:>10,} 行, "
                  f"当前 {len(group_sums):,} 组")

    print(f"  [第一遍] 完成: 共 {chunk_num * CHUNK_SIZE - (CHUNK_SIZE - len(chunk)) if chunk_num > 0 else 0:,} "
          f"行, {len(group_sums):,} 组")
    return group_sums


def scale_and_update(conn: sqlite3.Connection, col_names: list,
                     group_sums: dict) -> int:
    """
    第二遍扫描：分块读取，计算 模拟占比 = 净值占比 / 组总和 * 100，回写数据库。

    返回: 更新的行数
    """
    pk_col = col_names[0]      # 序号
    fund_col = col_names[1]    # 代码
    period_col = col_names[3]  # 报告名称
    ratio_col = col_names[11]  # 净值占比
    sim_col = col_names[15]    # 模拟占比

    total_updated = 0
    chunk_num = 0

    sql = (f'SELECT "{pk_col}", "{fund_col}", "{period_col}", '
           f'"{ratio_col}" FROM "{TABLE_NAME}"')

    for chunk in pd.read_sql_query(sql, conn, chunksize=CHUNK_SIZE):
        chunk_num += 1

        # 计算缩放后的占比
        keys = list(zip(chunk[fund_col], chunk[period_col]))
        sums = np.array([group_sums.get(k, 0.0) for k in keys])
        ratios = chunk[ratio_col].values

        # 避免除零：sum=0 的组，模拟占比设为 0
        with np.errstate(divide="ignore", invalid="ignore"):
            scaled = np.where(sums > 0, ratios / sums * 100.0, 0.0)
        scaled = np.round(scaled, 2)  # 保留 2 位小数，与净值占比一致

        # 批量 UPDATE
        rows_to_update = list(zip(scaled, chunk[pk_col]))
        cursor = conn.executemany(
            f'UPDATE "{TABLE_NAME}" SET "{sim_col}" = ? WHERE "{pk_col}" = ?',
            [(float(v), int(pk)) for v, pk in rows_to_update],
        )
        conn.commit()

        total_updated += len(chunk)

        if chunk_num % 10 == 0:
            print(f"  [第二遍] 已更新 {total_updated:>10,} 行")

    print(f"  [第二遍] 完成: 共更新 {total_updated:,} 行")
    return total_updated


def validate(conn: sqlite3.Connection, col_names: list) -> bool:
    """验证结果：每组基金+报告期的模拟占比之和应接近 100%"""
    fund_col = col_names[1]
    period_col = col_names[3]
    sim_col = col_names[15]

    df = pd.read_sql_query(
        f'SELECT "{fund_col}", "{period_col}", "{sim_col}" FROM "{TABLE_NAME}"',
        conn,
    )
    grp = df.groupby([fund_col, period_col])[sim_col].sum()

    # 允许浮点误差
    ok = grp.apply(lambda x: abs(x - 100.0) < 1.0 if x > 0 else x == 0.0)
    n_bad = (~ok).sum()

    if n_bad == 0:
        print(f"  [验证] 全部 {len(grp)} 组通过 ✓")
        return True
    else:
        print(f"  [验证] {n_bad} 组模拟占比之和不接近 100%:")
        bad_groups = grp[~ok]
        for (fund, period), s in bad_groups.head(10).items():
            print(f"    {fund} {period}: sum={s:.4f}%")
        return False


def main():
    print("=" * 60)
    print("  基金持仓净值占比 → 模拟占比 等比例缩放")
    print("=" * 60)

    conn = sqlite3.connect(DB_PATH)
    col_names = get_column_names(conn)

    print(f"\n数据库: {DB_PATH}")
    print(f"表名: {TABLE_NAME}")
    print(f"列数: {len(col_names)}")
    print(f"分块大小: {CHUNK_SIZE:,} 行/块")

    # ── 第一遍：聚合各组总和 ─────────────────────
    print("\n── 第一遍扫描：计算各组净值占比总和 ──")
    group_sums = compute_group_sums(conn, col_names)

    # 统计
    n_groups = len(group_sums)
    zero_groups = sum(1 for s in group_sums.values() if s == 0.0)
    print(f"\n  组数统计:")
    print(f"    总组数: {n_groups:,}")
    print(f"    零和组: {zero_groups} (设为 0)")
    if n_groups > 0:
        sums = list(group_sums.values())
        print(f"    总和范围: [{min(sums):.2f}%, {max(sums):.2f}%]")
        print(f"    总和均值: {np.mean(sums):.2f}%")

    # ── 第二遍：计算模拟占比并回写 ───────────────
    print("\n── 第二遍扫描：计算模拟占比并写入数据库 ──")
    n_updated = scale_and_update(conn, col_names, group_sums)

    # ── 验证 ─────────────────────────────────────
    print("\n── 验证结果 ──")
    ok = validate(conn, col_names)

    conn.close()

    print(f"\n{'=' * 60}")
    print(f"  完成: 处理 {n_updated:,} 行, {n_groups:,} 组"
          f"{' ✓' if ok else ' ✗ (存在异常组)'}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
