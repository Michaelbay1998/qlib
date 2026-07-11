#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证 mytest_disp.py 修复结果的脚本
"""
import os
from pathlib import Path

def check_fixed_files():
    """检查修复后生成的文件"""
    print("=== Qlib 可视化修复验证 ===\n")

    # 检查修复后的脚本是否存在
    fixed_script = Path("todo/mytest_disp_working.py")
    if fixed_script.exists():
        print(f"[OK] 修复后的脚本存在: {fixed_script}")
    else:
        print(f"[FAIL] 修复后的脚本不存在: {fixed_script}")

    # 检查生成的图表文件
    chart_files = ["score_ic_analysis.png", "report_analysis.png"]
    for chart_file in chart_files:
        chart_path = Path(chart_file)
        if chart_path.exists():
            size = chart_path.stat().st_size
            print(f"[OK] 图表文件已生成: {chart_file} ({size} bytes)")
        else:
            print(f"[FAIL] 图表文件未生成: {chart_file}")

    # 检查说明文档
    readme_file = Path("todo/FIXED_REPORT.md")
    if readme_file.exists():
        print(f"[OK] 修复说明文档存在: {readme_file}")
    else:
        print(f"[FAIL] 修复说明文档不存在: {readme_file}")

    print("\n=== 修复摘要 ===")
    print("1. 修复了 analysis_position.score_ic_graph() 和 analysis_position.report_graph() 的显示问题")
    print("2. 通过设置 show_notebook=False 来返回图表对象而不是直接显示")
    print("3. 添加了 Kaleido 支持以导出 PNG 图像")
    print("4. 移除了对特定实验记录器的依赖")
    print("5. 使用模拟数据代替硬编码的实验数据")

if __name__ == "__main__":
    check_fixed_files()