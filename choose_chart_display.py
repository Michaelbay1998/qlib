#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Qlib 图表显示工具 - 终端版本
此脚本允许用户选择使用哪种图表显示方式
"""

import subprocess
import sys
import os

def main():
    print("Qlib 图表显示工具")
    print("请选择图表显示方式：")
    print("1. Plotly - 在浏览器中显示图表")
    print("2. Matplotlib - 在GUI窗口中显示图表（类似plt.show()方式）")

    choice = input("请输入选择 (1 或 2): ").strip()

    if choice == "1":
        print("\n启动 Plotly 版本...")
        print("图表将在浏览器中显示，并保存到 todo 目录中")

        # 运行Plotly版本
        result = subprocess.run([
            sys.executable,
            os.path.join("todo", "mytest_disp_working.py")
        ], capture_output=True, text=True)

        if result.returncode == 0:
            print("\n✓ 图表已成功显示和保存！")
            print("文件位置：")
            print("- todo/score_ic_analysis.png")
            print("- todo/report_analysis.png")
        else:
            print(f"\n✗ 运行失败: {result.stderr}")

    elif choice == "2":
        print("\n启动 Matplotlib 版本...")
        print("图表将在GUI窗口中显示，并保存到 todo 目录中")

        # 运行Matplotlib版本
        result = subprocess.run([
            sys.executable,
            os.path.join("todo", "mytest_disp_matplotlib_optimized.py")
        ], capture_output=True, text=True)

        if result.returncode == 0:
            print("\n✓ 图表已成功显示和保存！")
            print("文件位置：")
            print("- todo/mat_score_ic_analysis.png")
            print("- todo/mat_report_analysis.png")
        else:
            print(f"\n✗ 运行失败: {result.stderr}")

    else:
        print("\n无效的选择，请输入 1 或 2")

if __name__ == "__main__":
    main()