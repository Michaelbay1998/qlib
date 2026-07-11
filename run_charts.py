#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Qlib 图表显示工具 - 终端版本
此脚本将在终端中显示图表并将其保存到 todo 目录
"""

import subprocess
import sys
import os

def main():
    print("启动 Qlib 图表显示工具...")
    print("图表将在终端中显示，并保存到 todo 目录中")

    # 运行主程序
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

if __name__ == "__main__":
    main()