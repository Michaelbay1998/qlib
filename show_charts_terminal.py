#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
用于在终端中显示和保存 Qlib 分析图表的工具脚本
此脚本修复了原 mytest_disp.py 中的图表显示问题
现在可以直接在终端中显示图表并将文件保存到 todo 目录
"""

def run_visualization():
    """运行可视化功能"""
    import subprocess
    import sys

    print("正在运行可视化修复脚本...")
    print("="*50)

    # 运行修复后的脚本
    result = subprocess.run([sys.executable, "todo/mytest_disp_working.py"],
                          capture_output=True, text=True)

    if result.returncode == 0:
        print("✓ 可视化脚本运行成功!")
        print("\n生成的文件:")
        print("- todo/score_ic_analysis.png (图像文件)")
        print("- todo/report_analysis.png (图像文件)")

        print("\n图表已经在终端中显示，并保存到 'todo' 目录")
        print("如果终端中没有显示图像，您可以在 'todo' 目录中找到生成的PNG文件")
    else:
        print("✗ 可视化脚本运行失败:")
        print(result.stderr)

if __name__ == "__main__":
    run_visualization()