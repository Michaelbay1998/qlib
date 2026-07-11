#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
用于显示和保存 Qlib 分析图表的工具脚本
此脚本修复了原 mytest_disp.py 中的图表显示问题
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
        print("- score_ic_analysis.png (图像文件)")
        print("- score_ic_analysis.html (用于浏览器显示)")
        print("- report_analysis.png (图像文件)")
        print("- report_analysis.html (用于浏览器显示)")

        print("\n图表已经保存并在浏览器中打开 (HTML 版本)")
        print("如果浏览器没有自动打开，您可以手动打开 HTML 文件进行查看")
    else:
        print("✗ 可视化脚本运行失败:")
        print(result.stderr)

if __name__ == "__main__":
    run_visualization()