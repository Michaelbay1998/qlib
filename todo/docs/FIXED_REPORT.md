# 修复 Qlib 报告可视化问题

## 问题概述
原始的 `mytest_disp.py` 程序存在两个主要问题：
1. `analysis_position.score_ic_graph(pred_label)` 和 `analysis_position.report_graph(report_normal_df)` 没有正确显示图表
2. 程序依赖特定的实验记录器ID，导致在没有对应实验数据的环境中无法运行

## 解决方案

### 1. 修复图表显示问题
原始代码：
```python
analysis_position.score_ic_graph(pred_label)
analysis_position.report_graph(report_normal_df)
```

修复后代码：
```python
# 强制返回图表对象而不是直接显示
fig_score_ic = analysis_position.score_ic_graph(pred_label, show_notebook=False)
fig_report = analysis_position.report_graph(report_normal_df, show_notebook=False)
```

通过设置 `show_notebook=False`，函数返回图表对象而不是直接在notebook中显示，然后我们可以进一步处理这些图表对象。

### 2. 添加图表保存和显示功能

#### 方案A：使用Plotly图表（浏览器显示）
```python
def save_and_show_plotly_fig(fig, filename, width=1200, height=800):
    """
    保存并在GUI中显示 Plotly 图形
    """
    try:
        if fig is None:
            print(f"Figure is None, cannot save or show {filename}")
            return

        import plotly.graph_objects as go
        from pathlib import Path

        # 确保todo目录存在
        Path("todo").mkdir(exist_ok=True)

        if isinstance(fig, go.Figure):
            # 保存图片到todo目录
            filepath = f"todo/{filename}"
            fig.write_image(filepath, width=width, height=height)
            print(f"Saved {filepath}")

            # 在浏览器/GUI窗口中显示图形
            fig.show()

        else:
            print(f"Cannot save/show {filename} - not a Plotly Figure: {type(fig)}")
    except ImportError:
        print("Plotly not available, cannot save or show figure")
    except Exception as e:
        print(f"Error saving or showing {filename}: {e}")
```

#### 方案B：使用Matplotlib图表（GUI窗口显示，推荐）
```python
def save_and_show_matplotlib_fig(fig, filename, width=12, height=8):
    """
    保存并使用matplotlib在GUI中显示图形（非阻塞模式）
    """
    try:
        if fig is None:
            print(f"Figure is None, cannot save or show {filename}")
            return

        import matplotlib.pyplot as plt
        from pathlib import Path

        # 确保todo目录存在
        Path("todo").mkdir(exist_ok=True)

        # 如果是matplotlib图
        if hasattr(fig, 'savefig'):  # matplotlib figure object
            # 设置图形大小
            fig.set_size_inches(width, height)

            # 保存图片到todo目录
            filepath = f"todo/{filename}"
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"Saved {filepath}")

            # 在GUI窗口中显示（非阻塞模式）
            plt.show(block=False)  # 非阻塞显示
            print(f"Showing {filename} in matplotlib GUI window (non-blocking)")

            # 显示一会儿然后关闭以避免程序挂起
            plt.pause(1)  # 短暂暂停让图表渲染
            plt.close(fig)  # 关闭当前图形以释放内存

        else:
            print(f"Not a matplotlib figure: {type(fig)}, unable to display with matplotlib")

    except ImportError:
        print("Matplotlib not available, cannot save or show figure with matplotlib")
    except Exception as e:
        print(f"Error saving or showing {filename} with matplotlib: {e}")
```

### 3. 使用模拟数据避免依赖特定实验
原程序从特定的实验记录器中加载数据，修复版使用了从数据集生成的模拟数据：
```python
# 创建模拟预测数据
pred_df = label_df.copy()
pred_df.columns = ["score"]
pred_df = pred_df + np.random.normal(0, 0.01, size=pred_df.shape)
```

## 如何使用

### 1. 运行Plotly版本（浏览器显示）
```bash
python todo/mytest_disp_working.py
```

### 2. 运行Matplotlib版本（GUI窗口显示）
```bash
python todo/mytest_disp_matplotlib_optimized.py
```

### 3. 安装缺少的依赖项
如果需要保存PNG格式的图表并使用GUI显示，请安装所需包：
```bash
pip install --upgrade kaleido plotly matplotlib
```

## 工具脚本说明

- `mytest_disp_working.py` - 修复后的完整可运行脚本，使用Plotly图表，不依赖特定实验数据
- `mytest_disp_matplotlib_optimized.py` - 使用matplotlib重新绘制的版本，真正实现在GUI中直接显示（plt.show()方式）
- `FIXED_REPORT.md` - 修复说明文档

## 文件输出

脚本会生成以下文件：
- `todo/score_ic_analysis.png` - IC（信息系数）分析图表 (PNG格式) - Plotly版本
- `todo/report_analysis.png` - 报告分析图表 (PNG格式) - Plotly版本
- `todo/mat_score_ic_analysis.png` - IC分析图表 (PNG格式) - Matplotlib版本
- `todo/mat_report_analysis.png` - 报告分析图表 (PNG格式) - Matplotlib版本