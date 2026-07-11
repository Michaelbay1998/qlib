# CLAUDE.md

此文件为 Claude Code (claude.ai/code) 在处理此仓库代码时提供指导。

## 项目概述

Qlib 是一个开源的、面向人工智能的量化投资平台，旨在利用AI技术在量化投资中实现潜力、赋能研究和创造价值。它支持多种机器学习建模范式，包括监督学习、市场动态建模和强化学习。该平台包含完整的数据处理、模型训练和回测的ML流水线。

## 架构组件

Qlib 框架由以下关键组件组成：
- **数据层**: 处理市场数据、日历、证券代码和特征，支持多种供应商（本地、客户端）
- **模型层**: 包含用于预测的多样化ML模型（LightGBM、XGBoost、神经网络等）
- **工作流层**: 管理端到端研究流水线并进行实验跟踪
- **回测层**: 模拟交易策略并评估性能
- **报告层**: 提供模型预测和投资组合表现分析
- **RL框架**: 支持订单执行和交易策略的强化学习

## 开发命令

### 安装
```bash
pip install pyqlib
# 或从源码安装:
pip install .
# 或开发模式:
pip install -e .[dev]
```

### 初始化 Qlib
```python
import qlib
qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
```

### 运行实验
- 使用 `qrun` 命令运行工作流配置:
  ```bash
  qrun examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml
  ```

### 获取数据
- 使用CLI模块获取数据:
  ```bash
  python -m qlib.cli.data qlib_data --target_dir ~/.qlib/qlib_data/cn_data --region cn
  ```

### 测试
- 使用 pytest 运行测试:
  ```bash
  pytest tests/
  ```

## 关键文件和目录

- `qlib/__init__.py`: 主初始化逻辑
- `qlib/config.py`: 配置系统和常量
- `qlib/data/`: 核心数据基础设施
- `qlib/workflow/`: 实验管理和记录系统
- `qlib/model/`: 机器学习模型
- `qlib/backtest/`: 交易模拟和执行
- `qlib/cli/run.py`: qrun 命令行接口
- `examples/`: 示例工作流和配置
- `scripts/`: 数据收集和实用脚本

## 重要模式

1. **实验记录**: 使用全局记录器 `R` 跟踪实验:
   ```python
   from qlib.workflow import R
   with R.start(experiment_name="exp", recorder_name="rec"):
       # 你的建模代码
       R.log_metrics(score=0.95)
   ```

2. **数据访问**: 使用全局数据处理器 `D`:
   ```python
   from qlib.data import D
   instruments = D.instruments('csi500')
   features = D.features(instruments, ['$close', 'Ref($close, 1)'])
   ```

3. **配置系统**: Qlib 在 `qlib.config.C` 中使用分层配置系统

4. **数据集处理器**: 使用 Alpha158、Alpha360 等处理器获取标准化特征集

## 常见任务

- 添加新模型：在 `qlib.model.base` 中实现模型接口并注册
- 添加新数据集：扩展 `qlib.data.dataset` 中的 `DatasetH` 类
- 自定义回测：修改工作流配置中的 `backtest` 部分参数
- 运行多个模型：使用 `examples/run_all_model.py` 脚本

## 开发提示

- 在使用任何数据或模型函数之前，始终使用 `qlib.init()` 初始化 Qlib
- 使用工作流系统（`R` 记录器）正确跟踪实验和结果
- `qlib/config.py` 中的数据路径应与实际数据位置匹配
- 注意 pandas 版本兼容性 - 新版本可能对 groupby 操作造成问题
- 开发新模型时，请确保遵循模型库中现有的接口模式