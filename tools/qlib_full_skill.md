# Qlib 完整技能文档

## 概述
Qlib是一个开源的、面向人工智能的量化投资平台，旨在利用AI技术在量化投资中实现潜力、赋能研究和创造价值。它支持多种机器学习建模范式，包括监督学习、市场动态建模和强化学习。该平台包含完整的数据处理、模型训练和回测的ML流水线。

## 核心组件

### 1. 数据层 (Data Layer)
处理市场数据、日历、证券代码和特征，支持多种供应商（本地、客户端）

#### 主要功能：
- `D.instruments()`: 获取证券列表
- `D.features()`: 获取特征数据
- `D.calendar()`: 获取交易日历
- `D.list_instruments()`: 列出证券信息

#### 使用示例：
```python
from qlib.data import D

# 获取CSI300成分股
instruments = D.instruments('csi300')

# 获取特定股票的收盘价和换手率
features = D.features(instruments, ['$close', '$turnover'])

# 获取指定日期范围的交易日历
calendar = D.calendar(start_time='2020-01-01', end_time='2021-01-01')
```

### 2. 模型层 (Model Layer)
包含用于预测的多样化ML模型（LightGBM、XGBoost、神经网络等）

#### 支持的模型类型：
- 传统机器学习模型：GBDT、CatBoost、Linear Models
- 深度学习模型：LSTM、GRU、ALSTM、Transformer变体等
- 强化学习模型：用于订单执行等场景

#### 模型接口：
```python
# 通用模型接口
model.fit(dataset)
predictions = model.predict(dataset)
```

### 3. 工作流层 (Workflow Layer)
管理端到端研究流水线并进行实验跟踪

#### 主要功能：
- `R.start()`: 启动实验上下文
- `R.log_params()`: 记录参数
- `R.log_metrics()`: 记录指标
- `R.save_objects()`: 保存对象
- `R.load_object()`: 加载对象

#### 使用示例：
```python
from qlib.workflow import R

with R.start(experiment_name='my_experiment'):
    # 记录参数
    R.log_params(learning_rate=0.01)

    # 拟合模型
    model.fit(dataset)

    # 记录指标
    R.log_metrics(accuracy=0.85)

    # 保存模型
    R.save_objects(**{"model.pkl": model})
```

### 4. 回测层 (Backtest Layer)
模拟交易策略并评估性能

#### 主要组件：
- `Account`: 账户管理
- `Exchange`: 交易所模拟
- `Executor`: 执行器
- `Decision`: 决策制定

#### 使用示例：
```python
from qlib.backtest import backtest, executor

# 设置回测参数
backtest_config = {
    "start_time": "2020-01-01",
    "end_time": "2021-01-01",
    "account": 1000000,
    "benchmark": "SH000300"
}

# 运行回测
result = backtest(backtest_config)
```

### 5. 报告层 (Report Layer)
提供模型预测和投资组合表现分析

### 6. 强化学习框架 (RL Framework)
支持订单执行和交易策略的强化学习

## 初始化和配置

### 初始化Qlib
```python
import qlib

# 使用默认配置初始化
qlib.init()

# 使用自定义配置初始化
qlib.init(
    provider_uri="~/.qlib/qlib_data/cn_data",
    region="cn"
)
```

### 从YAML配置文件初始化
```python
from qlib import init_from_yaml_conf

init_from_yaml_conf("config.yaml")
```

## 数据集处理器

Qlib提供标准的数据集处理接口，例如：
- Alpha158处理器：用于获取标准化的Alpha158特征集
- Alpha360处理器：用于获取标准化的Alpha360特征集

```python
from qlib.data.dataset import DatasetH

# 使用预定义的数据集处理器
dataset = DatasetH(config, segments)
```

## CLI工具

Qlib提供命令行接口：
- `qrun`: 运行工作流配置文件
- `qdata`: 获取和处理数据

```bash
# 运行配置文件
qrun examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml

# 获取数据
python -m qlib.cli.data qlib_data --target_dir ~/.qlib/qlib_data/cn_data --region cn
```

## 关键概念

1. **实验记录**: 使用全局记录器`R`跟踪实验
2. **数据访问**: 使用全局数据处理器`D`访问数据
3. **配置系统**: 使用分层配置系统在`qlib.config.C`中管理配置
4. **数据集处理器**: 使用Alpha158、Alpha360等处理器获取标准化特征集

## 常见工作流程

1. 初始化Qlib
2. 准备数据集
3. 选择和配置模型
4. 训练模型并记录实验
5. 生成预测
6. 运行回测
7. 分析结果

## 最佳实践

- 在使用任何数据或模型函数之前，始终使用`qlib.init()`初始化Qlib
- 使用工作流系统（`R`记录器）正确跟踪实验和结果
- `qlib/config.py`中的数据路径应与实际数据位置匹配
- 注意pandas版本兼容性 - 新版本可能对groupby操作造成问题
- 开发新模型时，请确保遵循模型库中现有的接口模式