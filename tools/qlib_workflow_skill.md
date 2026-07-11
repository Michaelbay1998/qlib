# Qlib Workflow Component Claude 技能文档

## 概述
Qlib Workflow组件是Qlib量化投资平台的实验管理和记录系统，提供了类似MLflow的API但具有更丰富的功能。该组件允许用户追踪机器学习模型的训练过程、保存模型对象、记录参数和指标。

## 核心组件

### 1. QlibRecorder (全局变量R)
QlibRecorder是全局记录器实例，通常通过别名`R`使用。

#### 主要方法：
- `R.start()`: 启动实验上下文管理器
- `R.log_params()`: 记录参数
- `R.log_metrics()`: 记录指标
- `R.save_objects()`: 保存对象到记录器
- `R.load_object()`: 从记录器加载对象
- `R.get_recorder()`: 获取当前记录器
- `R.get_exp()`: 获取实验实例
- `R.list_experiments()`: 列出所有实验
- `R.search_records()`: 搜索记录

### 2. 实验(Experiment)
代表一次完整的实验过程。

### 3. 记录器(Recorder)
负责记录单个实验的具体运行信息。

## 使用示例

### 启动新实验
```python
import qlib
from qlib.workflow import R

qlib.init()

# 启动新的实验和记录器
with R.start(experiment_name='test', recorder_name='recorder_1'):
    model.fit(dataset)
    R.log_params(learning_rate=0.01)
    R.log_metrics(train_loss=0.33, step=1)
```

### 恢复之前的实验
```python
# 恢复先前的实验和记录器
with R.start(experiment_name='test', recorder_name='recorder_1', resume=True):
    # 继续执行操作
    pass
```

### 保存和加载对象
```python
with R.start(experiment_name='test'):
    pred = model.predict(dataset)
    # 保存预测结果
    R.save_objects(**{"pred.pkl": pred}, artifact_path='prediction')

# 后续加载
rid = R.get_recorder().id
loaded_pred = R.get_recorder(recorder_id=rid).load_object("prediction/pred.pkl")
```

### 直接记录参数和指标
```python
# 直接记录（自动创建默认实验和记录器）
R.log_params(learning_rate=0.01)
R.log_metrics(train_loss=0.33, step=1)
```

## 工作流组件的重要特点

1. **上下文管理器设计**：使用`with R.start(...)`确保资源正确释放
2. **全局单例**：通过全局变量`R`访问记录器
3. **灵活的URI管理**：支持不同的存储后端（如MLflow服务器）
4. **自动代码差异记录**：自动记录未提交的代码变更
5. **异步日志记录**：提高性能
6. **对象序列化**：直接保存Python对象而非文件路径

## 与其他组件集成

Workflow组件与Qlib其他组件（如数据层、模型层）紧密集成，支持：
- 模型训练和验证结果记录
- 特征重要性保存
- 预测结果记录
- 回测结果分析

## 最佳实践

1. 总是在`with R.start(...)`块中执行需要记录的操作
2. 使用有意义的实验名称和记录器名称
3. 合理记录关键参数和评估指标
4. 对于大型对象，考虑压缩后再保存
5. 定期清理不需要的实验记录以节省空间

## 错误处理

- 如果没有正确初始化Qlib，记录器功能将不可用
- 尝试在活动实验外访问记录器可能会导致错误
- URI配置错误可能导致无法保存记录