# Qlib Workflow 技能

这个技能提供了对 Qlib Workflow 组件的功能访问，帮助用户管理量化投资实验的记录和追踪。

## 功能

1. **实验管理**：创建、启动和管理 Qlib 实验
2. **参数记录**：记录实验参数
3. **指标追踪**：记录实验指标和结果
4. **对象持久化**：保存和加载模型、预测结果等对象
5. **实验查询**：搜索和列出已有的实验记录

## 命令

### 启动实验
```
# 启动新实验
with R.start(experiment_name='实验名称', recorder_name='记录器名称'):
    # 执行实验代码
    pass

# 恢复之前的实验
with R.start(experiment_name='实验名称', recorder_name='记录器名称', resume=True):
    # 继续实验
    pass
```

### 参数和指标记录
```
# 记录参数
R.log_params(param_name=param_value)

# 记录指标
R.log_metrics(metric_name=metric_value, step=step_num)
```

### 对象管理
```
# 保存对象
R.save_objects(**{"filename": object}, artifact_path='path_in_artifacts')

# 加载对象
obj = R.load_object('artifact_relative_path/filename')
```

### 实验查询
```
# 列出所有实验
exps = R.list_experiments()

# 获取特定实验
exp = R.get_exp(experiment_name='实验名称')

# 搜索记录
records = R.search_records([experiment_id], order_by=["metrics.metric_name DESC"])
```

## 示例用法

```python
import qlib
from qlib.workflow import R

qlib.init()

# 完整的实验流程示例
with R.start(experiment_name='lightgbm_train'):
    # 记录模型参数
    R.log_params(learning_rate=0.01, num_trees=100)

    # 拟合模型
    model.fit(dataset)

    # 记录训练指标
    R.log_metrics(train_score=0.85, step=1)

    # 保存训练好的模型
    R.save_objects(**{"model.pkl": model})
```

## 提示

- 使用有意义的实验名称便于后续查找
- 在`with R.start()`语句结束后，实验状态会自动设置为完成
- 为每个实验使用独特的记录器名称以避免冲突
- 可以通过`resume=True`恢复中断的实验