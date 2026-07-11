# 验证数据安装
from qlib.data import D
# 查询特定股票的开盘价和收盘价
df = D.features(['SH600000'], ['$open', '$close'], freq='daily', start_time='2020-01-01', end_time='2020-01-10')
print(df)

import qlib
from qlib.config import REG_CN
from qlib.workflow import R
from qlib.workflow.cli import qrun

# 设置区域配置
provider_uri = "~/.qlib/qlib_data/cn_data"  # 数据路径
qlib.init(provider_uri=provider_uri, region=REG_CN)

# 运行任务
qrun("simple_task.yaml")

# 运行后结果保存在 mlruns 目录中。可以使用qlib的评估工具查看模型性能

#from qlib.workflow import R
from qlib.contrib.report import analysis_model, backtest
import matplotlib.pyplot as plt

# 加载实验
recorder = R.get_recorder(experiment_name="Experiment", run_name="Run")
# 分析回测结果
pred_df = recorder.load_object("pred.pkl")
report_normal, positions_normal = backtest(pred_df)
analysis_dict = analysis_model(report_normal, positions_normal)

# 绘制净值曲线
analysis_dict["excess_return_without_cost"].plot()
plt.show()


# 使用qlib进行中芯国际股价回测和预测
# pip install pyqlib pandas numpy matplotlib scikit-learn
import pandas as pd
import numpy as np
from qlib.data import D
from qlib.config import REG_CN
from qlib.utils import init_instance_by_config

# 初始化 Qlib
import qlib
qlib.init(provider_uri='~/.qlib/qlib_data/cn_data', region=REG_CN)

# 假设我们已经有了中芯国际的历史数据，格式如下：
# date,open,high,low,close,volume
data = pd.read_csv('smic_data.csv')
data['datetime'] = pd.to_datetime(data['date'])
data.set_index('datetime', inplace=True)

# 将数据注册到 Qlib
D.calendar(start_time=data.index[0], end_time=data.index[-1])
instruments = ['SMIC']
D.register_data(
    instruments=instruments,
    data=data,
    fields=['open', 'high', 'low', 'close', 'volume']
)

# 创造一些基本技术指标作为特征
from qlib.data.ops import EMA, ROC, RSI, MAX, MIN

def create_features(instrument, start_time, end_time):
    fields = [
        'close',
        EMA(5, 'close'),
        EMA(10, 'close'),
        EMA(20, 'close'),
        ROC(5, 'close'),
        ROC(10, 'close'),
        ROC(20, 'close'),
        RSI(14, 'close'),
        MAX(5, 'high') / MAX(5, 'low') - 1,
        MAX(10, 'high') / MAX(10, 'low') - 1,
        MAX(20, 'high') / MAX(20, 'low') - 1,
    ]

    df = D.features(
        instruments=instrument,
        fields=fields,
        start_time=start_time,
        end_time=end_time,
    )
    return df


features = create_features('SMIC', data.index[0], data.index[-1])


# 模型训练
from qlib.contrib.model.gbdt import LGBModel
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP

dataset_config = {
    "feature": features.columns.tolist(),
    "label": ["Ref($close, -1) / $close - 1"],
}

dataset = DatasetH(
    handler=DataHandlerLP(init_data=features, **dataset_config)
)

train_segment = (data.index[0], data.index[-250])
valid_segment = (data.index[-250], data.index[-125])
test_segment = (data.index[-125], data.index[-1])

model = LGBModel()
model.fit(dataset, train_segment, valid_segment)

# 使用qlib回测框架进行回测
from qlib.contrib.strategy.strategy import TopkDropoutStrategy
from qlib.contrib.evaluate import backtest as bt

strategy_config = {
    "model": model,
    "dataset": dataset,
    "topk": 1,
    "n_drop": 0,
}

strategy = TopkDropoutStrategy(**strategy_config)
executor_config = {
    "time_per_step": "1d",
    "generate_portfolio_metrics": True,
}

portfolio_metrics = bt.backtest(
    start_time=test_segment[0],
    end_time=test_segment[1],
    strategy=strategy,
    executor=executor_config,
)


# 结果分析：
#import matplotlib.pyplot as plt

# 绘制累积收益曲线
plt.figure(figsize=(12, 6))
portfolio_metrics.plot()
plt.title('SMIC Stock Cumulative Returns')
plt.show()

# 打印回测指标
print(portfolio_metrics.get_metrics())

# 使用训练好的模型进行未来预测
future_dates = pd.date_range(data.index[-1] + pd.Timedelta(days=1), periods=30)
future_features = create_features('SMIC', future_dates[0], future_dates[-1])

predictions = model.predict(future_features)

plt.figure(figsize=(12, 6))
plt.plot(future_dates, predictions)
plt.title('SMIC Stock Price Prediction for Next 30 Days')
plt.xlabel('Date')
plt.ylabel('Predicted Returns')
plt.show()

