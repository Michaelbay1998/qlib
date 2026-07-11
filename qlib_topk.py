# TopkDropoutStrategy 是 Qlib 提供的内置投资组合策略之一，继承自 BaseSignalStrategy，后者又继承自 BaseStrategy。
# 该策略通过 Topk-Drop 算法 来生成交易决策，
# 基于预测分数选择排名靠前的 topk 只股票进行持有，并定期剔除表现最差的 n_drop 只股票，同时买入同等数量的排名靠前的未持有股票。
# 核心特点：
# 规则驱动：基于预测分数的排序，执行买入和卖出的交易决策。
# 固定换手率：通过控制每天剔除和买入的股票数量（n_drop），保证投资组合的交易换手率可控。
# 简单高效：策略逻辑直观，易于实现和定制，适合快速测试和回测。
# 信号依赖：依赖于外部模型提供的预测分数（pred_score），通常是机器学习模型对股票未来回报的预测。
# TopkDropoutStrategy 适用于希望通过高频或中频交易来捕捉市场 alpha 的量化投资者，尤其适合股票池较大、需要动态调整持仓的场景。
# ————————————————
# 版权声明：本文为CSDN博主「AI量化投资」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
# 原文链接：https://blog.csdn.net/longma666666/article/details/149267920
# 2. 工作原理
# TopkDropoutStrategy 的核心是 Topk-Drop 算法，其逻辑可以概括为以下步骤：
#
# 初始化投资组合：
# 在交易开始时（例如回测的第一天），投资组合为空。
# 根据预测分数（pred_score），选择排名前 topk 的股票进行买入，构建初始投资组合。
# 每日交易决策：
# 评估当前持仓：获取当前持有的股票（通常为 topk 只），并根据最新的预测分数对所有股票（包括持仓和未持仓的股票）进行排序。
# 剔除低分股票：
# 从当前持仓中，找出预测分数排名在 K（topk） 之后的股票，记为数量 d（通常 d = n_drop）。
# 卖出这 d 只预测分数最低的股票。
# 买入高分股票：
# 从未持仓的股票池中，选择预测分数排名前 d 的股票进行买入。
# 保持持仓规模：通过上述买入和卖出操作，保持投资组合的股票数量恒定为 topk（除非初始阶段或股票池不足）。
# 交易执行：
# 生成买卖订单（order list），并通过 Qlib 的回测框架（例如 SimulatorExecutor）执行交易。
# 考虑交易成本（如开仓成本、平仓成本）和市场限制（如涨跌停限制）。
# 换手率控制：
# 每次交易涉及 n_drop 只股票的卖出和买入，因此每日换手率为 2 × n_drop / topk（因为每只股票的买卖各算一次换手）。
# 例如，若 topk = 50，n_drop = 5，则每日换手率为 2 × 5 / 50 = 20%。
# 示例：
#
# 假设 topk = 50，n_drop = 5，某交易日：
# 当前持仓有 50 只股票，预测分数排名为 [S1, S2, ..., S50]。
# 其中有 d = 5 只股票的排名在 50 之后（例如排名 51、60、70、80、90）。
# 卖出这 5 只股票，从未持仓股票中选择排名前 5 的股票（例如排名 1、2、3、4、5）买入。
# 最终持仓仍为 50 只股票，但替换了 5 只表现较差的股票。
# 注意：
#
# 如果股票池较小或存在交易限制（例如涨跌停或停牌），实际替换的股票数量可能少于 n_drop。
# 预测分数（pred_score）通常是 pandas DataFrame 格式，包含多重索引（instrument, datetime）和分数列（score）。
# 3. 关键参数
# TopkDropoutStrategy 的主要参数如下：
#
# 参数名	说明	默认值（示例）
# topk	目标持仓的股票数量，即投资组合中希望持有的股票总数。	50
# n_drop	每日剔除和买入的股票数量，决定换手率。	5
# signal	预测分数，通常是模型输出的 pandas DataFrame，包含股票的预测分数。	-
# risk_degree	投资比例，即用于投资的总资产比例（0 到 1 之间）。	0.95
# method_sell	卖出策略，决定如何选择需要剔除的股票（例如 "bottom" 表示最低分）。	"bottom"
# method_buy	买入策略，决定如何选择新买入的股票（例如 "top" 表示最高分）。	"top"
# hold_thresh	最小持有天数，股票持有未满该天数不可卖出。	1
# only_tradable	是否仅考虑可交易股票（例如排除停牌或涨跌停股票）。	False
# forbid_all_trade_at_limit	是否在涨跌停时禁止所有交易。	True
# trade_exchange	交易所对象，用于获取市场信息（如交易日历、涨跌停限制等）。	-
# 参数说明：
#
# topk 和 n_drop：共同决定投资组合的规模和换手率。较大的 topk 增加分散化，较小的 n_drop 降低交易频率和成本。
# risk_degree：控制资金分配比例，例如 risk_degree = 0.95 表示 95% 的资产用于投资，剩余 5% 持有现金。
# only_tradable：若设置为 True，会跳过不可交易的股票（如停牌或涨跌停股票），可能导致实际持仓数量少于 topk。
# hold_thresh：防止过于频繁的交易，增加策略稳定性。
from pprint import pprint
from pathlib import Path
import qlib
import pandas as pd
from qlib.utils.time import Freq
from qlib.utils import flatten_dict
from qlib.contrib.evaluate import backtest_daily, risk_analysis
from qlib.contrib.strategy import TopkDropoutStrategy

# 初始化Qlib数据
project_root = Path(__file__).parent
provider_uri = project_root / "qlib\qlib_data\cn_data"
qlib.init(provider_uri=provider_uri)
#qlib.init(provider_uri="~/.qlib/qlib_data/cn_data")

# 基准指数设置
benchmark_index = "SH000300"

# 策略参数配置
strategy_params = {
    "topk": 50,  # 持仓股票数量
    "n_drop": 5,  # 每日替换股票数
    "signal": pred_score  # 预测评分数据(pandas DataFrame)
}

# 初始化策略
strategy = TopkDropoutStrategy(**strategy_params)

# 执行回测
performance_report, position_records = backtest_daily(
    start_time="2017-01-01",
    end_time="2020-08-01",
    strategy=strategy
)

# 计算风险指标
risk_metrics = {
    "无成本超额收益": risk_analysis(performance_report["return"] - performance_report["bench"]),
    "含成本超额收益": risk_analysis(
        performance_report["return"] - performance_report["bench"] - performance_report["cost"])
}

# 输出分析结果
metrics_df = pd.concat(risk_metrics)
pprint(metrics_df)

# 更详细的回测配置： 如果需要更细粒度的控制，可以使用以下配置：
from qlib.backtest import backtest, executor
from qlib.contrib.evaluate import risk_analysis

# 回测参数配置
FREQ = "day"
EXECUTOR_CONFIG = {
    "time_per_step": "day",
    "generate_portfolio_metrics": True
}

backtest_config = {
    "start_time": "2017-01-01",
    "end_time": "2020-08-01",
    "account": 100000000,  # 初始资金
    #"benchmark": CSI300_BENCH,
    "benchmark": benchmark_index,
    "exchange_kwargs": {
        "freq": FREQ,
        "limit_threshold": 0.095,  # 涨跌停限制
        "deal_price": "close",  # 交易价格
        "open_cost": 0.0005,  # 开仓费率
        "close_cost": 0.0015,  # 平仓费率
        "min_cost": 5  # 最低手续费
    }
}

# 初始化执行器
executor_obj = executor.SimulatorExecutor(**EXECUTOR_CONFIG)

# 运行回测
portfolio_metric_dict, indicator_dict = backtest(
    executor=executor_obj,
    #strategy=strategy_obj,
    strategy=strategy,
    **backtest_config
)


# 获取 long/short 信号

# 生成交易决策
decision = strategy.generate_trade_decision(
    pred_score=pred_score,
    trade_start_time="2020-01-10",
    trade_end_time="2020-01-10"
)

# 获取买卖订单列表
order_list = decision.order_list

# 结果分析
analysis_freq = f"{Freq.parse(FREQ)[0]}{Freq.parse(FREQ)[1]}"
report_normal, positions_normal = portfolio_metric_dict.get(analysis_freq)

analysis = {
    "excess_return_without_cost": risk_analysis(
        report_normal["return"] - report_normal["bench"],
        freq=analysis_freq
    ),
    "excess_return_with_cost": risk_analysis(
        report_normal["return"] - report_normal["bench"] - report_normal["cost"],
        freq=analysis_freq
    )
}

analysis_df = pd.concat(analysis)
pprint(analysis_df)

