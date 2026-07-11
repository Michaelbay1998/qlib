# 这段程序是基于Qlib框架构建的一个完整的量化投资策略流程，包括数据准备、模型训练、回测和绩效分析。下面我将详细解释这段程序，并说明模型收益预测、选股策略与前面计算的因子特征值之间的关系。
#
# 1. 数据准备与因子特征值
# 在这段程序中，我们使用了Alpha158数据处理器，它提供了158个因子特征值。这些因子特征值就是我们之前讨论过的各种Alpha因子，如价格动量、反转、波动率、流动性等。
#
# 数据处理器会根据配置的时间段（2020-01-01至2020-11-30）和股票池（instruments）来准备数据。在准备数据时，会计算每个交易日每只股票的158个因子特征值，并进行标准化处理。
#
# 这些因子特征值将作为机器学习模型的输入特征（X），用于预测未来的股票收益（y，即标签）。标签通常是未来一段时间的收益率，由数据处理器根据原始价格数据计算。
#
# 2. 模型训练与收益预测
# 我们使用LightGBM模型（LGBModel）来学习因子特征值与未来收益之间的关系。模型的任务是根据当前的因子特征值预测未来的股票收益。
#
# 模型在训练集（2020-01-01至2020-04-30）上训练，在验证集（2020-05-01至2020-06-30）上调整超参数，最后在测试集（2020-07-01至2020-11-30）上进行预测。
#
# 训练好的模型会输出对测试集每只股票每个交易日的未来收益预测值。这些预测值就是模型认为的未来一段时间（例如，第二天）的收益率。
#
# 3. 选股策略
# 我们使用TopkDropout策略进行选股。该策略每天根据模型的预测收益进行调仓。
#
# 具体来说，每天我们会持有预测收益最高的50只股票（topk=50），同时卖出持仓中预测收益最低的5只股票（n_drop=5），并买入未持仓中预测收益最高的5只股票。
#
# 这样，策略每天都会调整持仓，始终持有模型预测收益最高的股票。
#
# 4. 回测与绩效分析
# 使用回测模块模拟策略的实际交易，考虑交易成本（开仓费率0.15%，平仓费率0.15%，最低交易费用20元）和涨跌停限制（此处设为无穷大，即不考虑涨跌停）。
#
# 回测从2020-07-01开始，到2020-11-30结束，初始资金为100,000,000元，业绩比较基准为沪深300指数（SH000300）。
#
# 回测结束后，进行绩效分析，计算策略的收益、波动率、夏普比率、最大回撤等指标。
#
# 5. 因子特征值、模型预测与选股策略的关系
# 因子特征值是模型预测的基础。模型通过学习历史数据中因子特征值与未来收益之间的关系，来预测未来的收益。
#
# 选股策略则基于模型的预测收益进行决策。策略的目标是持有预测收益高的股票，卖出预测收益低的股票。
#
# 因此，因子特征值的质量直接影响到模型预测的准确性，进而影响选股策略的绩效。如果因子特征值能够有效预测未来收益，那么模型就会更准确，策略的绩效也会更好。
#
# 6. 代码流程
# 初始化Qlib，并设置数据源（中国A股市场）。
#
# 定义数据处理器（Alpha158）的配置，包括时间范围、股票池等。
#
# 定义任务（task），包括模型（LGBModel）和数据集（DatasetH）的配置。
#
# 初始化模型和数据集，并训练模型。训练过程中会记录实验参数和训练好的模型。
#
# 定义回测策略（TopkDropoutStrategy）和回测配置（backtest）。
#
# 进行回测和绩效分析，生成预测信号、交易记录和绩效报告。
#
# 读取回测结果，并进行可视化分析（如IC分析、收益报告图）。
#
# 7. 关键点
# 因子特征值是模型输入，模型输出预测收益，选股策略根据预测收益进行交易。
#
# 整个流程是量化投资中典型的基于机器学习的多因子选股策略。
#
# 通过这样的流程，我们可以评估因子特征值的有效性、模型预测的准确性以及选股策略的盈利能力。
#

import multiprocessing

def save_json(model_info):
    # 保存到JSON文件
    info_file = "model_locations.json"
    if os.path.exists(info_file):
        with open(info_file, "r") as f:
            data = json.load(f)
    else:
        data = []

    data.append(model_info)

    with open(info_file, "w") as f:
        json.dump(data, f, indent=2)

    print(f"模型信息已保存到: {info_file}")
    print(f"模型位置: {model_info['artifact_uri']}")


def main():
    import qlib
    from pathlib import Path
    from qlib.data.filter import NameDFilter, ExpressionDFilter
    from qlib.contrib.data.handler import Alpha158
    import time
    import numpy as np
    import pandas as pd
    from qlib.config import REG_CN
    from qlib.contrib.model.gbdt import LGBModel
    from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
    from qlib.contrib.evaluate import (
        backtest_daily as normal_backtest,
        risk_analysis,
    )
    from qlib.utils import exists_qlib_data, init_instance_by_config
    from qlib.workflow import R
    from qlib.workflow.record_temp import SigAnaRecord, PortAnaRecord
    from qlib.utils import flatten_dict
    import json
    import os
    from qlib.workflow.record_temp import SigAnaRecord
    # from qlib.contrib.evaluate import backtest as backtest_func
    from qlib.contrib.evaluate import backtest_daily as backtest_func

    # 初始化数据环境
    # 获取项目根目录
    project_root = Path(__file__).parent
    provider_uri = project_root / "qlib\qlib_data\cn_data"
    qlib.init(provider_uri=provider_uri)

    #获取交易日期和全部股票代码
    from qlib.data import D

    trade_date = D.calendar(start_time='2020-01-01', end_time='2020-11-30', freq='day')
    #前5个日期
    print("前5个日期")
    print(trade_date[:5])

    instruments = D.instruments(market='all')
    stock_list = D.list_instruments(instruments=instruments,
                                    start_time='2020-07-01',
                                    end_time='2020-11-30',
                                    as_list=True)
    #后5个代码
    print("后5个代码")
    print(stock_list[-5:])

    # 获取指定股票指定日期指定字段数据
    features_df = D.features(instruments=['SH600036'], fields=['$close', '$volume'],
                             start_time='2020-01-01', end_time='2020-11-30', freq='day')
    print("指定股票指定日期指定字段数据")
    print(features_df.head())


    # # 上海证券交易所（SH）
    # 上海代码规则 = {
    #     "60XXXX": "主板A股",       # 600000-603999
    #     "68XXXX": "科创板",        # 688000-688999
    #     "00XXXX": "指数/基金",     # 000001-000999
    #     "50XXXX": "ETF/基金",      # 500000-509999
    #     "51XXXX": "ETF/基金",      # 510000-519999
    # }
    #
    # # 深圳证券交易所（SZ）
    # 深圳代码规则 = {
    #     "00XXXX": "主板A股",       # 000001-004999
    #     "30XXXX": "创业板",        # 300000-300999
    #     "002XXX": "中小板（已并入主板）", # 002000-002999
    #     "15XXXX": "ETF/基金",      # 150000-159999
    #     "16XXXX": "基金/LOF",      # 160000-169999
    # }
    #         # 1. 收益率与动量类因子 (Returns & Momentum)
    #         'ROC5', 'ROC10', 'ROC20', 'ROC60',  # 价格变化率 (Rate of Change)
    #         'MA5', 'MA10', 'MA20', 'MA60',  # 简单移动平均 (Moving Average)
    #         'EMA5', 'EMA10', 'EMA20', 'EMA60',  # 指数移动平均 (Exponential MA)
    #         'RSI5', 'RSI10', 'RSI20', 'RSI60',  # 相对强弱指数 (Relative Strength Index)
    #         'MTM5', 'MTM10', 'MTM20', 'MTM60',  # 动量 (Momentum)
    #         'MACD', 'MACDSignal', 'MACDHist',  # MACD及其信号线、柱状线
    #
    #         # 2. 波动率与标准差类因子 (Volatility & StdDev)
    #         'STD5', 'STD10', 'STD20', 'STD60',  # 收益率标准差
    #         'BETA5', 'BETA10', 'BETA20', 'BETA60',  # Beta (相对于市场基准)
    #         'HSIGMA5', 'HSIGMA10', 'HSIGMA20', 'HSIGMA60',  # 历史波动率
    #         'VOL5', 'VOL10', 'VOL20', 'VOL60',  # 成交量波动率
    #
    #         # 3. 价格相对位置与通道类因子 (Price Position & Channels)
    #         'BBANDSUpper5', 'BBANDSLower5', 'BBANDSWidth5',  # 布林带 (上轨、下轨、带宽)
    #         'BBANDSUpper10', 'BBANDSLower10', 'BBANDSWidth10',
    #         'BBANDSUpper20', 'BBANDSLower20', 'BBANDSWidth20',
    #         'BBANDSUpper60', 'BBANDSLower60', 'BBANDSWidth60',
    #         'KELTNERUpper5', 'KELTNERLower5', 'KELTNERWidth5',  # 肯特纳通道
    #         'KELTNERUpper10', 'KELTNERLower10', 'KELTNERWidth10',
    #         'KELTNERUpper20', 'KELTNERLower20', 'KELTNERWidth20',
    #         'KELTNERUpper60', 'KELTNERLower60', 'KELTNERWidth60',
    #
    #         # 4. 成交量与价格关系类因子 (Volume & Price Relationship)
    #         'VWAP5', 'VWAP10', 'VWAP20', 'VWAP60',  # 成交量加权平均价
    #         'AD',  # 资金流量指标 (Accumulation/Distribution)
    #         'ADOSC',  # 资金流量震荡器
    #         'OBV',  # 能量潮 (On-Balance Volume)
    #         'VOLUME5', 'VOLUME10', 'VOLUME20', 'VOLUME60',  # 成交量移动平均
    #
    #         # 5. 残差动量与回归类因子 (Residual Momentum & Regression)
    #         'RESI5', 'RESI10', 'RESI20', 'RESI60',  # 残差动量（去除市场影响后的残差收益）
    #         'RSQR5', 'RSQR10', 'RSQR20', 'RSQR60',  # R平方（回归拟合优度）
    #         'RESI_STD5', 'RESI_STD10', 'RESI_STD20', 'RESI_STD60',  # 残差的标准差
    #
    #         # 6. 技术指标与振荡器类因子 (Technical Indicators & Oscillators)
    #         'CCI5', 'CCI10', 'CCI20', 'CCI60',  # 商品通道指数
    #         'ATR5', 'ATR10', 'ATR20', 'ATR60',  # 平均真实波幅
    #         'DMI', 'DX', 'ADX', 'ADXR',  # 动向指标系列
    #         'TRIX', 'TEMA',  # 三重指数平滑平均线
    #         'KAMA5', 'KAMA10', 'KAMA20', 'KAMA60',  # 自适应移动平均
    #
    #         # 7. 价格形态与统计类因子 (Price Patterns & Statistics)
    #         'SKEW5', 'SKEW10', 'SKEW20', 'SKEW60',  # 收益率偏度
    #         'KURT5', 'KURT10', 'KURT20', 'KURT60',  # 收益率峰度
    #         'IMAX5', 'IMAX10', 'IMAX20', 'IMAX60',  # 最高价距离当前的天数
    #         'IMIN5', 'IMIN10', 'IMIN20', 'IMIN60',  # 最低价距离当前的天数
    #         'CORR5', 'CORR10', 'CORR20', 'CORR60',  # 价格与成交量的相关系数
    #
    #         # 8. 移动平均线交叉与衍生类因子 (MA Crossovers & Derivatives)
    #         'CROSS_MA5_MA20', 'CROSS_MA10_MA60',  # 均线金叉死叉信号
    #         'MA5_SLOPE', 'MA10_SLOPE', 'MA20_SLOPE', 'MA60_SLOPE',  # 均线斜率
    #         'WVMA5', 'WVMA10', 'WVMA20', 'WVMA60',  # 加权移动平均（成交量加权）
    #
    #         # 9. K线相关与价格结构因子 (Candlestick & Price Structure)
    #         'KLEN', 'KSFT', 'KMID', 'KUP', 'KLOW',  # K线长度、偏移、实体、上影、下影
    #         'RSV5', 'RSV10', 'RSV20', 'RSV60',  # 随机指标 (Raw Stochastic Value)
    #
    #         # 10. 其他综合因子 (Other Composite Factors)
    #         'SMAVolumeRatio5', 'SMAVolumeRatio10',  # 成交量与移动平均成交量比率
    #         'PriceVolumeCorr5', 'PriceVolumeCorr10',  # 价量相关性
    #         'LogReturn5', 'LogReturn10', 'LogReturn20', 'LogReturn60',  # 对数收益率
    #         'RealizedVol5', 'RealizedVol10', 'RealizedVol20', 'RealizedVol60',  # 已实现波动率

    # ['KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2', 'OPEN0', 'HIGH0', 'LOW0', 'VWAP0',
    # 'ROC5', 'ROC10', 'ROC20', 'ROC30', 'ROC60', 'MA5', 'MA10', 'MA20', 'MA30', 'MA60', 'STD5', 'STD10', 'STD20',
    # 'STD30', 'STD60', 'BETA5', 'BETA10', 'BETA20', 'BETA30', 'BETA60', 'RSQR5', 'RSQR10', 'RSQR20', 'RSQR30',
    # 'RSQR60', 'RESI5', 'RESI10', 'RESI20', 'RESI30', 'RESI60', 'MAX5', 'MAX10', 'MAX20', 'MAX30', 'MAX60', 'MIN5',
    # 'MIN10', 'MIN20', 'MIN30', 'MIN60', 'QTLU5', 'QTLU10', 'QTLU20', 'QTLU30', 'QTLU60', 'QTLD5', 'QTLD10', 'QTLD20',
    # 'QTLD30', 'QTLD60', 'RANK5', 'RANK10', 'RANK20', 'RANK30', 'RANK60', 'RSV5', 'RSV10', 'RSV20', 'RSV30', 'RSV60',
    # 'IMAX5', 'IMAX10', 'IMAX20', 'IMAX30', 'IMAX60', 'IMIN5', 'IMIN10', 'IMIN20', 'IMIN30', 'IMIN60', 'IMXD5', 'IMXD10',
    # 'IMXD20', 'IMXD30', 'IMXD60', 'CORR5', 'CORR10', 'CORR20', 'CORR30', 'CORR60', 'CORD5', 'CORD10', 'CORD20', 'CORD30',
    # 'CORD60', 'CNTP5', 'CNTP10', 'CNTP20', 'CNTP30', 'CNTP60', 'CNTN5', 'CNTN10', 'CNTN20', 'CNTN30', 'CNTN60', 'CNTD5',
    # 'CNTD10', 'CNTD20', 'CNTD30', 'CNTD60', 'SUMP5', 'SUMP10', 'SUMP20', 'SUMP30', 'SUMP60', 'SUMN5', 'SUMN10', 'SUMN20',
    # 'SUMN30', 'SUMN60', 'SUMD5', 'SUMD10', 'SUMD20', 'SUMD30', 'SUMD60', 'VMA5', 'VMA10', 'VMA20', 'VMA30', 'VMA60',
    # 'VSTD5', 'VSTD10', 'VSTD20', 'VSTD30', 'VSTD60', 'WVMA5', 'WVMA10', 'WVMA20', 'WVMA30', 'WVMA60', 'VSUMP5', 'VSUMP10',
    # 'VSUMP20', 'VSUMP30', 'VSUMP60', 'VSUMN5', 'VSUMN10', 'VSUMN20', 'VSUMN30', 'VSUMN60', 'VSUMD5', 'VSUMD10',
    # 'VSUMD20', 'VSUMD30', 'VSUMD60', 'LABEL0']
    # 静态Filter
    #nameDFilter = NameDFilter(name_rule_re='SH[0-9!]')
    # nameDFilter = NameDFilter(name_rule_re='^(SH60|SZ30|SZ00|SH68)[0-9]{4}$')
    # nameDFilter = NameDFilter(name_rule_re='^(SZ30|SZ00)[0-9]{4}$')
    nameDFilter = NameDFilter(name_rule_re='^(SH60|SH68)[0-9]{4}$')
    # 动态Filter
    #expressionDFilter = ExpressionDFilter(rule_expression='$close>=1')
    # 获取2020年7-11月满足条件的股票代码
    #instruments = D.instruments(market='all', filter_pipe=[nameDFilter, expressionDFilter])
    instruments = D.instruments(market='all', filter_pipe=[nameDFilter])
    stock_list = D.list_instruments(instruments=instruments,
                                    start_time='2025-07-01',
                                    end_time='2025-11-30',
                                    as_list=True)

    print("stock list")
    print(f"{len(stock_list)}")
    print(stock_list[:5])
    print(stock_list[-5:])


    print("计算Alpha158特征（因子）和标签（收益）")
    # 计算Alpha158特征（因子）和标签（收益）
    # 设置参数
    data_handler_config = {
        "start_time": "2020-01-01",
        "end_time": "2020-11-30",
        "fit_start_time": "2020-01-01",
        "fit_end_time": "2020-06-30",
        "instruments": instruments,
    }

    h = Alpha158(**data_handler_config)

    # 获取因子名称
    print(h.get_cols())

    # 获取标签（收益）
    Alpha158_df_label = h.fetch(col_set='label')
    print("Alpha158_df_label: 标签（收益）")
    print(Alpha158_df_label)
    
    # 获取特征（因子）
    Alpha58_df_feature = h.fetch(col_set='feature')
    print("Alpha58_df_feature 特征因子")
    print(Alpha58_df_feature)

    # LightGBM选股策略构建
    market = instruments
    benchmark = "SH000300"
    
    # train model
    data_handler_config = {
            "start_time": "2020-01-01",
            "end_time": "2020-11-30",
            "fit_start_time": "2020-01-01",
            "fit_end_time": "2020-06-30",
            "instruments": market,
    }

    task = {
        "model": {
            "class": "LGBModel",                        #模型名称
            "module_path": "qlib.contrib.model.gbdt",    #模型路径
            "kwargs": {
                "loss": "mse",                          #损失函数
                "colsample_bytree": 0.8879,             #列采样比例
                "learning_rate": 0.0421,                #学习率
                "subsample": 0.8789,                    #行采样比例
                "lambda_l1": 205.6999,                  #L1正则化惩罚系数
                "lambda_l2": 580.9768,                  #L2正则化惩罚系数
                "max_depth": 8,                         #最大树深
                "num_leaves": 210,                      #最大叶子节点数
                "num_threads": 20,                      #最大并行线程数
            },
        },
        "dataset": {                                    #数据集参数
            "class": "DatasetH",                        #名称
            "module_path": "qlib.data.dataset",         #路径
            "kwargs": {                                 #Dataset模型参数
                "handler": {                            #因子库参数
                    "class": "Alpha158",                #名称
                    "module_path": "qlib.contrib.data.handler", #路径
                    "kwargs": data_handler_config,      #Alpha158参数
                },
                "segments": {
                    "train": ("2020-01-01", "2020-04-30"),
                    "valid": ("2020-05-01", "2020-06-30"),
                    "test": ("2020-07-01", "2020-11-30"),
                },
            },
        },
    }

    # model initiation
    print("开始模型初始化")
    t_start = time.time()
    model = init_instance_by_config(task["model"])
    dataset = init_instance_by_config(task["dataset"])
    t_end = time.time()
    cost_init = t_end - t_start


    # start exp to train model
    t_start = time.time()
    print("开始训练")
    with R.start(experiment_name="train_model") as exp:
        R.log_params(**flatten_dict(task))
        model.fit(dataset)
        R.save_objects(trained_model=model)
        #rid = R.get_recorder().id
        recorder = R.get_recorder()
        rid = recorder.id

    t_end = time.time()
    print("train model - Time count: %.3fs"%(t_end-t_start))

    # 记录模型位置信息到日志文件
    model_info = {
        "experiment_name": "train_model",
        "backtest_name": '',
        #"experiment_id": exp.experiment_id,
        "run_id": rid,
        'backtest_id': '',
        "artifact_uri": recorder.artifact_uri,
        #"model_path": recorder.get_local_path("trained_model"),
        "train_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backtest_time": '',
        "init_cost_time": f"{cost_init:.2f}",
        "train_cost_time": f"{(t_end-t_start):.2f}"
    }

    #save_json(model_info)

    # 选股策略回测
    # 第一项 strategy 为策略参数，例如此处使用 TopkDropout 策略，
    # 每日等权持有topk=50 只股票，同时每日卖出持仓股票中最新预测收益最低的n_drop=5
    # 只股票，买入未持仓股票中最新预测收益最高的n_drop=5只股票。第二项backtest为回
    # 测参数，用于设置涨跌停限制、起始资金、业绩比较基准、成交价格、交易费率等信息。
    # prediction， backtest & analysis

    port_analysis_config = {
        "strategy": {                                               #策略参数
            "class": "TopkDropoutStrategy",                         #策略名称
            "module_path": "qlib.contrib.strategy.signal_strategy", #策略路径
            "kwargs": {
                "topk": 50,                                         #每日持仓股票数
                "n_drop": 5,                                        #每日换仓股票数
            },
        },
        "backtest": {
            "verbose": False,                                       #是否显示回测信息
            "limit_threshold": 0.095,#np.inf,                       #涨跌停限制
            "account": 100000000,                                   #起始资金
            "benchmark": benchmark,                                 #业绩基准
            "deal_price": "close",                                  #成交价，此处为收盘价
            "open_cost": 0.00015,                                    #开仓交易费率
            "close_cost": 0.00015,                                   #平仓交易费率
            "min_cost": 5,                                         #最低交易费用
        },
    }

    # 方法1：使用简化的回测流程（避免 SigAnaRecord 问题）
    print("开始回测分析...")
    t_start = time.time()

    with R.start(experiment_name="backtest_analysis"):
        # 获取训练记录器和模型
        train_recorder = R.get_recorder(recorder_id=rid, experiment_name="train_model")
        model = train_recorder.load_object("trained_model")

        # 创建当前实验的记录器
        backtest_recorder = R.get_recorder()
        ba_rid = backtest_recorder.id

        try:
            # 尝试使用 SigAnaRecord（如果可用）
            sr = SigAnaRecord(model, dataset, train_recorder)  # 使用 train_recorder
            sr.generate()
        except AttributeError as e:
            print(f"SigAnaRecord 错误，使用替代方案: {e}")
            # 替代方案：直接生成预测
            pred_df = model.predict(dataset)
            backtest_recorder.save_objects(pred=pred_df)
            print("预测完成，已保存预测结果")

        # backtest and analysis
        par = PortAnaRecord(backtest_recorder, port_analysis_config)
        par.generate()

    t_end = time.time()
    print("回测分析完成 - 耗时: %.3fs" % (t_end - t_start))

    # 回测和绩效分析结果读取
    from qlib.contrib.report import analysis_position
    #train_recorder = R.get_recorder(recorder_id=rid, experiment_name="train_model")
    recorder = R.get_recorder(recorder_id=ba_rid, experiment_name="backtest_analysis")

    try:
        pred_df = recorder.load_object("pred.pkl")
    except:
        # 如果 pred.pkl 不存在，尝试其他可能的名称
        try:
            pred_df = recorder.load_object("pred")
        except:
            # 如果还没有，从 SigAnaRecord 的结果中获取
            pred_df = train_recorder.load_object("pred.pkl")

    try:
        report_normal_df = recorder.load_object("portfolio_analysis/report_normal.pkl")
        report_normal_df = report_normal_df.dropna(axis=0)
        positions = recorder.load_object("portfolio_analysis/positions_normal.pkl")
        analysis_df = recorder.load_object("portfolio_analysis/port_analysis.pkl")

        # 绘制IC图
        label_df = dataset.prepare("test", col_set="label")
        label_df.columns = ['label']
        pred_label = pd.concat([label_df, pred_df], axis=1, sort=True).reindex(label_df.index)
        analysis_position.score_ic_graph(pred_label)

        # 绘制报告图
        analysis_position.report_graph(report_normal_df)

        print("回测结果分析完成")

    except Exception as e:
        print(f"读取回测结果时出错: {e}")
        print("尝试手动计算回测结果...")

        # 手动计算回测结果

        # 生成预测
        if 'pred_df' not in locals():
            pred_df = model.predict(dataset)

        # 创建策略实例
        strategy_obj = TopkDropoutStrategy(**port_analysis_config["strategy"]["kwargs"])

        # 运行回测
        backtest_config = port_analysis_config["backtest"]
        report_df, positions = normal_backtest(
            pred_df,
            strategy=strategy_obj,
            **backtest_config
        )

        # 保存结果
        recorder.save_objects(
            report_normal=report_df,
            positions_normal=positions
        )

        print("手动回测完成")

        # 绘制图表
        label_df = dataset.prepare("test", col_set="label")
        label_df.columns = ['label']
        pred_label = pd.concat([label_df, pred_df], axis=1, sort=True).reindex(label_df.index)
        analysis_position.score_ic_graph(pred_label)
        analysis_position.report_graph(report_df)

    '''
    # backtest & analysis
    # 调用 qlib.workflow 模块正式进行回测，依次执行如下命令：
    # qlib.workflow.start 开启回测；qlib.workflow.get_recorder 获取此前模型训练“实验”记录；
    # recorder.load_object 读取模型；qlib.workflow.get_recorder 初始化回测“实验”记录；
    # qlib.workflow.record_temp.SignalRecord 初始化调仓信号；sr.generate 生成调仓信号；
    # qlib.workflow.record_temp.PortAnaRecord 初始化回测及绩效分析；par.generate 生成回
    # 测及绩效分析结果。
    # 回测代码运行过程中，还显示部分预测结果。例如在测试集第一个交易日（2020年7月2
    # 日）对个股下期收益的预测值，如HK00001预测值为-0.018582；又如不扣费及扣费后的
    # 日均收益、日度波动率、年化收益、信息比率和最大回撤。
    t_start = time.time()
    with R.start(experiment_name="backtest_analysis"):
        recorder = R.get_recorder(recorder_id=rid, experiment_name="train_model")
        model = recorder.load_object("trained_model")
        # prediction
        recorder = R.get_recorder()
        ba_rid = recorder.id
        sr = SigAnaRecord(model, dataset, recorder)
        sr.generate()

        # backtest and analysis
        par = PortAnaRecord(recorder, port_analysis_config)
        par.generate()

    t_end = time.time()
    print("backtest and analysis - Time count: %.3fs"%(t_end-t_start))

    # 回测和绩效分析结果读取
    # 完成策略回测后，调用qlib.contrib.report 模块展示回测和绩效分析结果。展示前首先执行
    # qlib.workflow.get_recorder 获取回测“实验”记录，相关结果均储存为 pkl 格式，执行
    # recorder.load_object 读取预测结果 pred.pkl、回测报告 report_normal.pkl、仓位情况
    # positions_normal.pkl 和持仓分析 port_analysis.pkl。
    
    from qlib.contrib.report import analysis_model, analysis_position
    from qlib.data import D
    recorder = R.get_recorder(ba_rid, experiment_name="backtest_analysis")
    pred_df = recorder.load_object("pred.pkl")
    pred_df_dates = pred_df.index.get_level_values(level='datetime')
    report_normal_df = recorder.load_object("portfolio_analysis/report_normal.pkl")
    report_normal_df = report_normal_df.dropna(axis=0)
    positions = recorder.load_object("portfolio_analysis/positions_normal.pkl")
    analysis_df = recorder.load_object("portfolio_analysis/port_analysis.pkl")
    
    #AI模型预测收益IC和Rank IC
    label_df = dataset.prepare("test", col_set="label")
    label_df.columns = ['label']
    pred_label = pd.concat([label_df, pred_df], axis=1, sort=True).reindex(label_df.index)
    analysis_position.score_ic_graph(pred_label)
    
    analysis_position.report_graph(report_normal_df)
    '''




    '''
    # 。AI选股模型包含因子生成和预处理、模型训练、策略回测
    # 各组件。在Qlib中这些组件通过工作流workflow串联在一起，每个组件均有参数控制。
    # 因此最简单的自定义策略方式是直接修改参数。另外，每个组件都有其对应源码，更灵活
    # 的自定义策略方式是修改源码或者仿照源码创建新的继承类。
    # 图表29： 各组件参数及对应源码所在路径
    # 参数                             参数说明                                对应源码所在路径
    # data_handler_config             数据集参数（特征标签生成和预处理）         qlib.contrib.data.handler
    # task                            模型训练参数
    #           model                 AI模型参数                              qlib.contrib.model
    #           dataset               数据集参数（训练、验证、测试 ）            qlib.data.dataset
    # port_analysis_config            策略回测参数
    #            strategy             策略参数                                qlib.contrib.strategy
    #            backtest             回测参数                                qlib.contrib.evaluate.backtest
    
    # 如果不满足于Qlib自带的Alpha158和Alpha360两个因子库，如何自定义新的特征（因
    # 子）？Alpha158和Alpha360的源码位于qlib.contrib.data.handler，这两个因子库继承了
    # qlib.data.dataset.handler.DataHandlerLP 类。DataHandlerLP 类计算因子的核心方法是
    # get_feature_config。通过修改get_feature_config以及它所调用的方法，可以自定义特征。
    # 下图展示自定义特征代码，定义了一个新的因子库类AlphaSimpleCustom，它继承了
    # Alpha158类，共包含6个因子，分别为5/10/20/30/60日均线与当前收盘价比值以及MACD。
    # 定义单个因子的方式是直接写出该因子的表达式，例如5日均线可写作Mean($close,5)，
    # 5 日均线与收盘价比值可写作Mean($close,5)/$close。这种因子定义方式简洁直观，便于
    # 研究者构建新因子。
    
    class AlphaSimpleCustom(Alpha158):
        def get_feature_config(self):
            # 6个因子，5/10/20/30/60日均线与当前收盘价比值， macd
            conf = {
                "ma":{"windows":[5,10,20,30,60]},
                "macd":{},
            }
            return  self.parse_config_to_fields(conf)
    
        @staticmethod
        def parse_config_to_fields(config):
            # create factors from config
            fields = []
            names = []
            if "ma" in config:
                windows = config["ma"].get("windows")
                fields += ["Mean($close, %d)/$close"% d for d in windows]
                names += ["MA%d" % d for d in windows]
            if "macd" in config:
                MACD_EXP = '(EMA($close, 12) - EMA($close, 26))/$close - EMA((EMA($close, 12)-EMA($close,26))/$close,9)/$close'
                fields += [MACD_EXP]
                names += ["MACD"]
                return fields, names
    
    
    # 自定义标签
    # Alpha158 因子库默认的标签定义方式为：股票t日的标签对应t+2日收盘价相对于t+1日
    # 收盘价的涨跌幅，相当于t日收盘后发信号，t+1日收盘时刻开仓，t+2日收盘时刻平仓。
    # 下面我们展示两种自定义标签方法。
    # 如果希望以vwap价交易，将标签定义为t+2日vwap价相对于t+1日vwap价的涨跌幅，
    # 那么可以在设置模型训练参数task时，将task[‘dataset’][‘handler’][’class’]的值从Alpha158
    # 改为Alpha158vwap，同时在设置回测参数port_analysis_config时，将交易价格deal_price
    # 的值从close改为vwap即可，代码实现如下:
    task = {
        "model":{...},
        "dataset":{
            "class": "DatasetH",
            "module_path":"qlib.data.dataset",
            "kwargs":{
                "handler":{
                    "class":"Alpha158vwap",
                    "module_path":"qlib.contrib.data.hanndler",
                    "kwargs":data_handler_config,
                },
                "segments":{...},
            },
        },
    }
    
    port_analysis_config = {
        "strateegy":{},
        "backtest":{
            "deal_price":"vwap",
        },
    
    }
    
    # 更灵活的自定义标签方式是修改因子库源码。在DataHandlerLP类（即Alpha158因子库
    # 的父类）中，计算标签的核心方法是 get_label_config，修改该方法可以自定义标签。如
    # 下图展示两个案例，分别以t+1日vwap价与t+2日vwap价之间的区间收益为标签，和
    # 以t+1日开盘价与t+6日开盘价之间的区间收益为标签。
    
    # 方法二
    class Alpha158vwap(Alpha158):
        def get_label_config(self):
            return (["Ref($vwap, -2)/Ref($vwap, -1) - 1"],["LABEL0"])
    
    # 如t日收盘生成因子，t+1开盘买入，t+6开盘卖出
    class AlphaSimpleCustom(Alpha158):
        def get_label_config(self):
            return (["Ref($open, -6)/Ref($open, -1) - 1"], ["LABEL0"])
    
    

    '''

if __name__ == '__main__':
    multiprocessing.freeze_support()  # 在Windows上使用多进程时需要

    main()