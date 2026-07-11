import multiprocessing as mp
import warnings
import os
warnings.filterwarnings('ignore')

# 限制并发，防止台式机过热
os.environ["NUMEXPR_MAX_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

def save_json(model_info):
    import os
    import json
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

    #print(f"模型信息已保存到: {info_file}")
    #print(f"模型位置: {model_info['artifact_uri']}")



def main():
    # Qlib是在Windows多进程环境的库，将导入语句放在工作函数内部是安全的选择。
    # 这样可以确保每个进程有独立的初始化环境，避免冲突。
    import qlib
    from pathlib import Path
    from qlib.data.filter import NameDFilter, ExpressionDFilter
    from qlib.contrib.data.handler import Alpha158, Alpha360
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
    from qlib.data import D
    from qlib.workflow import R
    #from qlib.workflow.record_temp import SigAnaRecord, PortAnaRecord
    from qlib.workflow.record_temp import SignalRecord, PortAnaRecord
    from qlib.utils import flatten_dict
    from qlib.workflow.record_temp import SigAnaRecord
    from qlib.contrib.report import analysis_position
    # from qlib.contrib.evaluate import backtest as backtest_func

    # 初始化数据环境
    # 获取项目根目录
    project_root = Path(__file__).parent
    provider_uri = project_root / "qlib\qlib_data\cn_data"
    qlib.init(provider_uri=provider_uri)

    nameDFilter = NameDFilter(name_rule_re='^(SH60|SH68)[0-9]{4}$')
    # 动态Filter
    expressionDFilter = ExpressionDFilter(rule_expression='$close>=1')
    # 获取2020年7-11月满足条件的股票代码
    instruments = D.instruments(market='all', filter_pipe=[nameDFilter, expressionDFilter])

    stock_list = D.list_instruments(instruments=instruments,
                                    start_time='2025-07-01',
                                    end_time='2026-11-30',
                                    as_list=True)

    print(f"{len(stock_list)}")
    print(stock_list[:5])
    print(stock_list[-5:])
    feat_df = D.features(instruments=['SH600036'], #instruments,
                         fields=['$close','$high','$low','$open','$adjclose','$factor','$volume','$amount','$vwap','$change'],
                         start_time='2025-10-01',
                         end_time='2026-03-10',
                         freq='day')
    print('股票历史行情：')
    print(feat_df.head())
    print(feat_df.tail())


    print("计算Alpha158特征（因子）和标签（收益）")
    # 计算Alpha158特征（因子）和标签（收益）
    # 设置参数
    data_handler_config = {
        "start_time": "2020-01-01",
        "end_time": "2020-11-30",
        "fit_start_time": "2020-01-01",
        "fit_end_time": "2020-06-30",
        "instruments": instruments, #这里instruments可以直接是股票代码列表['SH600036','SZ000001']
    }

    #  DataHandler三种配置方式的对比
    # 快捷字符串	使用 Qlib 预置的、动态变化的官方股票池，如 "csi500"。	instruments = "csi500"
    # 配置对象	动态筛选，基于某个市场池，再通过过滤器（filter_pipe）进行二次筛选。	instruments = D.instruments(market='all', filter_pipe=[...])
    # 直接列表	使用你自己定义的 固定股票列表，如从CSV文件读取的。	instruments = my_stock_list

    #h = Alpha360(**data_handler_config)
    h = Alpha158(**data_handler_config)

    # 获取因子名称
    print(h.get_cols())

    '''
    # 获取标签（收益）
    Alpha158_df_label = h.fetch(col_set='label')
    print("Alpha158_df_label: 标签（收益）")
    print(Alpha158_df_label)
    
    # 获取特征（因子）
    Alpha58_df_feature = h.fetch(col_set='feature')
    print("Alpha58_df_feature 特征因子")
    print(Alpha58_df_feature)
    '''
    # LightGBM选股策略构建
    #market = instruments
    #market = "csi300"
    market = "csi500"
    #market = "csi1000"
    #benchmark = "SH000300"
    benchmark = "SH000905"
    #benchmark = "SH000852"
    #handler_name = "Alpha360"
    handler_name = "Alpha158"
    # train model
    data_handler_config = {
        "start_time": "2025-01-01",
        "end_time": "2025-12-31",
        "fit_start_time": "2025-01-01",
        "fit_end_time": "2025-09-30",
        "instruments": market,
    }

    task = {
        "model": {
            "class": "LGBModel",  # 模型名称
            "module_path": "qlib.contrib.model.gbdt",  # 模型路径
            "kwargs": {
                "loss": "mse",  # 损失函数
                "colsample_bytree": 0.8879,  # 列采样比例
                "learning_rate": 0.0421,  # 学习率
                "subsample": 0.8789,  # 行采样比例
                "lambda_l1": 205.6999,  # L1正则化惩罚系数
                "lambda_l2": 580.9768,  # L2正则化惩罚系数
                "max_depth": 8,  # 最大树深
                "num_leaves": 210,  # 最大叶子节点数
                "num_threads": 20,  # 最大并行线程数
            },
        },
        "dataset": {  # 数据集参数
            "class": "DatasetH",  # 名称
            "module_path": "qlib.data.dataset",  # 路径
            "kwargs": {  # Dataset模型参数
                "handler": {  # 因子库参数
                    #"class": "Alpha158",  # 名称
                    "class": handler_name, #"Alpha360",  # 名称
                    "module_path": "qlib.contrib.data.handler",  # 路径
                    "kwargs": data_handler_config,  # Alpha158参数
                },
                "segments": {
                    "train": ("2025-01-01", "2025-07-31"),
                    "valid": ("2025-08-01", "2025-09-30"),
                    "test": ("2025-10-01", "2025-12-31"),
                },
            },
        },
    }
    IS_TRAINING = True
    # model initiation
    print("开始模型和数据初始化")
    t_start = time.time()
    model = init_instance_by_config(task["model"])
    dataset = init_instance_by_config(task["dataset"])
    t_end = time.time()
    cost_init = t_end - t_start
    print(f"模型初始化结束，耗时：{cost_init}")

    # 记录模型位置信息到日志文件
    model_info = {
        "market": market,
        "benchmark": benchmark,
        "experiment_name": "train_model",
        "handler_name": handler_name,
        "backtest_name": '',
        "run_id": '',
        'backtest_id': '',
        "train_time": '',
        "backtest_time": '',
        "init_cost_time": '',
        "train_cost_time": '',
        "backtest_cost_time": '',
        "train_artifact_uri": '',
        "backtest_artifact_uri": '',
    }

    if IS_TRAINING:
        print("开始训练")
        # start exp to train model
        t_start = time.time()
        with R.start(experiment_name="train_model") as exp:
            R.log_params(**flatten_dict(task))
            model.fit(dataset)
            R.save_objects(trained_model=model)
            # rid = R.get_recorder().id
            recorder = R.get_recorder()
            rid = recorder.id

        t_end = time.time()
        print("train model - Time count: %.3fs" % (t_end - t_start))

        # 记录模型位置信息到日志文件
        model_info ["experiment_name"] = "train_model"
        model_info ["run_id"] = rid
        model_info["train_artifact_uri"] = recorder.artifact_uri
        model_info["train_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        model_info["init_cost_time"] = f"{cost_init:.2f}"
        model_info["train_cost_time"] = f"{(t_end - t_start):.2f}"
        #save_json(model_info)
    else:
        rid = '263145221503436025/a4e4a6a6fbe04bbeae11e189f83b71db'

    port_analysis_config = {
        "executor": {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {
                "time_per_step": "day",
                "generate_portfolio_metrics": True,
            },
        },
        "strategy": {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy.signal_strategy",
            "kwargs": {
                "model": model,
                "dataset": dataset,
                "topk": 50,
                "n_drop": 5,
            },
        },
        "backtest": {
            "start_time": "2025-01-01",
            "end_time": "2025-12-31",
            "account": 100000000,
            "benchmark": benchmark,
            "exchange_kwargs": {
                "freq": "day",
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
            },
        },
    }
    print("开始回测分析...")
    t_start = time.time()

    # backtest and analysis
    with R.start(experiment_name="backtest_analysis"):
        recorder = R.get_recorder(recorder_id=rid, experiment_name="train_model")
        model = recorder.load_object("trained_model")

        # prediction
        recorder = R.get_recorder()
        ba_rid = recorder.id
        ba_uri = recorder.artifact_uri
        sr = SignalRecord(model, dataset, recorder)
        sr.generate()

        # backtest & analysis
        par = PortAnaRecord(recorder, port_analysis_config, "day")
        par.generate()
    # R.report(metric="ic", handler=dataset.handler)
    t_end = time.time()
    print("回测分析完成 - 耗时: %.3fs" % (t_end - t_start))

    model_info["backtest_name"] = "backtest_analysis"
    model_info["backtest_id"] = ba_rid
    model_info["backtest_artifact_uri"] = ba_uri
    model_info["backtest_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    model_info["backtest_cost_time"] = t_end - t_start
    save_json(model_info)

    recorder = R.get_recorder(recorder_id=ba_rid, experiment_name="backtest_analysis")
    print(recorder)
    pred_df = recorder.load_object("pred.pkl")
    report_normal_df = recorder.load_object("portfolio_analysis/report_normal_1day.pkl")
    positions = recorder.load_object("portfolio_analysis/positions_normal_1day.pkl")
    analysis_df = recorder.load_object("portfolio_analysis/port_analysis_1day.pkl")

    '''print("pred_df")
    print(pred_df)
    print("report_normal_df")
    print(report_normal_df)
    print("positions")
    print(positions)
    print("analysis_df")
    print(analysis_df)
    '''
    '''import matplotlib
    matplotlib.use('TkAgg')  # Windows推荐
    import matplotlib.pyplot as plt
    '''
    #analysis_position.report_graph(report_normal_df)

    '''plt.show()
    analysis_position.risk_analysis_graph(analysis_df, report_normal_df)
    plt.show()

    label_df = dataset.prepare("test", col_set="label")
    label_df.columns = ["label"]
    pred_label = pd.concat([label_df, pred_df], axis=1, sort=True).reindex(label_df.index)
    analysis_position.score_ic_graph(pred_label)
    plt.show()
    '''
    #analysis_model.model_performance_graph(pred_label)

    # 选股策略回测
    # 第一项 strategy 为策略参数，例如此处使用 TopkDropout 策略，
    # 每日等权持有topk=50 只股票，同时每日卖出持仓股票中最新预测收益最低的n_drop=5
    # 只股票，买入未持仓股票中最新预测收益最高的n_drop=5只股票。第二项backtest为回
    # 测参数，用于设置涨跌停限制、起始资金、业绩比较基准、成交价格、交易费率等信息。
    # prediction， backtest & analysis
    '''port_analysis_config = {
        "strategy": {  # 策略参数
            "class": "TopkDropoutStrategy",  # 策略名称
            "module_path": "qlib.contrib.strategy.signal_strategy",  # 策略路径
            "kwargs": {
                "topk": 50,  # 每日持仓股票数
                "n_drop": 5,  # 每日换仓股票数
            },
        },
        "backtest": {
            "verbose": False,  # 是否显示回测信息
            "limit_threshold": 0.095,  # np.inf,                              #涨跌停限制
            "account": 100000000,  # 起始资金
            "benchmark": benchmark,  # 业绩基准
            "deal_price": "close",  # 成交价，此处为收盘价
            "open_cost": 0.00015,  # 开仓交易费率
            "close_cost": 0.00015,  # 平仓交易费率
            "min_cost": 5,  # 最低交易费用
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
    # train_recorder = R.get_recorder(recorder_id=rid, experiment_name="train_model")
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
    # multiprocessing.freeze_support()  # 在Windows上使用多进程时需要
    try:
        mp.set_start_method('spawn', force=True) # Windows标准方式
    except RuntimeError:
        pass
    # 限制总进程数，最严格防护
    os.environ["LOKY_MAX_CPU_COUNT"] = "2"
    os.environ["JOBLIB_NUM_CPU"] = "2"

    main()