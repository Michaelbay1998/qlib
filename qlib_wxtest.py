import multiprocessing as mp
import warnings
import os
warnings.filterwarnings('ignore')

# 限制并发，防止台式机过热
os.environ["NUMEXPR_MAX_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"


def save_and_show_plotly_fig(fig, filename, width=1200, height=800):
    """
    保存并在终端中显示 Plotly 图形
    """
    try:
        if fig is None:
            print(f"Figure is None, cannot save or show {filename}")
            return

        import plotly.graph_objects as go
        from pathlib import Path

        # 确保todo目录存在
        Path("dat").mkdir(exist_ok=True)

        # 处理生成器或其他可迭代对象
        if hasattr(fig, '__iter__') and not isinstance(fig, (go.Figure, str, dict)):
            print(f"Warning: fig is a {type(fig).__name__}, attempting to convert...")
            try:
                fig_list = list(fig)
                if fig_list:
                    print(f"{filename}图像数量：{len(fig_list)}")
                    for i, fig in enumerate(fig_list):
                        if isinstance(fig, go.Figure):
                            print(f"Successfully converted to {type(fig).__name__}")
                            filepath = f"dat/{i}_{filename}"
                            fig.write_image(filepath, width=width, height=height)
                            print(f"Saved {filepath}")
                            # 在终端中显示图形
                            fig.show()
                            #save_and_show_plotly_fig(fig, f"risk_analysis{i}.png", width=1200, height=1200)

                    return
                    #fig = fig_list[0]
                else:
                    print(f"Cannot save/show {filename} - empty generator/iterable")
                    return
            except Exception as e:
                print(f"Cannot save/show {filename} - failed to convert iterable: {e}")
                return
        if isinstance(fig, go.Figure):
            # 保存图片到todo目录
            filepath = f"dat/{filename}"
            fig.write_image(filepath, width=width, height=height)
            print(f"Saved {filepath}")

            # 在终端中显示图形
            fig.show()

        else:
            print(f"Cannot save/show {filename} - not a Plotly Figure: {type(fig)}")
    except ImportError:
        print("Plotly not available, cannot save or show figure")
    except Exception as e:
        print(f"Error saving or showing {filename}: {e}")


def get_instruments(conn_db):
    import sqlite3
    import pandas as pd
    conn = sqlite3.connect(conn_db)
    #cur = conn.cursor()
    sql_script = f"""
        SELECT DISTINCT 股票代码 FROM 全部自选评分持仓股票; 
        """
    df = pd.read_sql_query(sql_script, conn)
    conn.close()
    codes = df['股票代码'].apply(lambda x: x.split('.')[1] + x.split('.')[0]).tolist()
    return codes


import pandas as pd


def daily_accuracy_by_quantile(df, quantiles=[0.9, 0.7, 0.5, 0.0]):
    """
    按天统计不同分位数组的正确率

    Parameters:
    -----------
    df : DataFrame
        包含 datetime, score, label, correct 列
    quantiles : list
        需要计算的分位数阈值（如0.9表示前10%）

    Returns:
    --------
    result : DataFrame
        每天各分位组的正确率
    """
    result = []

    for date, day_data in df.groupby('datetime'):
        # 按score降序排序
        day_sorted = day_data.sort_values('score', ascending=False)
        total_n = len(day_sorted)

        day_result = {'datetime': date}

        for q in quantiles:
            if q == 0.0:
                # 全部股票
                subset = day_sorted
                group_name = 'all'
            else:
                # 取前 (1-q) 比例
                n_top = int(total_n * (1 - q))
                if n_top == 0:
                    continue
                subset = day_sorted.head(n_top)
                group_name = f'top_{int((1 - q) * 100)}%'

            # 计算该组正确率
            accuracy = subset['correct'].mean() * 100  # 转换为百分比
            day_result[group_name] = round(accuracy, 2)

        result.append(day_result)

    return pd.DataFrame(result)


# 执行计算
#daily_stats = daily_accuracy_by_quantile(pred_label, quantiles=[0.9, 0.7, 0.5, 0.0])
#print(daily_stats.head(10))
def analyze_prediction_accuracy(pred_label, save_csv=True):
    """预测准确率完整分析流水线"""

    # 1. 数据检查
    required_cols = ['datetime', 'instrument', 'score', 'label']
    assert all(col in pred_label.columns for col in required_cols), "缺少必要列"

    # 2. 添加正确率标志
    pred_label['correct'] = (pred_label['score'] * pred_label['label']) > 0

    # 3. 按日、分层计算正确率
    daily_stats = daily_accuracy_by_quantile(pred_label)

    # 4. 计算汇总统计
    summary = daily_stats.drop('datetime', axis=1).agg(['mean', 'std', 'min', 'max', 'count'])

    # 5. 输出结果
    print("=" * 60)
    print("预测信号分层准确率分析报告")
    print("=" * 60)
    print(f"数据时间范围: {pred_label['datetime'].min()} 至 {pred_label['datetime'].max()}")
    print(f"总交易日数: {pred_label['datetime'].nunique()}")
    print(f"股票覆盖数: {pred_label['instrument'].nunique()}")
    print("\n各分组正确率统计 (%):")
    print(summary.round(2))

    # 6. 保存结果（可选）
    if save_csv:
        daily_stats.to_csv('daily_accuracy_by_quantile.csv', index=False)
        summary.to_csv('accuracy_summary.csv')
        print("\n结果已保存至 CSV 文件")

    return daily_stats, summary


    #daily_stats, summary = analyze_prediction_accuracy(pred_label)

def main():
    import pandas as pd
    import pickle
    import qlib
    from qlib.constant import REG_CN
    from qlib.utils import init_instance_by_config
    from pathlib import Path
    from qlib.contrib.report import analysis_model, analysis_position
    from qlib.data import D
    from qlib.contrib.strategy import TopkDropoutStrategy
    from qlib.contrib.evaluate import backtest_daily, risk_analysis

    from qlib.utils.time import Freq
    from qlib.utils import flatten_dict
    from qlib.backtest import backtest, executor

    # 初始化 Qlib
    #qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region=REG_CN)
    # 初始化数据环境
    # 获取项目根目录
    print("qlib.init")
    project_root = Path(__file__).parent
    provider_uri = project_root / "qlib\qlib_data\cn_data"
    qlib.init(provider_uri=provider_uri)
    TRAINING_MODEL = False
    instruments = get_instruments("d:/BACKUP/sqlite/testopm.db")
    IS_DISP = False
    IS_ANALYSIS = True
    pred_label = []
    model_config = {
        "lightgbm":{
            "class": "LGBModel",
            "module_path": "qlib.contrib.model.gbdt",
            "kwargs":{
                "loss": "mse",
                "colsample_bytree": 0.8879,
                "learning_rate": 0.2,
                "subsample": 0.8789,
                "lambda_l1": 205.6999,
                "lambda_l2": 580.9768,
                "max_depth": 8,
                "num_leaves": 210,
                "num_threads": 8,
            },
        },
    }
    if TRAINING_MODEL:
        BENCHMARK = "SH000300"
        FREQ = "day"
        # 配置任务
        task = {
            "model": {
                "class": "LGBModel",
                "module_path": "qlib.contrib.model.gbdt",
                "kwargs": {
                    "loss": "mse",
                    "colsample_bytree": 0.8,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "num_leaves": 128,
                    "num_threads": 8,
                    },
                },
            "dataset": {
                "class": "DatasetH",
                "module_path": "qlib.data.dataset",
                "kwargs": {
                    "handler": {
                        "class": "Alpha158",   # 158个内置因子
                        "module_path": "qlib.contrib.data.handler",
                        "kwargs": {
                            "start_time": "2015-01-01",
                            "end_time": "2025-12-31",
                            "instruments": instruments, #"csi300",  # 沪深300成分股
                            },
                    },
                    "segments": {
                        "train": ["2015-01-01", "2023-12-31"],
                        "valid": ["2024-01-01", "2024-12-31"],
                        "test": ["2025-01-01", "2025-12-31"],
                    },
                },
            },
        }

        print("init & 训练模型")
        # 训练模型
        model = init_instance_by_config(task["model"])
        dataset = init_instance_by_config(task["dataset"])

        model.fit(dataset)

        print("预测")
        # 预测
        pred = model.predict(dataset)
        print("预测结果（分数越高越看好）：")
        print(pred.head(20))
        print(f"pred.name before: {pred.name}")
        pred.name = 'score'
        # analysis model
        label_df = dataset.prepare("test", col_set="label")
        label_df.columns = ["label"]
        pred_label = pd.concat([label_df, pred], axis=1, sort=True).reindex(label_df.index)
        pred_label.to_csv("dat\\predwx.csv")

        '''Alpha158：内置 158 个因子
        Qlib 内置了 158 个经过验证的 Alpha 因子：
        ├── 动量因子（10/20/60日收益率）
        ├── 波动率因子（历史波动率、ATR）
        ├── 量价因子（成交量变化、量比）
        ├── 技术指标（MACD、RSI、KDJ、布林带）
        ├── 均线因子（MA5/10/20/60偏离度）
        └── 更多...
        
        你不需要自己构建因子——Qlib 已经帮你做好了。
        '''

        # 回测

        # 策略：每天买预测分数最高的 50 只
        strategy_config = {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy.signal_strategy",
            "kwargs": {
                "signal": pred,
                "topk": 50,           # 买前50名
                "n_drop": 5,          # 每天最多换5只
            },
        }

        # 回测
        #report, positions = backtest_daily(pred, strategy=strategy_config)
        report_normal_df, positions = backtest_daily(
            start_time='2025-01-01',
            end_time='2025-12-31',
            strategy=strategy_config,
            #executor: Union[str, dict, _executor.BaseExecutor] = None,
            account=1000000,#: Union[float, int, position.Position] = 1e8,
            benchmark=BENCHMARK, # "SH000300",

            #exchange_kwargs: dict = None,
            #pos_type: str = "Position",
            #pred, strategy=strategy_config)
            )


        # Generate analysis graph and monthly analysis
        print("重新调用回测")
        STRATEGY_CONFIG = {
            "topk": 50,
            "n_drop": 5,
            # pred_score, pd.Series
            "signal": pred,
        }

        EXECUTOR_CONFIG = {
                    "time_per_step": FREQ, #"day",
                    "generate_portfolio_metrics": True,
                }

        backtest_config = {
            "start_time": "2025-01-01",
            "end_time": "2025-12-31",
            "account": 1000000,
            "benchmark": BENCHMARK,
            "exchange_kwargs": {
                "freq": FREQ,
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
            },
        }

        # strategy object
        strategy_obj = TopkDropoutStrategy(**STRATEGY_CONFIG)
        # executor object
        executor_obj = executor.SimulatorExecutor(**EXECUTOR_CONFIG)
        # backtest
        portfolio_metric_dict, indicator_dict = backtest(executor=executor_obj, strategy=strategy_obj,
                                                         **backtest_config)
        analysis_freq = "{0}{1}".format(*Freq.parse(FREQ))
        # backtest info
        report_normal_df1, positions_normal = portfolio_metric_dict.get(analysis_freq)
        analysis = dict()
        analysis["excess_return_without_cost"] = risk_analysis(
            report_normal_df1["return"] - report_normal_df1["bench"], freq=analysis_freq
        )
        analysis["excess_return_with_cost"] = risk_analysis(
            report_normal_df1["return"] - report_normal_df1["bench"] - report_normal_df1["cost"], freq=analysis_freq
        )

        analysis_df = pd.concat(analysis)  # type: pd.DataFrame


        '''print(f"""
        === Qlib 回测结果 ===
        年化收益：{report['annualized_return']:.1%}
        最大回撤：{report['max_drawdown']:.1%}
        夏普比率：{report['sharpe']:.2f}
        信息比率：{report['information_ratio']:.2f}
        """)
        '''
        #report_normal_df.to_csv("dat\\reportwx.csv")
        #positions.to_csv("dat\\positionswx.csv")
        with open('dat\\report_normal_df.pkl', 'wb') as f:  # 'wb' 表示以二进制写入模式打开
            pickle.dump(report_normal_df, f)
        with open('dat\\positions.pkl', 'wb') as f:  # 'wb' 表示以二进制写入模式打开
            pickle.dump(positions, f)
        with open('dat\\pred_label.pkl', 'wb') as f:  # 'wb' 表示以二进制写入模式打开
            pickle.dump(pred_label, f)
        with open('dat\\analysis_df.pkl', 'wb') as f:  # 'wb' 表示以二进制写入模式打开
            pickle.dump(analysis_df, f)
        with open('dat\\report_normal_df1.pkl', 'wb') as f:  # 'wb' 表示以二进制写入模式打开
            pickle.dump(report_normal_df1, f)
    else:
        print("读取pkl")
        with open('dat\\report_normal_df.pkl', 'rb') as f:  # 'wb' 表示以二进制写入模式打开
            report_normal_df = pickle.load(f)
        with open('dat\\positions.pkl', 'rb') as f:  # 'wb' 表示以二进制写入模式打开
            positions = pickle.load(f)
        with open('dat\\pred_label.pkl', 'rb') as f:  # 'wb' 表示以二进制写入模式打开
            pred_label = pickle.load(f)
        with open('dat\\analysis_df.pkl', 'rb') as f:  # 'wb' 表示以二进制写入模式打开
            analysis_df = pickle.load(f)
        with open('dat\\report_normal_df1.pkl', 'rb') as f:  # 'wb' 表示以二进制写入模式打开
            report_normal_df1 = pickle.load(f)

    if IS_DISP:
        print("Generating score IC analysis...")
        try:
            # 修复score_ic_graph显示问题：强制返回figure对象而不是直接显示
            fig_score_ic = analysis_position.score_ic_graph(pred_label, show_notebook=False)

            # 处理返回的元组
            if isinstance(fig_score_ic, (list, tuple)) and len(fig_score_ic) > 0:
                print(f"score IC analysis graph: {len(fig_score_ic)}")
                fig_score_ic = fig_score_ic[0]

            # 保存并显示图形到todo目录
            save_and_show_plotly_fig(fig_score_ic, "score_ic_analysis.png", width=1200, height=800)

        except Exception as e:
            print(f"Error in score_ic_graph: {e}")
            import traceback
            traceback.print_exc()

        print("Generating model performance analysis...")
        try:
            fig_model_performance = analysis_model.model_performance_graph(pred_label, show_notebook=False)

            # 处理返回的元组
            if isinstance(fig_model_performance, (list, tuple)) and len(fig_model_performance) > 0:
                print(f"model performence graph: {len(fig_model_performance)}")
                for i, fig in enumerate(fig_model_performance):
                    save_and_show_plotly_fig(fig, f"model_performence{i}.png", width=1200, height=1200)

                #fig_model_performance = fig_model_performance[0]
            else:
                save_and_show_plotly_fig(fig_model_performance, "model_performance.png", width=1200, height=800)

        except Exception as e:
            print(f"Error in model_performance_graph: {e}")
            import traceback
            traceback.print_exc()


        print("Generating report analysis...")
        try:
            # 修复report_graph显示问题：强制返回figure对象而不是直接显示
            fig_report = analysis_position.report_graph(report_normal_df, show_notebook=False)

            # 处理返回的元组或列表
            if isinstance(fig_report, (list, tuple)) and len(fig_report) > 0:
                print(f"report analysis graph: {len(fig_report)}")
                fig_report = fig_report[0]  # 取第一个图形

            # 保存并显示图形到todo目录
            save_and_show_plotly_fig(fig_report, "report_analysis.png", width=1200, height=1200)

        except Exception as e:
            print(f"Error in report_graph: {e}")
            import traceback
            traceback.print_exc()

        # Ranking percentage of stocks buy, sell, and holding on the trading day.
        # Average rank-ratio(similar to **sell_df['label'].rank(ascending=False) / len(sell_df)**) of daily trading
        print("Generating Ranking percentage of stocks buy, sell, and holding on the trading day.")
        pred_label_dates = pred_label.index.get_level_values(level='datetime')
        #features_df = D.features(D.instruments('csi300'), ['Ref($close, -1)/$close-1'], pred_label_dates.min(), pred_label_dates.max())
        features_df = D.features(instruments, ['Ref($close, -1)/$close-1'], pred_label_dates.min(), pred_label_dates.max())
        features_df.columns = ['label']

        #analysis_position.rank_label_graph(positions, features_df, pred_label_dates.min(), pred_label_dates.max())
        try:
            # 修复report_graph显示问题：强制返回figure对象而不是直接显示
            #fig_report = analysis_position.report_graph(report_normal_df, show_notebook=False)
            fig_report = analysis_position.rank_label_graph(positions, features_df, pred_label_dates.min(), pred_label_dates.max(), show_notebook=False)
            # 处理返回的元组或列表
            if isinstance(fig_report, (list, tuple)) and len(fig_report) > 0:
                print(f"Ranking_percentage graph: {len(fig_report)}")
                fig_report = fig_report[0]  # 取第一个图形
            # 保存并显示图形到todo目录
            save_and_show_plotly_fig(fig_report, "Ranking_percentage.png", width=1200, height=1200)

        except Exception as e:
            print(f"Error in Ranking percentage: {e}")
            import traceback
            traceback.print_exc()

        print("Backtest buy, sell, and holding cumulative return graph")
        #pred_df_dates = pred_df.index.get_level_values(level='datetime')
        #features_df = D.features(D.instruments('csi500'), ['Ref($close, -1)/$close - 1'], pred_df_dates.min(), pred_df_dates.max())
        #features_df.columns = ['label']
        try:
            # 修复report_graph显示问题：强制返回figure对象而不是直接显示
            #fig_report = analysis_position.report_graph(report_normal_df, show_notebook=False)
            fig_report = analysis_position.cumulative_return_graph(positions, report_normal_df, features_df, show_notebook=False)
            # 处理返回的元组或列表
            if isinstance(fig_report, (list, tuple)) and len(fig_report) > 0:
                print(f"cumulative_return graph: {len(fig_report)}")
                fig_report = fig_report[0]  # 取第一个图形
            # 保存并显示图形到todo目录
            save_and_show_plotly_fig(fig_report, "cumulative_return.png", width=1200, height=1200)
        except Exception as e:
            print(f"Error in cumulative return graph: {e}")
            import traceback
            traceback.print_exc()

        print("risk_analysis_graph")
        try:
            #analysis_position.risk_analysis_graph(analysis_df, report_normal_df1)
            # 修复report_graph显示问题：强制返回figure对象而不是直接显示
            #fig_report = analysis_position.report_graph(report_normal_df, show_notebook=False)
            fig_report = analysis_position.risk_analysis_graph(analysis_df, report_normal_df1, show_notebook=False)
            # 处理返回的元组或列表
            if isinstance(fig_report, (list, tuple)) and len(fig_report) > 0:
                print(f"risk analysis graph: {len(fig_report)}")
                for i, fig in enumerate(fig_report):
                    #fig_report = fig_report[0]  # 取第一个图形
                    save_and_show_plotly_fig(fig, f"risk_analysis{i}.png", width=1200, height=1200)
            else:
                save_and_show_plotly_fig(fig_report, "risk_analysis.png", width=1200, height=1200)
        except Exception as e:
            print(f"Error in risk analysis graph: {e}")
            import traceback
            traceback.print_exc()
    if IS_ANALYSIS:
        pred_label = pd.read_csv("dat\\predwx.csv")
        analyze_prediction_accuracy(pred_label=pred_label,save_csv=False)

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
    '''TEST_DB = "d:/BACKUP/sqlite/testopm.db"
    codes = get_instruments("d:/BACKUP/sqlite/testopm.db")
    print(len(codes))
    print(codes)
    '''