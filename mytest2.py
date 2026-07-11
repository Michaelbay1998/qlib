import multiprocessing as mp
import warnings
import os
warnings.filterwarnings('ignore')

# 限制并发，防止台式机过热
os.environ["NUMEXPR_MAX_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

# market = "csi500"
#market = "csi1000"
#benchmark = "SH000905"
#feature_names = ['KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2', 'OPEN0', 'HIGH0', 'LOW0', 'VWAP0', 'ROC5', 'ROC10', 'ROC20', 'ROC30', 'ROC60', 'MA5', 'MA10', 'MA20', 'MA30', 'MA60', 'STD5', 'STD10', 'STD20', 'STD30', 'STD60', 'BETA5', 'BETA10', 'BETA20', 'BETA30', 'BETA60', 'RSQR5', 'RSQR10', 'RSQR20', 'RSQR30', 'RSQR60', 'RESI5', 'RESI10', 'RESI20', 'RESI30', 'RESI60', 'MAX5', 'MAX10', 'MAX20', 'MAX30', 'MAX60', 'MIN5', 'MIN10', 'MIN20', 'MIN30', 'MIN60', 'QTLU5', 'QTLU10', 'QTLU20', 'QTLU30', 'QTLU60', 'QTLD5', 'QTLD10', 'QTLD20', 'QTLD30', 'QTLD60', 'RANK5', 'RANK10', 'RANK20', 'RANK30', 'RANK60', 'RSV5', 'RSV10', 'RSV20', 'RSV30', 'RSV60', 'IMAX5', 'IMAX10', 'IMAX20', 'IMAX30', 'IMAX60', 'IMIN5', 'IMIN10', 'IMIN20', 'IMIN30', 'IMIN60', 'IMXD5', 'IMXD10', 'IMXD20', 'IMXD30', 'IMXD60', 'CORR5', 'CORR10', 'CORR20', 'CORR30', 'CORR60', 'CORD5', 'CORD10', 'CORD20', 'CORD30', 'CORD60', 'CNTP5', 'CNTP10', 'CNTP20', 'CNTP30', 'CNTP60', 'CNTN5', 'CNTN10', 'CNTN20', 'CNTN30', 'CNTN60', 'CNTD5', 'CNTD10', 'CNTD20', 'CNTD30', 'CNTD60', 'SUMP5', 'SUMP10', 'SUMP20', 'SUMP30', 'SUMP60', 'SUMN5', 'SUMN10', 'SUMN20', 'SUMN30', 'SUMN60', 'SUMD5', 'SUMD10', 'SUMD20', 'SUMD30', 'SUMD60', 'VMA5', 'VMA10', 'VMA20', 'VMA30', 'VMA60', 'VSTD5', 'VSTD10', 'VSTD20', 'VSTD30', 'VSTD60', 'WVMA5', 'WVMA10', 'WVMA20', 'WVMA30', 'WVMA60', 'VSUMP5', 'VSUMP10', 'VSUMP20', 'VSUMP30', 'VSUMP60', 'VSUMN5', 'VSUMN10', 'VSUMN20', 'VSUMN30', 'VSUMN60', 'VSUMD5', 'VSUMD10', 'VSUMD20', 'VSUMD30', 'VSUMD60', 'LABEL0']

#market_sel = "csi300"
market_sel = "csi500"
#benchmark = "SH000300"
benchmark = "SH000905"
#handler_name = "Alpha360"
handler_name = "Alpha158"
feature_360 = ['CLOSE59', 'CLOSE58', 'CLOSE57', 'CLOSE56', 'CLOSE55', 'CLOSE54', 'CLOSE53', 'CLOSE52', 'CLOSE51',
               'CLOSE50', 'CLOSE49', 'CLOSE48', 'CLOSE47', 'CLOSE46', 'CLOSE45', 'CLOSE44', 'CLOSE43', 'CLOSE42',
               'CLOSE41', 'CLOSE40', 'CLOSE39', 'CLOSE38', 'CLOSE37', 'CLOSE36', 'CLOSE35', 'CLOSE34', 'CLOSE33',
               'CLOSE32', 'CLOSE31', 'CLOSE30', 'CLOSE29', 'CLOSE28', 'CLOSE27', 'CLOSE26', 'CLOSE25', 'CLOSE24',
               'CLOSE23', 'CLOSE22', 'CLOSE21', 'CLOSE20', 'CLOSE19', 'CLOSE18', 'CLOSE17', 'CLOSE16', 'CLOSE15',
               'CLOSE14', 'CLOSE13', 'CLOSE12', 'CLOSE11', 'CLOSE10', 'CLOSE9', 'CLOSE8', 'CLOSE7', 'CLOSE6', 'CLOSE5',
               'CLOSE4', 'CLOSE3', 'CLOSE2', 'CLOSE1', 'CLOSE0', 'OPEN59', 'OPEN58', 'OPEN57', 'OPEN56', 'OPEN55',
               'OPEN54', 'OPEN53', 'OPEN52', 'OPEN51', 'OPEN50', 'OPEN49', 'OPEN48', 'OPEN47', 'OPEN46', 'OPEN45',
               'OPEN44', 'OPEN43', 'OPEN42', 'OPEN41', 'OPEN40', 'OPEN39', 'OPEN38', 'OPEN37', 'OPEN36', 'OPEN35',
               'OPEN34', 'OPEN33', 'OPEN32', 'OPEN31', 'OPEN30', 'OPEN29', 'OPEN28', 'OPEN27', 'OPEN26', 'OPEN25',
               'OPEN24', 'OPEN23', 'OPEN22', 'OPEN21', 'OPEN20', 'OPEN19', 'OPEN18', 'OPEN17', 'OPEN16', 'OPEN15',
               'OPEN14', 'OPEN13', 'OPEN12', 'OPEN11', 'OPEN10', 'OPEN9', 'OPEN8', 'OPEN7', 'OPEN6', 'OPEN5', 'OPEN4',
               'OPEN3', 'OPEN2', 'OPEN1', 'OPEN0', 'HIGH59', 'HIGH58', 'HIGH57', 'HIGH56', 'HIGH55', 'HIGH54', 'HIGH53',
               'HIGH52', 'HIGH51', 'HIGH50', 'HIGH49', 'HIGH48', 'HIGH47', 'HIGH46', 'HIGH45', 'HIGH44', 'HIGH43',
               'HIGH42', 'HIGH41', 'HIGH40', 'HIGH39', 'HIGH38', 'HIGH37', 'HIGH36', 'HIGH35', 'HIGH34', 'HIGH33',
               'HIGH32', 'HIGH31', 'HIGH30', 'HIGH29', 'HIGH28', 'HIGH27', 'HIGH26', 'HIGH25', 'HIGH24', 'HIGH23',
               'HIGH22', 'HIGH21', 'HIGH20', 'HIGH19', 'HIGH18', 'HIGH17', 'HIGH16', 'HIGH15', 'HIGH14', 'HIGH13',
               'HIGH12', 'HIGH11', 'HIGH10', 'HIGH9', 'HIGH8', 'HIGH7', 'HIGH6', 'HIGH5', 'HIGH4', 'HIGH3', 'HIGH2',
               'HIGH1', 'HIGH0', 'LOW59', 'LOW58', 'LOW57', 'LOW56', 'LOW55', 'LOW54', 'LOW53', 'LOW52', 'LOW51',
               'LOW50', 'LOW49', 'LOW48', 'LOW47', 'LOW46', 'LOW45', 'LOW44', 'LOW43', 'LOW42', 'LOW41', 'LOW40',
               'LOW39', 'LOW38', 'LOW37', 'LOW36', 'LOW35', 'LOW34', 'LOW33', 'LOW32', 'LOW31', 'LOW30', 'LOW29',
               'LOW28', 'LOW27', 'LOW26', 'LOW25', 'LOW24', 'LOW23', 'LOW22', 'LOW21', 'LOW20', 'LOW19', 'LOW18',
               'LOW17', 'LOW16', 'LOW15', 'LOW14', 'LOW13', 'LOW12', 'LOW11', 'LOW10', 'LOW9', 'LOW8', 'LOW7', 'LOW6',
               'LOW5', 'LOW4', 'LOW3', 'LOW2', 'LOW1', 'LOW0', 'VWAP59', 'VWAP58', 'VWAP57', 'VWAP56', 'VWAP55',
               'VWAP54', 'VWAP53', 'VWAP52', 'VWAP51', 'VWAP50', 'VWAP49', 'VWAP48', 'VWAP47', 'VWAP46', 'VWAP45',
               'VWAP44', 'VWAP43', 'VWAP42', 'VWAP41', 'VWAP40', 'VWAP39', 'VWAP38', 'VWAP37', 'VWAP36', 'VWAP35',
               'VWAP34', 'VWAP33', 'VWAP32', 'VWAP31', 'VWAP30', 'VWAP29', 'VWAP28', 'VWAP27', 'VWAP26', 'VWAP25',
               'VWAP24', 'VWAP23', 'VWAP22', 'VWAP21', 'VWAP20', 'VWAP19', 'VWAP18', 'VWAP17', 'VWAP16', 'VWAP15',
               'VWAP14', 'VWAP13', 'VWAP12', 'VWAP11', 'VWAP10', 'VWAP9', 'VWAP8', 'VWAP7', 'VWAP6', 'VWAP5', 'VWAP4',
               'VWAP3', 'VWAP2', 'VWAP1', 'VWAP0', 'VOLUME59', 'VOLUME58', 'VOLUME57', 'VOLUME56', 'VOLUME55', 'VOLUME54',
               'VOLUME53', 'VOLUME52', 'VOLUME51', 'VOLUME50', 'VOLUME49', 'VOLUME48', 'VOLUME47', 'VOLUME46',
               'VOLUME45', 'VOLUME44', 'VOLUME43', 'VOLUME42', 'VOLUME41', 'VOLUME40', 'VOLUME39', 'VOLUME38',
               'VOLUME37', 'VOLUME36', 'VOLUME35', 'VOLUME34', 'VOLUME33', 'VOLUME32', 'VOLUME31', 'VOLUME30', 'VOLUME29',
               'VOLUME28', 'VOLUME27', 'VOLUME26', 'VOLUME25', 'VOLUME24', 'VOLUME23', 'VOLUME22', 'VOLUME21', 'VOLUME20',
               'VOLUME19', 'VOLUME18', 'VOLUME17', 'VOLUME16', 'VOLUME15', 'VOLUME14', 'VOLUME13', 'VOLUME12', 'VOLUME11',
               'VOLUME10', 'VOLUME9', 'VOLUME8', 'VOLUME7', 'VOLUME6', 'VOLUME5', 'VOLUME4', 'VOLUME3', 'VOLUME2',
               'VOLUME1', 'VOLUME0', 'LABEL0']
feature_158 = ['KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2', 'OPEN0', 'HIGH0', 'LOW0',
                 'VWAP0', 'ROC5', 'ROC10', 'ROC20', 'ROC30', 'ROC60', 'MA5', 'MA10', 'MA20', 'MA30', 'MA60', 'STD5',
                 'STD10', 'STD20', 'STD30', 'STD60', 'BETA5', 'BETA10', 'BETA20', 'BETA30', 'BETA60', 'RSQR5', 'RSQR10',
                 'RSQR20', 'RSQR30', 'RSQR60', 'RESI5', 'RESI10', 'RESI20', 'RESI30', 'RESI60', 'MAX5', 'MAX10',
                 'MAX20', 'MAX30', 'MAX60', 'MIN5', 'MIN10', 'MIN20', 'MIN30', 'MIN60', 'QTLU5', 'QTLU10', 'QTLU20',
                 'QTLU30', 'QTLU60', 'QTLD5', 'QTLD10', 'QTLD20', 'QTLD30', 'QTLD60', 'RANK5', 'RANK10', 'RANK20',
                 'RANK30', 'RANK60', 'RSV5', 'RSV10', 'RSV20', 'RSV30', 'RSV60', 'IMAX5', 'IMAX10', 'IMAX20', 'IMAX30',
                 'IMAX60', 'IMIN5', 'IMIN10', 'IMIN20', 'IMIN30', 'IMIN60', 'IMXD5', 'IMXD10', 'IMXD20', 'IMXD30',
                 'IMXD60', 'CORR5', 'CORR10', 'CORR20', 'CORR30', 'CORR60', 'CORD5', 'CORD10', 'CORD20', 'CORD30',
                 'CORD60', 'CNTP5', 'CNTP10', 'CNTP20', 'CNTP30', 'CNTP60', 'CNTN5', 'CNTN10', 'CNTN20', 'CNTN30',
                 'CNTN60', 'CNTD5', 'CNTD10', 'CNTD20', 'CNTD30', 'CNTD60', 'SUMP5', 'SUMP10', 'SUMP20', 'SUMP30',
                 'SUMP60', 'SUMN5', 'SUMN10', 'SUMN20', 'SUMN30', 'SUMN60', 'SUMD5', 'SUMD10', 'SUMD20', 'SUMD30',
                 'SUMD60', 'VMA5', 'VMA10', 'VMA20', 'VMA30', 'VMA60', 'VSTD5', 'VSTD10', 'VSTD20', 'VSTD30', 'VSTD60',
                 'WVMA5', 'WVMA10', 'WVMA20', 'WVMA30', 'WVMA60', 'VSUMP5', 'VSUMP10', 'VSUMP20', 'VSUMP30', 'VSUMP60',
                 'VSUMN5', 'VSUMN10', 'VSUMN20', 'VSUMN30', 'VSUMN60', 'VSUMD5', 'VSUMD10', 'VSUMD20', 'VSUMD30',
                 'VSUMD60', 'LABEL0']

# 基础 K 线形态因子（9个）
# 这些因子基于单日 K 线数据计算：
# KMID: (收盘价-开盘价)/开盘价 - 反映日内价格变动幅度
# KLEN: (最高价-最低价)/开盘价 - 反映日内波动范围
# KMID2: (收盘价-开盘价)/(最高价-最低价+1e-12) - 调整后的日内价格变动
# KUP: (最高价-开盘价和收盘价的较大者)/开盘价 - 上影线比例
# KUP2: (最高价-开盘价和收盘价的较大者)/(最高价-最低价+1e-12) - 上影线相对比例
# KLOW: (开盘价和收盘价的较小者-最低价)/开盘价 - 下影线比例
# KLOW2: (开盘价和收盘价的较小者-最低价)/(最高价-最低价+1e-12) - 下影线相对比例
# KSFT: (2*收盘价-最高价-最低价)/开盘价 - 价格位置指标
# KSFT2: (2*收盘价-最高价-最低价)/(最高价-最低价+1e-12) - 调整后的价格位置指标
#
# 价格因子（4个）
# OPEN0, HIGH0, LOW0, VWAP0: 当日开盘价、最高价、最低价、成交量加权平均价除以收盘价
# 趋势因子
# ROC5-ROC60: 过去 d 天的价格变化率 (d=5,10,20,30,60)
# MA5-MA60: 过去 d 天的简单移动平均价格除以当前收盘价
# BETA5-BETA60: 过去 d 天价格线性回归的斜率
# RSQR5-RSQR60: 过去 d 天线性回归的 R² 值，衡量趋势的线性程度
# RESI5-RESI60: 过去 d 天线性回归的残差
#
# 价格位置因子
# MAX5-MAX60: 过去 d 天的最高价除以当前收盘价
# MIN5-MIN60: 过去 d 天的最低价除以当前收盘价
# QTLU5-QTLU60: 过去 d 天收盘价的 80% 分位数除以当前收盘价
# QTLD5-QTLD60: 过去 d 天收盘价的 20% 分位数除以当前收盘价
# RANK5-RANK60: 当前收盘价在过去 d 天中的百分位排名
# RSV5-RSV60: 未成熟随机值，(收盘价-最低价)/(最高价-最低价)，KDJ 指标的基础
#
# 时间序列因子
# IMAX5-IMAX60: 过去 d 天中最高价出现的时间位置（距今天数/d）
# IMIN5-IMIN60: 过去 d 天中最低价出现的时间位置
# IMXD5-IMXD60: 最高价和最低价出现的时间差
#
# 相关性和成交量因子
# CORR5-CORR60: 收盘价与对数成交量的相关性
# CORD5-CORD60: 价格变化率与成交量变化率的相关性
#
# 价格统计因子
# CNTP5-CNTP60: 过去 d 天中价格上涨的天数比例
# CNTN5-CNTN60: 过去 d 天中价格下跌的天数比例
# CNTD5-CNTD60: 上涨天数比例 - 下跌天数比例
#
# 动量因子
# SUMP5-SUMP60: 总涨幅 / 总绝对价格变化（类似 RSI 的组成部分）
# SUMN5-SUMN60: 总跌幅 / 总绝对价格变化
# SUMD5-SUMD60: (总涨幅 - 总跌幅) / 总绝对价格变化
#
# 成交量因子
# VMA5-VMA60: 成交量移动平均 / 当前成交量
# VSTD5-VSTD60: 成交量的标准差 / 当前成交量
# WVMA5-WVMA60: 成交量加权的价格变化波动率
# VSUMP5-VSUMP60: 成交量增加天数比例
# VSUMN5-VSUMN60: 成交量减少天数比例
#
# VSUMD5-VSUMD60: 成交量增加比例 - 成交量减少比例
# 标签
# LABEL0: 预测目标，通常是未来收益率
# 这些因子涵盖了价格、成交量、趋势、动量、波动性等多个维度，是量化交易中常用的技术指标集合。
# VWAP：成交量加权平均价（Volume Weighted Average Price）VWAP 常被用作成交价格（deal_price）的基准选项之一。
# 当配置成交价格使用 VWAP 时，意味着系统模拟订单是以该时间段的成交量加权平均价来执行的，这比单纯使用收盘价（close price）
# 更能模拟机构大单交易的实际成本
# VWAP0 是一个特征因子，它的计算方式是 $vwap/$close，即当日的成交量加权平均价除以收盘价。这个比值可以反映当天盘中成交重心与收盘价的偏离程度。

def get_datatset():
    from qlib.utils import exists_qlib_data, init_instance_by_config

    market = market_sel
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
                    "class": handler_name,#"Alpha158",  # 名称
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

    '''market = "csi300"
    data_handler_config = {
        "start_time": "2020-01-01",
        "end_time": "2020-11-30",
        "fit_start_time": "2020-01-01",
        "fit_end_time": "2020-06-30",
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
                    "class": "Alpha158",  # 名称
                    "module_path": "qlib.contrib.data.handler",  # 路径
                    "kwargs": data_handler_config,  # Alpha158参数
                },
                "segments": {
                    "train": ("2020-01-01", "2020-04-30"),
                    "valid": ("2020-05-01", "2020-06-30"),
                    "test": ("2020-07-01", "2020-11-30"),
                },
            },
        },
    }
    '''
    dataset = init_instance_by_config(task["dataset"])
    return dataset


def log_message(message, log_file='pyalcross.log'):
    """
    记录日志到指定的文件中。

    参数：
    - message (str): 要记录的日志内容。
    - log_file (str): 日志文件的路径和名称，默认为'app.log'。
    """
    try:
        # 获取当前时间并格式化为字符串
        # current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # 组合日志记录
        # log_entry = f"[{current_time}] - {message}\n"
        log_entry = f"{message}\n"
        # 使用'with open'以追加模式打开日志文件
        with open(log_file, 'a', encoding='utf-8') as file:
            file.write(log_entry)
        # print(f"日志已记录到{log_file}")
        print(message)

    except Exception as e:
        print(f"记录日志时发生错误：{str(e)}")


def main():
    import pandas as pd
    import qlib
    from pathlib import Path
    from qlib.workflow import R
    from qlib.contrib.strategy.signal_strategy import TopkDropoutStrategy
    from qlib.contrib.report import analysis_model, analysis_position
    from qlib.data import D
    from plotqlib import (
        plot_backtest_with_matplotlib,
        plot_risk_analysis_with_matplotlib,
        plot_ic_analysis_with_matplotlib,
        plot_ic_decay_analysis,
        plot_model_performance_with_matplotlib,
        plot_simple_turnover_alpha_analysis,
        plot_strategy_turnover_and_alpha_analysis,
    )

    # 初始化数据环境
    # 获取项目根目录
    project_root = Path(__file__).parent
    provider_uri = project_root / "qlib\qlib_data\cn_data"
    qlib.init(provider_uri=provider_uri)

    # df = pd.read_pickle("path/to/your_file.pkl")
    '''report_normal_df = pd.read_pickle("D:\\pythonsrc\\qlib\\mlruns\\858710505322942441\\ade1041aa3cf40908d62eb134e6d719d\\artifacts\portfolio_analysis\\report_normal_1day.pkl")
    positions = pd.read_pickle("D:\\pythonsrc\\qlib\\mlruns\\858710505322942441\\ade1041aa3cf40908d62eb134e6d719d\\artifacts\portfolio_analysis\\positions_normal_1day.pkl")
    analysis_df = pd.read_pickle("D:\\pythonsrc\\qlib\\mlruns\\858710505322942441\\ade1041aa3cf40908d62eb134e6d719d\\artifacts\portfolio_analysis\\port_analysis_1day.pkl")
    '''
    # recorder = R.get_recorder(recorder_id='c52344a724de459db75962b29524d9e2', experiment_name="train_model")
    # recorder = R.get_recorder(recorder_id='39fa25a5bdfb4a41880323d1f2acb25c', experiment_name="train_model")
    recorder = R.get_recorder(recorder_id='9af37b12f475460181b133deaada428b', experiment_name="train_model")
    model = recorder.load_object("trained_model")

    # recorder = R.get_recorder(recorder_id='ade1041aa3cf40908d62eb134e6d719d', experiment_name="backtest_analysis")
    # recorder = R.get_recorder(recorder_id='470d297be8754c1a9c1e93166f4c537e', experiment_name="backtest_analysis")
    # recorder = R.get_recorder(recorder_id='d77a0b8331d0489391d458ada57d3099', experiment_name="backtest_analysis")
    # recorder = R.get_recorder(recorder_id='3e18a3a5d7f541d8aeb70bdb6e82e13c', experiment_name="backtest_analysis")
    # recorder = R.get_recorder(recorder_id='b8a84722f00945eca28be495a4f180db', experiment_name="backtest_analysis")
    recorder = R.get_recorder(recorder_id='c2fe704782cb49dca0f7601c93bcf928', experiment_name="backtest_analysis")
    print(recorder)
    pred_df = recorder.load_object("pred.pkl")
    report_normal_df = recorder.load_object("portfolio_analysis/report_normal_1day.pkl")
    positions = recorder.load_object("portfolio_analysis/positions_normal_1day.pkl")
    analysis_df = recorder.load_object("portfolio_analysis/port_analysis_1day.pkl")
    indicator_normal = recorder.load_object("portfolio_analysis/indicators_normal_1day.pkl")
    indicator_analysis = recorder.load_object("portfolio_analysis/indicator_analysis_1day.pkl")
    indicator_normal_obj = recorder.load_object("portfolio_analysis/indicators_normal_1day_obj.pkl")
    import extract_trades as et
    et.debug_strategy_structure(indicator_normal_obj)
    generate_trade_indicators_dataframe = indicator_normal_obj.generate_trade_indicators_dataframe()
    get_trade_indicator = indicator_normal_obj.get_trade_indicator()
    order_indicator_cls = indicator_normal_obj.order_indicator_cls()
    record = indicator_normal_obj.record(trade_start_time='2025-10-01')
    print(f"generate_trade_indicators_dataframe:{generate_trade_indicators_dataframe}")
    print(f"get_trade_indicator:{get_trade_indicator}")
    print(f"order_indicator_cls:{order_indicator_cls}")
    print(f"record:{record}")
    et.debug_strategy_structure(recorder)
    print(f"get_local_dir:{recorder.get_local_dir()}")
    print(f"experiment_id:{recorder.experiment_id}")

    dataset = get_datatset()
    '''strategy_obj = TopkDropoutStrategy(
        model=model,
        dataset=dataset,
        topk=50,  # 持仓股票数量
        n_drop=5  # 每日换仓数量
    )
    '''

    # 提取交易信号
    from extract_trades2 import CompleteTradeAnalysis
    # 2. 创建分析器
    analyzer = CompleteTradeAnalysis(
        model=model,
        dataset=dataset,
        topk=50,
        n_drop=5,
        init_cash=100000000,
        benchmark=benchmark,
        output_dir="dat"
    )

    # 3. 运行完整分析
    analyzer.run_complete_analysis(
        start_date="2025-12-01",
        end_date="2025-12-30"
    )


    '''from qlib.contrib.data.handler import Alpha158
    data_handler_config = {
        "start_time": "2025-01-01",
        "end_time": "2025-12-31",
        "fit_start_time": "2025-01-01",
        "fit_end_time": "2025-09-30",
        "instruments": 'csi500',
    }

    h = Alpha158(**data_handler_config)

    # 获取因子名称
    f_cols = h.get_cols()
    print(len(f_cols))
    print(f_cols)
    log_message(f"因子数量：{len(f_cols)}","dat\\f_col.txt")
    log_message(str(f_cols),"dat\\f_col.txt")
    '''

    feature_importance = model.get_feature_importance(importance_type="gain")
    print(feature_importance.head(10))  # 打印Top 10重要特征
    print(feature_importance.tail(10))  # 打印Top 10重要特征
    # print(importance_df)

    # 导入分析函数
    # from mytest_feature import simple_importance_analysis
    from mytest_feature_new import run_complete_analysis
    from mytest_feature_new_1 import complete_feature_analysis_with_categories

    # 运行分析
    # importance_df = simple_importance_analysis(model)
    if "158" in handler_name:
        feature_names = feature_158
    elif "360" in handler_name:
        feature_names = feature_360
    else:
        print(f"unknown handler name: {handler_name}")
        return

    run_complete_analysis(model, feature_names)
    complete_feature_analysis_with_categories(model, feature_names)

    plot_backtest_with_matplotlib(report_normal_df, start_date='2025-10-01', end_date='2026-01-01')
    plot_risk_analysis_with_matplotlib(analysis_df=analysis_df, report_df=report_normal_df, start_date='2025-10-01',
                                       end_date='2026-01-01')
    # plot_simple_turnover_alpha_analysis(report_normal_df, cost_rate=0.0015)
    plot_strategy_turnover_and_alpha_analysis(
        report_df=report_normal_df,
        positions_df=positions,  # 持仓数据（可选）
        start_date='2025-10-01',
        end_date='2026-01-01',
        cost_rate=0.0015,  # 0.15%单边成本
        cost_type='both'  # 双边成本
    )
    # analysis model
    label_df = dataset.prepare("test", col_set="label")
    label_df.columns = ["label"]
    # score IC
    pred_label = pd.concat([label_df, pred_df], axis=1, sort=True).reindex(label_df.index)
    plot_ic_analysis_with_matplotlib(pred_label=pred_label, start_date='2025-10-01', end_date='2026-01-01', freq='D')
    #  绘制IC衰减分析（预测时效性分析）
    plot_ic_decay_analysis(pred_label=pred_label)
    plot_model_performance_with_matplotlib(pred_label=pred_label, start_date='2025-10-01', end_date='2026-01-01')

    # analysis_position.score_ic_graph(pred_label)
    # model performance
    # analysis_model.model_performance_graph(pred_label)

    label_df = dataset.prepare("test", col_set="label")
    label_df.columns = ["label"]
    pred_label = pd.concat([label_df, pred_df], axis=1, sort=True).reindex(label_df.index)
    plot_ic_analysis_with_matplotlib(pred_label=pred_label, start_date='2025-08-01', end_date='2025-12-31')

    # analysis_position.report_graph(report_normal_df)
    # analysis_position.risk_analysis_graph(analysis_df, report_normal_df)

    '''label_df = dataset.prepare("test", col_set="label")
    label_df.columns = ["label"]
    pred_label = pd.concat([label_df, pred_df], axis=1, sort=True).reindex(label_df.index)
    analysis_position.score_ic_graph(pred_label)

    print(pred_df)
    print(report_normal_df)
    print(positions)
    print(analysis_df)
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