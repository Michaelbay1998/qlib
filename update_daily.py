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

    # print(f"模型信息已保存到: {info_file}")
    # print(f"模型位置: {model_info['artifact_uri']}")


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
    # from qlib.workflow.record_temp import SigAnaRecord, PortAnaRecord
    from qlib.workflow.record_temp import SignalRecord, PortAnaRecord
    from qlib.utils import flatten_dict
    from qlib.workflow.record_temp import SigAnaRecord
    from qlib.contrib.report import analysis_position
    # from qlib.contrib.evaluate import backtest as backtest_func

    # 初始化数据环境
    # 获取项目根目录
    qlib_path = "qlib\qlib_data\cn_stock"
    #qlib_path = "qlib\qlib_data\cn_data"
    project_root = Path(__file__).parent
    #provider_uri = project_root / "qlib\qlib_data\cn_data"
    provider_uri = project_root / qlib_path
    csv_stock = project_root / "csv_stock"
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
    #stk_code = 'SH600030'
    '''stk_code = 'SZ300059'
    feat_df = D.features(instruments=[stk_code],  # instruments,
                         fields=['$close','$high','$low','$open','$adjclose','$factor','$volume','$amount','$vwap','$change'],
                         start_time='2000-10-01',
                         end_time='2026-06-20',
                         freq='day')
    print(f'{stk_code}历史行情：')
    print(feat_df.head())
    print(feat_df.tail())
    feat_df.to_csv(f"{csv_stock}\\{stk_code}.csv", index=True, encoding='utf_8')
    '''
    #stk_code = 'SH600030'
    #stk_code = 'SZ300476'
    stk_code = 'SH600183'
    feat_df = D.features(instruments=[stk_code],  # instruments,
                         fields=['$close','$high','$low','$open','$adjclose','$factor','$volume','$amount','$vwap','$change'],
                         start_time='2000-10-01',
                         end_time='2026-06-20',
                         freq='day')
    print(f'{stk_code}历史行情：')
    print(feat_df.head())
    print(feat_df.tail())
    feat_df.to_csv(f"{csv_stock}\\{stk_code}.csv", index=True, encoding='utf_8')
    '''
    from scripts.dump_bin import DumpDataUpdate,DumpDataFix,DumpDataAll
    # 三种模式：DumpDataAll，就是完全重建，这个很好理解，相当于把原来的抹掉。DumpDataUpdate，其实是追加（日期必须在之后）（已存在的date数据不修改），DumpDataFix就是修改（不存在的date不追加）。
    # update和fix模式互补。 一般历史数据一次性创建出来，然后连续往后的日期update（追加）即可。
    # csv文件必须每只股票单独存放，命名规则：SH600030.CSV 重要！！！
    #provider_uri = project_root / "qlib\qlib_data\cn_data"
    csv_stock = project_root / "csv_stock\\"
    dump = DumpDataUpdate(
    #dump = DumpDataFix(
    #dump = DumpDataAll(
        data_path="csv_stock\\",
        #qlib_dir="qlib\\qlib_data\\cn_data",#"/path/to/your/qlib_data_folder",  # Qlib数据目录
        qlib_dir=qlib_path,
        file_suffix=".csv",
        freq="day",
        include_fields=["close","high","low","open","adjclose","factor","volume","amount","vwap", "change"],
        symbol_field_name="symbol",
        date_field_name="date"
    )
    dump.dump()
    '''



#python scripts\dump_bin.py dump_update --data_path csv_stock\ --qlib_dir qlib\qlib_data\cn_data --include_fields close,high,low,open,adjclose,factor,volume,amount,vwap,change --symbol_field_name symbol --date_field_name date


if __name__ == '__main__':
    # multiprocessing.freeze_support()  # 在Windows上使用多进程时需要
    try:
        mp.set_start_method('spawn', force=True)  # Windows标准方式
    except RuntimeError:
        pass
    # 限制总进程数，最严格防护
    os.environ["LOKY_MAX_CPU_COUNT"] = "2"
    os.environ["JOBLIB_NUM_CPU"] = "2"

    main()