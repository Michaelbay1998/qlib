#!/usr/bin/env python3
"""
MyAlpha158_101 — Alpha158 + Alpha101 联合因子库

将 158 个 Alpha158 因子和 82 个 MyAlpha101 因子合并为一个统一的因子库，
共 240 个特征。完全模仿 qlib Alpha158 架构（同一 QlibDataLoader 一次加载）。

特点：
- 因子表达式由 qlib 表达式引擎统一向量化计算
- 走标准 infer_processors → learn_processors 管道
- 支持 pred_days 配置预测周期
- 自动避免列名冲突（Alpha158 用原名，Alpha101 全部带 ALPHA 前缀）

用法（直接在程序中）:
    from todo.src.handlers.my_alpha158_101 import MyAlpha158_101
    # 或经根目录 SHIM: from todo.my_alpha158_101 import MyAlpha158_101（向后兼容）

    handler = MyAlpha158_101(
        instruments="csi500",
        start_time="2015-01-01",
        end_time="2025-12-31",
        pred_days=5,
    )
    features = handler.fetch(col_set="feature")  # 240 列

用法（model_config.yaml 的 factor_libraries 段）:
    factor_libraries:
      Alpha158_101:
        handler_class: MyAlpha158_101
        handler_module: todo.src.handlers.my_alpha158_101
        n_features: 240
        ...
"""

from typing import Tuple, List, Optional

from qlib.contrib.data.loader import Alpha158DL
from qlib.contrib.data.handler import check_transform_proc, _DEFAULT_LEARN_PROCESSORS
from qlib.data.dataset.handler import DataHandlerLP

from .my_alpha101 import Alpha101DL


class MyAlpha158_101(DataHandlerLP):
    """
    Alpha158 + Alpha101 联合 DataHandler（240 个因子）。

    设计原则：
    - 一次 QlibDataLoader 调用同时加载 158+82 = 240 个因子
    - 表达式引擎在底层并行计算，相比分两次加载效率更高
    - 处理器管道与 Alpha158 完全一致
    """

    def __init__(
        self,
        instruments="csi500",
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        freq: str = "day",
        infer_processors: Optional[List] = None,
        learn_processors: Optional[List] = None,
        fit_start_time: Optional[str] = None,
        fit_end_time: Optional[str] = None,
        process_type: str = DataHandlerLP.PTYPE_A,
        filter_pipe=None,
        inst_processors=None,
        pred_days: int = 1,
        **kwargs,
    ):
        # 默认 processor：清理 inf/NaN（Alpha101 部分因子可能产生极端值）
        if infer_processors is None:
            infer_processors = [
                {"class": "ProcessInf", "kwargs": {}},
                {"class": "Fillna", "kwargs": {}},
            ]
        if learn_processors is None:
            learn_processors = _DEFAULT_LEARN_PROCESSORS

        infer_processors = check_transform_proc(infer_processors, fit_start_time, fit_end_time)
        learn_processors = check_transform_proc(learn_processors, fit_start_time, fit_end_time)

        self.pred_days = pred_days

        data_loader = {
            "class": "QlibDataLoader",
            "kwargs": {
                "config": {
                    "feature": self.get_feature_config(),
                    "label": kwargs.pop("label", self.get_label_config()),
                },
                "filter_pipe": filter_pipe,
                "freq": freq,
                "inst_processors": inst_processors,
            },
        }

        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            data_loader=data_loader,
            infer_processors=infer_processors,
            learn_processors=learn_processors,
            process_type=process_type,
            **kwargs,
        )

    def get_feature_config(self) -> Tuple[List[str], List[str]]:
        """合并 Alpha158 和 Alpha101 的表达式与名称列表"""
        # Alpha158: 158 个手工技术指标
        f158, n158 = Alpha158DL.get_feature_config()
        # Alpha101: 82 个 WorldQuant 异象信号
        f101, n101 = Alpha101DL.get_feature_config()

        # 拼接（Alpha158 在前，Alpha101 在后；列名各自命名空间不会冲突）
        return list(f158) + list(f101), list(n158) + list(n101)

    def get_label_config(self) -> Tuple[List[str], List[str]]:
        """根据 pred_days 生成 label 表达式"""
        n = self.pred_days
        return [f"Ref($close, -{n + 1})/Ref($close, -1) - 1"], ["LABEL0"]


if __name__ == "__main__":
    # 简单 smoke test
    import qlib
    from qlib.constant import REG_CN

    qlib.init(provider_uri="qlib/qlib_data/cn_data", region=REG_CN)

    handler = MyAlpha158_101(
        instruments=["SH600000", "SH600519", "SZ000858"],
        start_time="2025-01-01",
        end_time="2025-03-31",
        pred_days=5,
    )
    df = handler.fetch(col_set="feature")
    print(f"Shape: {df.shape}")
    print(f"Expected: 240 features (158 + 82)")
    print(f"First 5 cols: {list(df.columns[:5])}")
    print(f"Last 5 cols: {list(df.columns[-5:])}")
    print("OK!")
