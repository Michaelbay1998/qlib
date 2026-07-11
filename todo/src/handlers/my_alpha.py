#!/usr/bin/env python3
"""
MyAlpha158 — 可配置预测周期的 Alpha158 子类（原 MyAlpha 重命名）

继承自 qlib.contrib.data.handler.Alpha158，支持通过 pred_days 参数控制收益率
标签的计算周期。这是 Alpha158 因子库（158 个手工技术指标）的可配置封装。

label 表达式:
  Ref($close, -(pred_days+1)) / Ref($close, -1) - 1
  = 从 T+1 到 T+1+pred_days 的累计收益率

  默认 pred_days=1（与原 Alpha158 行为完全一致）:
  Ref($close, -2) / Ref($close, -1) - 1
  = T+1 → T+2 的日收益率

兼容性：保留 `MyAlpha = MyAlpha158` 别名，旧代码无需修改。
"""

from qlib.contrib.data.handler import Alpha158


class MyAlpha158(Alpha158):
    """
    可配置预测周期间隔的 Alpha158 数据处理器（158 个 qlib 手工技术指标）。

    Parameters
    ----------
    pred_days : int
        预测的交易日间隔 N，标签为 T+1 到 T+1+N 的累计收益率。
        默认 1，即原始的 T+1→T+2 日收益率。

    扩展指南
    --------
    要添加自定义因子，有两种方式：
    1. 重写 get_label_config() — 修改 label 计算表达式
    2. 重写 get_feature_config() — 添加/修改特征计算表达式

    示例（添加自定义因子）:

        class MyAlpha158V2(MyAlpha158):
            def get_feature_config(self):
                conf = super().get_feature_config()
                # 添加自定义滚动特征
                conf["custom"] = {
                    "windows": [5, 10, 20],
                    "feature": ["custom_factor_1", "custom_factor_2"],
                }
                return conf
    """

    def __init__(self, pred_days: int = 1, **kwargs):
        """
        Parameters
        ----------
        pred_days : int, default 1
            预测周期（交易日间隔 N），label 为 T+1→T+1+N 收益率
        **kwargs :
            其他参数全部透传给 Alpha158.__init__
        """
        self.pred_days = pred_days
        super().__init__(**kwargs)

    def get_label_config(self):
        """
        根据 pred_days 生成 label 表达式。

        pred_days=1 (默认):
          Ref($close, -2) / Ref($close, -1) - 1
          → (T+2日收盘 / T+1日收盘) - 1

        pred_days=N (N>=1):
          Ref($close, -(N+1)) / Ref($close, -1) - 1
          → (T+N+1日收盘 / T+1日收盘) - 1
        """
        n = self.pred_days
        return [f"Ref($close, -{n + 1})/Ref($close, -1) - 1"], ["LABEL0"]


# ─────────────────────────────────────────────────────────────
# 向后兼容别名 — 旧代码 `from todo.my_alpha import MyAlpha` 仍可用
# ─────────────────────────────────────────────────────────────
MyAlpha = MyAlpha158
