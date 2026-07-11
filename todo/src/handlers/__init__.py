"""Alpha 因子库 DataHandler 实现包。

不变式：所有多因子 handler（如 MyAlpha158_101）必须保留 Alpha158 原列名（不加前缀），
否则 TSDatasetH/MTSDatasetH 的 FilterCol col_list（20 个 Alpha158 列名）将无法解析。
Alpha101 列统一带 ALPHA 前缀以避免命名冲突。
"""
from .my_alpha import MyAlpha158, MyAlpha
from .my_alpha101 import MyAlpha101, Alpha101DL
from .my_alpha158_101 import MyAlpha158_101

__all__ = [
    "MyAlpha158",
    "MyAlpha",
    "MyAlpha101",
    "Alpha101DL",
    "MyAlpha158_101",
]
