"""向后兼容 SHIM —— 真实实现已迁移至 todo.src.handlers.my_alpha。

my_work/config/config.yaml 等外部消费者仍引用 `todo.my_alpha`，本 SHIM 保持该导入路径可用。
"""
from todo.src.handlers.my_alpha import MyAlpha158, MyAlpha  # noqa: F401
