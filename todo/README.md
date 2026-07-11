# 多模型量化基准测试（矩阵流水线）

基于 Qlib 平台的股票多模型 × 多因子库量化基准测试系统。一次运行即可跑完 **15 个模型 × 2 个因子库 = 30 组**训练/回测，自动对比预测能力与回测收益。

## 项目概述

### 核心思路

```
股票池(418只, 从 SQLite 读取)
   → Qlib Alpha158 / Alpha158_101 因子计算
   → 15 个 ML 模型预测股票得分
   → TopkDropoutStrategy 回测
   → IC/IC衰减/准确率/因子重要性/跨组合对比
```

### 关键特性

- **矩阵运行**：`(模型 × 因子库)` 笛卡尔积，每组合独立训练/回测/缓存
- **多模型**：LightGBM、XGBoost、CatBoost、Linear、LSTM、GRU、ALSTM、SFM、MLP、DoubleEnsemble、TRA、HIST、IGMTF、TCTS、GATs
- **多因子库**：Alpha158（158 因子）、Alpha158_101（240 因子 = 158 + 82 WorldQuant Alpha101）
- **自动维度切换**：SFM/HIST/IGMTF/TCTS 的 `d_feat`、MLP 的 `input_dim` 随因子库自动注入；MLP 在 Alpha158_101 上自动注入 `RobustZScoreNorm` 防 NaN
- **断点续跑**：`.train_done` + `pred_label.csv` 缓存，中断后重跑自动跳过已完成组合
- **完整输出**：每日预测、回测报告、IC/IC衰减/准确率/因子重要性、跨组合对比图表

## 目录结构

```
todo/
├── README.md                       本文件
├── main.py                         CLI 入口：python -m todo.main
├── model_config.yaml               全局配置（模型/因子库/回测参数）
├── 模型综合分析报告.md              综合分析报告（手写 + 数据刷新）
│
├── my_alpha.py                     SHIM → src/handlers/my_alpha（向后兼容）
├── my_alpha101.py                  SHIM → src/handlers/my_alpha101
├── my_alpha158_101.py              SHIM → src/handlers/my_alpha158_101
│
├── src/                            源码
│   ├── __init__.py
│   ├── config_loader.py            YAML → dataclass；factor_libraries；build_handler_config
│   ├── pipeline.py                 Pipeline：prepare + run 矩阵循环
│   ├── model_runner.py             run_single_model + apply_factor_lib_overrides（矩阵切换核心）
│   ├── factor_engine.py            Qlib 初始化 + 数据集构建 + 训练/预测
│   ├── analyzer.py                 IC/IC衰减/准确率/因子重要性/回测统计/对比/可视化
│   ├── hist_prep.py                HIST 预处理（stock2concept / stock_index）
│   ├── utils.py                    股票池读取/GPU检测/目录/FEATURE_158
│   └── handlers/                   Alpha 因子库 DataHandler 实现
│       ├── __init__.py
│       ├── my_alpha.py             MyAlpha158（158 因子）
│       ├── my_alpha101.py          MyAlpha101（82 WorldQuant 因子）+ Alpha101DL
│       └── my_alpha158_101.py      MyAlpha158_101（240 因子 = 158 + 82）
│
├── cache/                          中间结果缓存
│   ├── {model}_{factor}_pred{N}d/  每组合缓存（pred_label/report/ic/factor_importance/...）
│   ├── comparison/                 跨组合对比（model_comparison.csv 等）
│   └── hist/                       HIST 预处理 npy
├── mlruns/                         MLflow 跟踪
└── docs/                           因子库说明文档
    ├── Alpha158因子说明.md
    ├── Alpha101因子说明.md
    ├── Alpha360因子说明.md
    ├── Alpha158因子计算处理链路.md
    ├── 联合因子库使用指南.md
    └── FIXED_REPORT.md
```

> 根目录的 `my_alpha*.py` 是 **SHIM**，仅 `from todo.src.handlers.* import *`。
> 保留它们是因为 `my_work/config/config.yaml`（本目录之外）仍引用 `todo.my_alpha` / `todo.my_alpha158_101`。
> 删掉 SHIM 会破坏 my_work。

## 数据流

```
数据源: qlib/qlib_data/cn_data (Qlib 二进制) + C:/sqlite/qlib.db (股票池)
股票池: 从 global.instruments_db + instruments_table 读取（418 只）
处理器: MyAlpha158 / MyAlpha158_101 (src/handlers/)
模型:   15 个 qlib 模型
回测:   qlib.contrib.evaluate.backtest_daily + TopkDropoutStrategy

每组合 (model, factor_lib) 输出:
  cache/{model}_{factor}_pred{N}d/
    ├── pred_label.csv          预测得分 (datetime, instrument, label, score)
    ├── report_normal_df.csv    每日回测收益
    ├── positions.json          每日持仓
    ├── ic_analysis.json        IC/ICIR/Rank_IC 统计
    ├── ic_decay.json/.png      IC 衰减曲线
    ├── accuracy_analysis.json  分位数准确率
    ├── factor_importance.csv/.png  因子重要性
    └── cumulative_return.png   累计收益走势
```

## 配置说明

### model_config.yaml 关键段

```yaml
global:
  instruments_db: "c:/sqlite/qlib.db"           # 股票池数据库
  instruments_table: "全部自选评分已选持仓股票"    # 股票池表名
  use_gpu: true                                  # GPU 加速
  cache_dir: "cache"                             # 缓存目录（相对 todo/）

# 因子库（矩阵维度之一）—— 每条目带 handler 指针 + 维度元数据
factor_libraries:
  Alpha158:     { handler_class: MyAlpha158, handler_module: todo.src.handlers.my_alpha,
                  n_features: 158, d_feat: 158, mlp_input_dim: 157, extra_infer_processors: [] }
  Alpha158_101: { handler_class: MyAlpha158_101, handler_module: todo.src.handlers.my_alpha158_101,
                  n_features: 240, d_feat: 240, mlp_input_dim: 239,
                  extra_infer_processors: [{class: RobustZScoreNorm, kwargs: {fields_group: feature, clip_outlier: true}}] }

# 模型控制（矩阵维度之二）—— factors 指定该模型跑哪些因子库
model_controls:
  lightgbm: { enabled: true, force_retrain: false, pred_days: 5, factors: ["Alpha158", "Alpha158_101"] }
  # ... 其余模型同结构
  adarnn:   { enabled: false }    # 不在 15 模型之列

common_data:
  handler_kwargs: { start_time: "2015-01-01", end_time: "2026-6-18" }
  segments:
    train: ["2015-01-01", "2024-06-29"]
    valid: ["2024-06-30", "2025-06-30"]
    test:  ["2025-07-01", "2026-06-18"]

common_backtest:
  start_time: "2025-07-01"
  end_time: "2026-06-18"
  account: 1000000
  topk: 50
  n_drop: 5
  exchange_kwargs: { open_cost: 0.0005, close_cost: 0.0015, min_cost: 5, ... }
```

### 矩阵维度自动切换（apply_factor_lib_overrides）

不同模型对因子库的维度适配方式不同，由 `src/model_runner.py::apply_factor_lib_overrides` 自动处理：

| 模型类型 | 模型 | 切换方式 |
|---|---|---|
| 树/线性 | LightGBM/XGBoost/CatBoost/Linear/DoubleEnsemble | 自适应，无需改 |
| TS (FilterCol 20列) | LSTM/GRU/ALSTM/GATs/TRA | `d_feat=20` 固定，两库都用 Alpha158 的 20 列 |
| d_feat 模型 | SFM/HIST/IGMTF/TCTS | `d_feat` = 158 / 240 |
| MLP | DNNModelPytorch | `pt_model_kwargs.input_dim` = 157 / 239；Alpha158_101 自动加 `RobustZScoreNorm` |

### pred_days 的含义

- 模型训练：`label = Ref($close, -(pred_days+1)) / Ref($close, -1) - 1`（T+1 到 T+1+pred_days 的累计收益）
- handler 通过 `pred_days` kwarg 接收，由 `model_controls.<model>.pred_days` 注入

## 运行方式

```bash
cd D:/pythonsrc/qlib
python -m todo.main
```

- 运行顺序：树/线性 → 快 DL → 慢 DL（TRA/GATs/HIST/IGMTF/TCTS 放最后），中断时重要对比已完成
- 全部 30 组在 RTX 4080 上约 8-12 小时；缓存机制可断点续跑
- 日志：前台直接输出；后台运行可重定向到 `todo/cache/run_full.log`

## 输出文件

### 跨组合对比 (`cache/comparison/`)

| 文件 | 内容 |
|------|------|
| `model_comparison.csv` | 全组合指标表（模型/因子库/IC/ICIR/准确率/年化/夏普/回撤/总收益） |
| `all_results.json` | 全组合详细结果（含 ic_decay/accuracy/factor_importance） |
| `factor_consensus.csv` | 跨组合因子共识（avg/std/cv/共识模型数） |
| `factor_top10_by_model.csv` | 各组合 Top10 因子 |
| `model_comparison_panel.png` | 综合性能面板（ICIR/Sharpe/准确率/收益-回撤散点） |
| `all_models_cumulative_return.png` | 全组合累计收益曲线对比 |

### 单组合缓存 (`cache/{model}_{factor}_pred{N}d/`)

见上文"数据流"。

## 关键设计决策

### 矩阵单跑
`Pipeline.run` 双循环 `for model in models: for factor in ctrl.factors`，每组合 `try/except` 隔离失败——一个模型崩溃不影响其他组合。

### 缓存目录命名
`{model}_{factor}_pred{N}d/`（如 `lightgbm_Alpha158_101_pred5d`），`factor_key` 取自 `factor_libraries` 的 dict key，天然区分 Alpha158 / Alpha158_101。

### HIST 预处理池尺寸守卫
`prepare_hist_files` 加载旧 `stock_index.npy` 校验股票数；若股票池变化则自动重建，避免维度错位。

### 向后兼容 SHIM
`todo.my_alpha*` 三个 SHIM 保持外部（如 my_work）的导入路径不变。

## 依赖

- qlib（含 cn_data 二进制数据）
- lightgbm, xgboost, catboost
- torch（GPU 可选，深度学习模型需要）
- pandas, numpy, pyyaml, matplotlib
- sqlite3（Python 内置，股票池读取）
