# 基金因子选基 + ML模型交易系统

基于 Qlib 平台的基金量化交易系统。通过机器学习模型预测股票收益，利用基金持仓映射将股票得分加权为基金因子，最终通过 Top-K 策略进行基金组合交易。

## 项目概述

### 核心思路

```
股票池(357只)  →  Qlib Alpha158/101 因子计算  →  ML模型预测股票得分
                                                            ↓
                                   基金持仓映射（模拟占比加权）
                                                            ↓
                                  基金因子得分  →  Top-K 选基  →  回测
```

### 关键特性

- **多模型支持**：LightGBM、XGBoost、CatBoost、DoubleEnsemble
- **多因子库**：Alpha158（158因子）、Alpha158_101（240因子 = 158 + 82 WorldQuant）
- **自定义基金回测**：cumulative NAV 定价、买入0%/卖出0.15%费率、n_drop 换仓控制
- **完整输出**：每日每基金得分排名、交易明细、预测标签
- **结果持久化**：CSV缓存 + SQLite数据库三重表导出

## 目录结构

```
my_work/
├── config/
│   └── config.yaml              # 全局配置（模型、因子库、回测参数）
├── src/
│   ├── __init__.py
│   ├── config_loader.py         # YAML配置加载 + 数据类
│   ├── db_reader.py             # SQLite数据读取（股票池/基金/持仓/净值）
│   ├── factor_engine.py         # Qlib初始化 + Alpha因子 + 模型训练预测
│   ├── fund_mapper.py           # 股票score→基金因子 + 基金预测标签
│   ├── fund_backtest.py         # 基金自定义回测引擎
│   ├── model_runner.py          # 单(模型,因子库)完整流水线
│   ├── analyzer.py              # IC/准确率/因子重要性 + 可视化
│   ├── sqlite_export.py         # 回测结果→SQLite导出
│   └── pipeline.py              # 多模型×多因子库编排
├── main.py                      # CLI入口
├── cache/                       # 模型缓存 + 中间结果（CSV/JSON/PNG）
├── output/                      # 对比报告
└── README.md
```

## 数据流

### 阶段一：股票因子计算

```
数据源: qlib/qlib_data/cn_data (Qlib二进制)
处理器: MyAlpha158 或 MyAlpha158_101 (todo/my_alpha.py, todo/my_alpha158_101.py)
模型:   LGBModel / XGBModel / CatBoostModel / DEnsembleModel

输入:  instruments = 股票自选已选 (357只)
输出:  stock_pred_label.csv
       - 索引: (datetime, instrument)
       - 列:   label (实际T+1→T+1+N收益), score (模型预测得分)
```

### 阶段二：基金因子映射

```
数据源: 全部自选评分已选持仓股票 (模拟占比字段)
逻辑:   基金因子 = Σ(持仓股票score × 模拟占比/100)
缺失处理:
  - 全部持仓不在股票池 → 排除该基金
  - 部分持仓不在 → 用该基金其他在池股票score均值替代

输出:   fund_pred_label.csv
        - 索引: (datetime, fund_code)
        - 列:   score (基金因子得分), label (accum_nav实际收益)
```

### 阶段三：基金回测

```
策略:   Top-K 选基 + n_drop 换仓限制
定价:   accum_nav (累计净值)
费率:   买入 0% / 卖出 0.15%
调仓:   每日，等权重

输出:   fund_report.csv         (每日收益汇总)
       fund_daily_scores.csv    (每基金每日得分/排名/状态)
       daily_trades.csv         (每日买卖/持仓明细)
```

## 配置说明

### config.yaml 关键参数

```yaml
# 数据库表名（可按需修改）
database:
  tables:
    stock_pool: "股票自选已选"                   # 股票池（计算因子的标的）
    fund_list: "全部自选评分已选"                # 基金列表（买卖标的，含成立日）
    fund_holdings: "全部自选评分已选持仓股票"     # 基金→持仓股票映射（含模拟占比）
    fund_nav: "基金分析指标"                     # 基金净值历史（accum_nav, nav_date）

# 因子库定义
factor_libraries:
  Alpha158:       { handler_class: MyAlpha158,     handler_module: todo.my_alpha }
  Alpha158_101:   { handler_class: MyAlpha158_101, handler_module: todo.my_alpha158_101 }

# 模型控制（每个模型可指定使用的因子库列表）
model_controls:
  lightgbm:
    enabled: true
    pred_days: 5           # 预测周期（交易日）
    factors: ["Alpha158", "Alpha158_101"]  # 使用的因子库

# 回测参数
fund_backtest:
  start_time: "2025-07-01"
  end_time: "2026-06-10"
  account: 1000000          # 初始资金
  topk: 40                  # 持仓基金数量
  n_drop: 4                 # 每日最多换仓数量
  commission:
    open_cost: 0.0          # 买入费率
    close_cost: 0.0015      # 卖出费率 0.15%

# 数据分段
common_data:
  segments:
    train: ["2018-01-01", "2024-06-30"]
    valid: ["2024-07-01", "2025-06-30"]
    test:  ["2025-07-01", "2026-06-10"]
```

## 运行方式

```bash
cd D:/pythonsrc/qlib
python -m my_work.main
```

所有配置在 `my_work/config/config.yaml` 中修改，无需改动代码。

## 输出文件

### 每模型缓存目录 (`cache/{model}_{factor}_pred{N}d/`)

| 文件 | 内容 | 格式 |
|------|------|------|
| `stock_pred_label.csv` | 股票预测得分 (datetime, instrument, label, score) | CSV |
| `fund_pred_label.csv` | 基金预测标签 (datetime, fund_code, score, label) | CSV |
| `fund_report.csv` | 每日回测收益 (date, return, cost, turnover, portfolio_value) | CSV |
| `fund_daily_scores.csv` | 每基金每日得分/排名/状态 (date, fund_code, fund_name, factor_score, rank, selected, status) | CSV |
| `daily_trades.csv` | 每日交易明细 (date, action, fund_code, nav, fund_return, reason) | CSV |
| `fund_positions.json` | 每日持仓基金列表 | JSON |
| `ic_analysis.json` | IC/ICIR 统计 | JSON |
| `accuracy_analysis.json` | 分位数准确率统计 | JSON |
| `factor_importance.csv` | 因子重要性排名 | CSV |
| `cumulative_return.png` | 累计收益走势图 | PNG |
| `factor_importance.png` | 因子重要性柱状图 | PNG |

### fund_daily_scores.csv 字段说明

| 字段 | 说明 | 示例 |
|------|------|------|
| date | 交易日 | 2025-07-01 |
| fund_code | 基金代码 | 001407.OF |
| fund_name | 基金名称 | 景顺长城稳健回报混合C |
| factor_score | 基金因子得分（越高越看好） | 0.012345 |
| rank | 当日排名（1=最佳） | 15 |
| selected | 是否被选中持仓（1/0） | 1 |
| status | 交易状态 | buy / sell / hold / none |

### daily_trades.csv 字段说明

| 字段 | 说明 | 示例 |
|------|------|------|
| date | 交易日 | 2025-07-02 |
| action | 操作类型 | 买入 / 卖出 / 持仓 |
| fund_code | 基金代码 | 016664.OF |
| fund_name | 基金名称 | 天弘全球高端制造(QDII)A |
| nav | 当日净值 | 1.3050 |
| fund_return | 该基金当日收益率 | 0.0096 |
| commission_pct | 佣金费率(%) | 0.15 |
| rank_before | 调仓前排名 | 42 |
| reason | 操作原因 | 排名42跌出Top40 |

## SQLite 数据库导出

回测结果自动写入 `C:\sqlite\qlib.db` 的三张表：

| 表名 | 内容 | 关键区分字段 |
|------|------|-------------|
| `fund_report` | 每日收益汇总 | model_name, factor_library |
| `fund_daily_scores` | 每基金每日得分 | model_name, factor_library |
| `daily_trades` | 每日交易明细 | model_name, factor_library |

查询示例：
```sql
-- 对比 LightGBM 在 Alpha158 vs Alpha158_101 下的收益
SELECT model_name, factor_library,
       (1 + SUM(return)) - 1 as total_return
FROM fund_report
GROUP BY model_name, factor_library;

-- 查看某天所有模型的持仓
SELECT date, model_name, fund_code, fund_name, rank, status
FROM fund_daily_scores
WHERE date = '2025-07-15' AND selected = 1;
```

## 关键设计决策

### 基金成立日过滤
基金只有在成立日之后才能进入选股池。从 `全部自选评分已选` 表的 `成立日` 字段读取。

### 持仓缺失处理
- 基金全部持仓股票均不在 `股票自选已选` 中 → 该基金**排除**
- 基金部分持仓不在池中 → 缺失股票因子 = **该基金其他在池股票因子平均值**

### n_drop 换仓控制
每日最多替换 n_drop 只基金：
1. 按因子得分降序排列所有基金
2. 保留昨日持仓中仍在今日 Top-K 的基金
3. 卖出排名最低的 n_drop 只（优先卖出不在 Top-K 的）
4. 买入不在持仓中的最高得分基金（数量 = 卖出数量）

### predict_days 的含义
- 模型训练：label = stock T+pred_days 收益
- 基金因子：score 由股票模型预测值加权得出
- 基金回测：每日调仓，收益由 accum_nav 日变化计算
- IC 评估：基金 score vs 基金 accum_nav 在 T+pred_days 的实际收益

## 依赖

- qlib (含 cn_data 二进制数据)
- lightgbm, xgboost, catboost
- pandas, numpy, pyyaml
- matplotlib (可视化)
- SQLite3 (Python内置)
