# Alpha158 因子值计算：完整数学处理链路

> 本文档详细追踪 Alpha158 因子从原始行情数据到最终模型输入所经历的每一层数学处理。
> 源码溯源：`qlib/contrib/data/loader.py` + `qlib/data/dataset/processor.py` + `qlib/contrib/data/handler.py`

---

## 一、总体处理架构

```
原始行情数据 (OHLCV)
       │
       ▼
┌──────────────────────────────────────┐
│  Step 1: 表达式引擎计算 (QlibDataLoader) │  ← 158个因子公式 + 1个标签公式
│  输入: $open, $high, $low, $close, $vwap, $volume  │
│  输出: MultiIndex DataFrame (datetime × instrument) │
└──────────────────────────────────────┘
       │  columns: [feature(...158个...), label(LABEL0)]
       ▼
┌──────────────────────────────────────┐
│  Step 2: infer_processors (推断处理)    │  ← 同时作用于 _infer 和 _learn
│  Ｑ诎�Alpha158: 默认为空列表 []           │
│  典型配置: RobustZScoreNorm + Fillna   │
└──────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  Step 3: learn_processors (学习处理)    │  ← 仅作用于 _learn（训练数据）
│  默认: DropnaLabel + CSZScoreNorm     │
│  典型配置: + CSRankNorm(对label)       │
└──────────────────────────────────────┘
       │
       ▼
  最终特征矩阵 → 输入模型
```

---

## 二、Step 1：表达式引擎计算（QlibDataLoader）

### 2.1 原始数据读取

从 Qlib 数据后端（本地 bin 文件或客户端服务）读取每只股票每日的 OHLCV 行情数据：

| 原始字段 | 含义 |
|----------|------|
| `$open` | 开盘价 |
| `$high` | 最高价 |
| `$low` | 最低价 |
| `$close` | 收盘价 |
| `$vwap` | 成交量加权均价 |
| `$volume` | 成交量 |

### 2.2 因子表达式计算

对每只股票每天的这6个字段，通过 Qlib 表达式引擎计算 **158个因子 + 1个标签**，共159个表达式。计算分四个类别：

#### 2.2.1 K线形态因子（9个）— 直接运算

```
表达式                                     → 因子名    数学含义
──────────────────────────────────────────────────────────────────
($close-$open)/$open                       → KMID      涨跌幅（阳线/阴线幅度）
($high-$low)/$open                         → KLEN      日内振幅比
($close-$open)/($high-$low+1e-12)          → KMID2     K线实体占比
($high-Greater($open,$close))/$open        → KUP       上影线长度
($high-Greater($open,$close))/($high-$low+1e-12) → KUP2 上影线占比
(Less($open,$close)-$low)/$open            → KLOW      下影线长度
(Less($open,$close)-$low)/($high-$low+1e-12) → KLOW2  下影线占比
(2*$close-$high-$low)/$open                → KSFT      收盘偏移
(2*$close-$high-$low)/($high-$low+1e-12)   → KSFT2     收盘偏移占比
```

**处理特点**：
- 使用 `Greater(a,b)` 和 `Less(a,b)` 取两值中的较大/较小者
- 分母加 `1e-12` 防止除零
- 所有结果以 `$open` 或 `$high-$low` 为分母，消除量纲
- **无窗口、无滑动——纯当日计算**

#### 2.2.2 当日价格比值因子（4个）— 直接运算

```
表达式                 → 因子名    数学含义
──────────────────────────────────────────
$open/$close           → OPEN0     开盘/收盘比
$high/$close           → HIGH0     最高/收盘比（上影线）
$low/$close            → LOW0      最低/收盘比（下影线）
$vwap/$close           → VWAP0     均价/收盘比（尾盘方向）
```

**处理特点**：
- `$close` 作为归一化基准
- `<1` = 该价格低于收盘价，`>1` = 高于收盘价
- 例如：HIGH0=1.05 表示最高价比收盘价高5%（有上影线）

#### 2.2.3 滚动窗口因子（145个）— 时序聚合运算

使用 Qlib 表达式引擎内置的29种滚动算子，分别在5个窗口上计算：

```
窗口大小: [5, 10, 20, 30, 60]（交易日）
```

**A. 趋势与动量类（25个）**

| 算子 | 表达式模板 | 含义 | 数学公式 |
|------|-----------|------|----------|
| **ROC** | `Ref($close, d)/$close` | 价格变化率 | `C_{t-d} / C_t` |
| **MA** | `Mean($close, d)/$close` | 简单移动均线 | `(1/d · ΣC_{t-i}) / C_t` |
| **BETA** | `Slope($close, d)/$close` | 线性趋势斜率 | 对近d日收盘价做OLS回归的斜率 / C_t |
| **RSQR** | `Rsquare($close, d)` | 趋势拟合度 | 上述OLS回归的 R²（无量纲，无需/C_t） |
| **RESI** | `Resi($close, d)/$close` | 回归残差 | 收盘价偏离回归线的最新残差 / C_t |

**B. 极值位置类（25个）**

| 算子 | 表达式模板 | 含义 | 数学公式 |
|------|-----------|------|----------|
| **MAX** | `Max($high, d)/$close` | 窗口最高价 | `max(H_{t-1},...,H_{t-d}) / C_t` |
| **MIN** | `Min($low, d)/$close` | 窗口最低价 | `min(L_{t-1},...,L_{t-d}) / C_t` |
| **QTLU** | `Quantile($close, d, 0.8)/$close` | 80%分位数 | 近d日收盘价的上20%分位 / C_t |
| **QTLD** | `Quantile($close, d, 0.2)/$close` | 20%分位数 | 近d日收盘价的下20%分位 / C_t |
| **RANK** | `Rank($close, d)` | 当前价格百分位 | C_t 在近d日收盘价中的百分位排名 |

**C. 相对位置类（5个）**

| 算子 | 表达式模板 | 含义 | 数学公式 |
|------|-----------|------|----------|
| **RSV** | `(C_t-L_d)/(H_d-L_d+1e-12)` | 未成熟随机值 | 当前收盘价在d日最高-最低范围内的相对位置。0=C_t等于最低，1=C_t等于最高 |

**D. 时间距离类（15个）**

| 算子 | 表达式模板 | 含义 | 数学公式 |
|------|-----------|------|----------|
| **IMAX** | `IdxMax($high, d)/d` | 距前高天数比 | 距离上一次出现d日最高价的天数 / d |
| **IMIN** | `IdxMin($low, d)/d` | 距前低天数比 | 距离上一次出现d日最低价的天数 / d |
| **IMXD** | `(IdxMax($high,d)-IdxMin($low,d))/d` | 高低时间差 | (最高价发生日 - 最低价发生日) / d |

**E. 价量关系类（10个）**

| 算子 | 表达式模板 | 含义 | 数学公式 |
|------|-----------|------|----------|
| **CORR** | `Corr($close, Log($volume+1), d)` | 价量相关性 | 近d日收盘价与对数成交量的 Pearson 相关系数 |
| **CORD** | `Corr($close, $volume/Ref($volume,1)-1, d)` | 价量变动相关性 | 近d日收盘价与成交量变化率的相关系数 |

**F. 涨跌计数/求和类（30个）**

| 算子 | 表达式模板 | 含义 | 数学公式 |
|------|-----------|------|----------|
| **CNTP** | `Count(Sign($close-Ref($close,1)), d)` | 上涨天数占比 | Sign(涨跌)>0的天数 / d |
| **CNTN** | `Count(-Sign($close-Ref($close,1)), d)` | 下跌天数占比 | Sign(涨跌)<0的天数 / d |
| **CNTD** | `Count(Abs($close-Ref($close,1))-0.01, d)` | 大涨跌天数 | 日涨跌幅>1%的天数 / d |
| **SUMP** | `Sum(Greater($close-Ref($close,1),0), d)/d` | 上涨幅度累计 | 近d日正收益之和归一化 |
| **SUMN** | `Sum(Greater(Ref($close,1)-$close,0), d)/d` | 下跌幅度累计 | 近d日负收益绝对值之和归一化 |
| **SUMD** | `Sum(Abs($close-Ref($close,1))-0.01, d)/d` | 大涨跌幅度累计 | 近d日涨跌幅绝对值之和归一化 |

**G. 成交量特征类（30个）**

| 算子 | 表达式模板 | 含义 | 数学公式 |
|------|-----------|------|----------|
| **VMA** | `Mean($volume, d)/($volume+1e-12)` | 量能均值比 | 近d日均量 / 当日量 |
| **VSTD** | `Std($volume, d)/($volume+1e-12)` | 量能波动比 | 近d日成交量标准差 / 当日量 |
| **WVMA** | `Std(Abs($close/Ref($close,1)-1), d)/Mean(Abs(...), d)/($volume+1e-12)` | 加权量能 | 按价格波动加权的成交量均值 |
| **VSUMP** | `Sum(Greater($volume-Ref($volume,1),0), d)/d` | 放量天数 | 量增天数占比 |
| **VSUMN** | `Sum(Greater(Ref($volume,1)-$volume,0), d)/d` | 缩量天数 | 量缩天数占比 |
| **VSUMD** | `Sum(Abs($volume-Ref($volume,1))-0.01, d)/d` | 量变幅度 | 量变幅度累计 |

**H. 价格波动类（5个）**

| 算子 | 表达式模板 | 含义 | 数学公式 |
|------|-----------|------|----------|
| **STD** | `Std($close, d)/$close` | 收盘价波动率 | 近d日收盘价标准差 / C_t |

#### 2.2.4 标签计算

```
表达式: Ref($close, -2) / Ref($close, -1) - 1
含义:   (T+2日收盘价) / (T+1日收盘价) - 1 = T+1到T+2的单日收益率
```

### 2.3 Step 1 输出格式

```
                                feature                                                            label
                                KMID     KLEN      ...  VSUMD60    OPEN0     HIGH0     LOW0      LABEL0
datetime   instrument
2020-01-02 SH600000           0.0123   0.0234     ...  0.1523     1.0032    1.0156    0.9876    0.0032
           SH600004          -0.0087   0.0189     ...  0.1102     0.9981    1.0087    0.9923    0.0042
2020-01-03 SH600000           0.0056   0.0102     ...  0.1432     1.0015    1.0123    0.9901   -0.0015
           SH600004           0.0134   0.0256     ...  0.1089     1.0056    1.0189    0.9856    0.0067
```

- **行索引**：`(datetime, instrument)` MultiIndex
- **列索引**：`(feature/标签类别, 具体因子名)` MultiIndex
- **标签列**：`LABEL0` 存储在 label 组中

---

## 三、Step 2：infer_processors（推断处理）

> 作用域：同时应用于 `_infer`（推断数据）和 `_learn`（学习数据）
> 默认值：`[]`（Alpha158 默认不做任何推断处理）
> 典型配置（各模型通过 extra_handler_kwargs 自行指定）：

### 3.1 ProcessInf — 无穷值替换

**触发条件**：当 infer_processors 中包含 `ProcessInf` 时
**源码**：`qlib/data/dataset/processor.py:161`

```python
# 对每只股票每天，将 ±inf 替换为该列的均值（排除inf值后）
for col in df.columns:
    df[col] = df[col].replace([np.inf, -np.inf], df[col][~np.isinf(df[col])].mean())
```

**数学表达**：
```
若 x_i = ±∞，则 x_i := mean({x_j | x_j ≠ ±∞, j ∈ 同一列})
```

**来源**：某些因子（如 `1e-12` 取倒数）可能产生极端值乃至无穷。
**注意**：此操作按天分组执行（`datetime_groupby_apply`），不会跨天泄漏信息。

### 3.2 RobustZScoreNorm — 稳健Z分数标准化

**触发条件**：大多数深度学习模型（MLP、LSTM、GRU等）配置此项
**源码**：`qlib/data/dataset/processor.py:262`

**Step 1 — fit（在训练时间段上计算统计量）**：
```python
# 对每个特征列，在训练时间段上计算
median = np.nanmedian(X, axis=0)             # 中位数（替代均值，抗异常值）
MAD    = np.nanmedian(|X - median|, axis=0)  # 中位数绝对偏差（替代标准差）
std    = MAD × 1.4826                        # 转换为正态分布等价的尺度参数
```

**数学表达**：
```
μ̃_j = median({x_{ij} | i ∈ 训练时间段})
MAD_j = median({|x_{ij} - μ̃_j| | i ∈ 训练时间段})  ×  1.4826
```

> **1.4826** 是使得 MAD 与标准差等价的理论常数——对于正态分布，`σ ≈ 1.4826 × MAD`。

**Step 2 — transform（应用于全部数据）**：
```python
X = (X - median) / MAD
X = np.clip(X, -3, 3)    # 截断异常值（若 clip_outlier=True）
```

**数学表达**：
```
x'_ij = (x_ij - μ̃_j) / MAD_j
x''_ij = clamp(x'_ij, -3, 3)
```

**金融含义**：
- 第 j 个特征跨所有股票被标准化为：中位数为0，"标准差"为1
- 截断到 [-3, 3] 防止极端离群值主导模型训练
- 使用中位数而非均值是因为金融数据常有厚尾（极端涨跌停）

### 3.3 ZScoreNorm — 经典Z分数标准化

**触发条件**：部分模型的 infer 配置
**源码**：`qlib/data/dataset/processor.py:228`

```python
mean = np.nanmean(X, axis=0)   # 均值
std  = np.nanstd(X, axis=0)    # 标准差
X = (X - mean) / std
```

**数学表达**：
```
x'_ij = (x_ij - μ_j) / σ_j
```

与 RobustZScoreNorm 的区别：
| 维度 | ZScoreNorm | RobustZScoreNorm |
|------|-----------|-----------------|
| 中心 | 均值 μ | 中位数 μ̃ |
| 尺度 | 标准差 σ | MAD × 1.4826 |
| 异常值敏感 | 敏感（均值被极端值拉偏） | 稳健 |
| 截断 | 无 | 可选 clip[-3,3] |

### 3.4 Fillna — 缺失值填充

**触发条件**：几乎所有模型配置
**源码**：`qlib/data/dataset/processor.py:179`

```python
# 对指定字段组填充 0
df[fields_group] = df[fields_group].fillna(0)
```

**数学表达**：
```
若 x_ij = NaN，则 x_ij := 0
```

**来源**：
- 新股上市初期，某些长窗口因子（如 ROC60）只有不足60天数据，无法计算
- 停牌日无成交量数据
- 标准化后（均值=0）用0填充是最合理的默认值

### 3.5 典型模型的 infer 配置对比

| 模型 | infer_processors | 处理效果 |
|------|-----------------|----------|
| LightGBM/XGBoost/CatBoost | 无（空列表） | 树模型不需要标准化，直接用原始因子值 |
| Linear | RobustZScoreNorm + Fillna | 线性模型对尺度敏感，需要去量纲 |
| MLP | DropCol(VWAP0) + CSZFillna | 按需：删除无效列，截面填充缺失 |
| LSTM/GRU/ALSTM | FilterCol(20个) + RobustZScoreNorm + Fillna | 精选20个因子 + 稳健标准化 |

---

## 四、Step 3：learn_processors（学习处理）

> 作用域：仅应用于 `_learn`（训练数据），在 `_infer` 基础上追加处理
> Alpha158 的处理模式：`process_type=PTYPE_A`（append模式）
> **`_learn` = `_infer` 再经过 learn_processors**

### 4.1 DropnaLabel — 删除无标签样本

**源码**：`qlib/data/dataset/processor.py:105`

```python
df = df.dropna(subset=label_columns)
```

**数学表达**：
```
删除所有 LABEL0 为 NaN 的行
```

**应用场景**：训练时某些日期/股票可能缺少标签（如新股上市首个交易日无法计算T+1→T+2收益率），必须剔除。

> ⚠️ `is_for_infer()` 返回 `False`——此处理器**仅用于训练阶段**。推断时标签未知，不可删除。

### 4.2 CSZScoreNorm — 截面Z分数标准化（标签专用）

**源码**：`qlib/data/dataset/processor.py:300`

```python
# 对 labels_group 中的列，每天（截面）独立做 Z-score
for g in fields_group:  # 默认: ["label"]
    df[cols] = df[cols].groupby("datetime").apply(zscore)
```

**数学表达**（针对标签列 LABEL0）：
```
对每个交易日 t：
  μ_t = mean({LABEL0_{t,i} | i = 1,...,N_t})  # 当日所有股票的标签均值
  σ_t = std({LABEL0_{t,i} | i = 1,...,N_t})   # 当日所有股票的标签标准差
  LABEL0'_{t,i} = (LABEL0_{t,i} - μ_t) / σ_t
```

**为什么只对标签做 CS ZScore？**
- 训练目标是预测**截面上的相对排序**，不是预测绝对收益率
- 截面标准化消除了市场整体涨跌的影响（日度市场 beta）
- 标准化后：当天表现优于平均的股票标签为正，劣于平均的为负
- 这与 IC（截面相关系数）的优化目标一致

### 4.3 CSRankNorm — 截面排名标准化（可选）

**源码**：`qlib/data/dataset/processor.py:326`

部分模型（Linear、LSTM等）在 learn_processors 中额外配置：
```python
{"class": "CSRankNorm", "kwargs": {"fields_group": "label"}}
```

**数学表达**：
```
对每个交易日 t，所有 N 只股票按 LABEL0 排名：
  rank_{t,i} = percentile_rank(LABEL0_{t,i})   # 范围 [0, 1]，均匀分布
  LABEL0''_{t,i} = (rank_{t,i} - 0.5) × 3.46
```

**数学原理**：
- `rank.mean()` = 0.5（均匀分布的均值）
- `1 / rank.std()` = √12 ≈ 3.464（均匀分布 [0,1] 的标准差为 1/√12）
- 乘以 3.46 使结果近似单位方差

**效果对比**：

| 处理 | 标签分布 | 优点 | 缺点 |
|------|---------|------|------|
| CS ZScore (原始) | 近似正态，有厚尾 | 保留收益率的大小信息 | 受极端涨跌停影响 |
| CS Rank | 严格[-1.73, 1.73]均匀 | 完全抗异常值，只保留排序 | 丢失涨跌幅度信息 |

### 4.4 典型模型的 learn 配置对比

| 模型 | learn_processors | 说明 |
|------|-----------------|------|
| LightGBM/XGBoost/CatBoost | DropnaLabel + CSZScoreNorm(label) | 树模型：仅删空值+标签截面标准化 |
| Linear | DropnaLabel + CSRankNorm(label) | 线性模型：标签用排名标准化（更稳健） |
| MLP | DropCol + DropnaProcessor + DropnaLabel + CSZScoreNorm(label) | 多步清洗 |
| LSTM/GRU/ALSTM | DropnaLabel + CSRankNorm(label) | RNN类：标签排名标准化 |

---

## 五、完整处理链路总结（以 LightGBM 为例）

```
原始行情: C=10.00, O=9.95, H=10.20, L=9.80, V=1,200,000

Step 1: 表达式计算 ─────────────────────────────────────
  KMID  = (10.00-9.95)/9.95 = 0.00503
  ROC5  = Ref($close,5)/$close = 9.80/10.00 = 0.980
  MA5   = Mean($close,5)/$close = 9.94/10.00 = 0.994
  STD5  = Std($close,5)/$close   = 0.15/10.00  = 0.015
  ... (共158个因子)
  LABEL0 = Ref($close,-2)/Ref($close,-1)-1 = 10.05/10.02-1 = 0.0030

Step 2: infer_processors (空列表→跳过) ─────────────────
  因子值不变，直接传递

Step 3: learn_processors ──────────────────────────────
  ┌─ DropnaLabel: LABEL0=0.0030 ≠ NaN → 保留该行
  └─ CSZScoreNorm(label):
       当日所有540只股票LABEL0均值 = 0.0010
       当日所有540只股票LABEL0标准差 = 0.0150
       → LABEL0' = (0.0030-0.0010)/0.0150 = +0.133
       （该股票当日表现优于截面均值 0.133 个标准差）

最终输入模型的训练样本:
  特征: [KMID=0.00503, ROC5=0.980, MA5=0.994, STD5=0.015, ...]
  标签: LABEL0'=+0.133
```

---

## 六、关键设计决策与原理

### 6.1 为什么树模型不需要特征标准化？

LightGBM/XGBoost/CatBoost 基于决策树分裂，分裂规则形如 `feature_j < threshold`。单调变换（如 ± 常数、× 常数）不改变排序，因此不影响树的分裂位置。

### 6.2 为什么标签要做截面标准化？

原始的 `Ref($close,-2)/Ref($close,-1)-1` 是**绝对收益率**。如果某天市场整体大涨 3%，所有股票的标签都偏正，模型会被"系统性正偏"误导。截面标准化后，模型学习的是"这只股票相对今天是涨还是跌"——这正是 IC 优化的目标。

### 6.3 为什么 1e-12 在分母？

`($close-$open)/($high-$low+1e-12)` — 当 `$high=$low`（一字板涨停/跌停）时分母为零。`1e-12` 使其不报错，而非真正的"无穷小"（实际情况中确实接近0）。

### 6.4 process_type="append" 的含义

DataHandlerLP 有两种处理模式：

```
PTYPE_I (independent):
  _infer = raw → shared → infer
  _learn = raw → shared → learn

PTYPE_A (append):            ← Alpha158 使用
  _infer = raw → shared → infer
  _learn = _infer → learn    （在 _infer 基础上追加 learn 处理）
```

这意味着 `_learn` 数据同时包含了 `infer_processors` 和 `learn_processors` 的处理。训练和推断的特征空间保持了一致性（都经过了 infer 处理），只是训练时额外对标签做了处理。

### 6.5 不同模型配置的处理强度对比

```
                infer处理               learn处理
                标准化  填充   无穷值    删空标签  CSZScore  CSRank
LightGBM         ✗      ✗      ✗        ✓        ✓        ✗
XGBoost          ✗      ✗      ✗        ✓        ✓        ✗
CatBoost         ✗      ✗      ✗        ✓        ✓        ✗
Linear           ✓      ✓      ✗        ✓        ✗        ✓
MLP              ✗      ✗      ✗        ✓        ✓        ✗
LSTM/GRU/ALSTM   ✓      ✓      ✗        ✓        ✗        ✓
SFM              ✓      ✓      ✗        ✓        ✗        ✓
```

---

> **文档版本**：v1.0
> **源码溯源**：
> - `qlib/contrib/data/loader.py` — Alpha158DL（158个因子表达式）
> - `qlib/contrib/data/handler.py` — Alpha158 类（processors 配置）
> - `qlib/data/dataset/processor.py` — 所有 Processor 实现
> - `qlib/data/dataset/handler.py` — DataHandlerLP（双路径处理架构）
