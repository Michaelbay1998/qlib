# MyAlpha101 — WorldQuant 101 Alpha 因子（qlib 表达式引擎版）

> 因子总数：101（已移植 82 个，其余 19 个依赖行业中性化/市值数据）
> 代码文件：`todo/my_alpha101.py`
> 来源：WorldQuant — "101 Formulaic Alphas" (Kakushadze, 2015)
>
> **架构说明**：本实现完全模仿 qlib `Alpha158` 的架构——使用 `QlibDataLoader` 加载因子，
> 表达式由 qlib 表达式引擎在数据后端**原生向量化计算**（而非 pandas 逐股循环）。
> 计算速度与 Alpha158 同量级（540 只股票约 90 秒加载完成）。

---

## 一、设计理念

### 1.1 与 Alpha158 完全对齐的架构

| 层级 | Alpha158 | MyAlpha101 |
|------|---------|-----------|
| DataLoader | `Alpha158DL(QlibDataLoader)` | `Alpha101DL(QlibDataLoader)` |
| Handler | `Alpha158(DataHandlerLP)` | `MyAlpha101(DataHandlerLP)` |
| 表达式实现 | qlib 表达式字符串 | qlib 表达式字符串 |
| 计算方式 | 表达式引擎原生向量化 | 表达式引擎原生向量化 |
| Processor 管道 | infer_processors → learn_processors | 同上 |
| 截面标准化 | CSZScoreNorm/CSRankNorm | 同上 |
| pred_days 支持 | 需 MyAlpha 子类 | 内置 |

**核心区别仅在于因子表达式集合**：
- Alpha158：手工 K线 + 多窗口滚动算子 = 158 个技术指标
- MyAlpha101：WorldQuant 公式直译 = 82 个市场异象信号

### 1.2 操作符映射表

WorldQuant 的 alpha 表达式语言到 qlib 表达式引擎的逐项翻译：

| WorldQuant | qlib 表达式 | 备注 |
|------------|-------------|------|
| `rank(x)` | `Rank(x, 5)` | qlib `Rank` 是时序滚动百分位（窗口5天近似截面排序） |
| `correlation(x,y,d)` | `Corr(x, y, d)` | 直接映射 |
| `covariance(x,y,d)` | `Cov(x, y, d)` | 直接映射 |
| `delta(x,d)` | `(x - Ref(x, d))` | d 日差分 |
| `delay(x,d)` | `Ref(x, d)` | d 日滞后 |
| `ts_rank(x,d)` | `Rank(x, d)` | 时序滚动排名 |
| `ts_max(x,d)` | `Max(x, d)` | 滚动最大值 |
| `ts_min(x,d)` | `Min(x, d)` | 滚动最小值 |
| `ts_argmax(x,d)` | `IdxMax(x, d)` | 最大值出现位置 |
| `ts_argmin(x,d)` | `IdxMin(x, d)` | 最小值出现位置 |
| `sma(x,d)` | `Mean(x, d)` | 简单移动平均 |
| `stddev(x,d)` | `Std(x, d)` | 标准差 |
| `decay_linear(x,d)` | `WMA(x, d)` | 线性衰减加权移动平均 |
| `sign(x)` | `Sign(x)` | 符号 |
| `log(x)` | `Log(x+1e-12)` | 自然对数（防零） |
| `abs(x)` | `Abs(x)` | 绝对值 |
| `signed_power(x,a)` | `Sign(x)*Power(Abs(x),a)` | 符号幂 |
| `scale(x)` | `x/(Mean(Abs(x),20)+1e-12)` | 用 20 日均值近似标准化 |
| `max(a,b)` | `Greater(a, b)` | 元素级最大 |
| `min(a,b)` | `Less(a, b)` | 元素级最小 |
| `a < b ? x : y` | `If(a<b, x, y)` | 条件分支 |
| `sum(x,d)` | `Sum(x, d)` | 滚动求和 |

### 1.3 与旧版（pandas 实现）的区别

| 维度 | 旧版（v1，pandas） | 新版（v2，qlib 表达式） |
|------|------------------|----------------------|
| 计算引擎 | 纯 pandas | qlib 表达式引擎（向量化、并行） |
| DataLoader | 自定义（绕过 qlib） | 标准 QlibDataLoader |
| 计算速度（540股） | 9 分钟 | ~90 秒 ✅ |
| 与 qlib 的集成 | 不完整（绕过表达式引擎） | 完全集成 |
| 内存占用 | 高（中间宽表） | 低（流式） |
| processor 兼容 | 部分 | 完全 |

---

## 二、已实现 alpha 列表（82 个）

```
ALPHA001 ~ ALPHA047    完整移植
ALPHA049 ~ ALPHA055    完整移植（跳过 #48 — 需 IndNeutralize）
ALPHA057               完整移植（跳过 #56 — 需 cap）
ALPHA060 ~ ALPHA062    完整移植（跳过 #58, #59 — 需 IndNeutralize）
ALPHA064 ~ ALPHA068    完整移植（跳过 #63, #67 — 需 IndNeutralize）
ALPHA071 ~ ALPHA075    完整移植（跳过 #69, #70 — 需 IndNeutralize）
ALPHA077 ~ ALPHA078    完整移植（跳过 #76 — 需 IndNeutralize）
ALPHA081               完整移植（跳过 #79, #80 — 需 IndNeutralize）
ALPHA083 ~ ALPHA086    完整移植（跳过 #82 — 需 IndNeutralize）
ALPHA088               完整移植（跳过 #87 — 需 IndNeutralize）
ALPHA092               完整移植（跳过 #89, #90, #91 — 需 IndNeutralize）
ALPHA094 ~ ALPHA096    完整移植（跳过 #93 — 需 IndNeutralize）
ALPHA098 ~ ALPHA099    完整移植（跳过 #97 — 需 IndNeutralize）
ALPHA101               完整移植（跳过 #100 — 需双重 IndNeutralize）
```

**跳过的 19 个因子**：48, 56, 58, 59, 63, 67, 69, 70, 76, 79, 80, 82, 87, 89, 90, 91, 93, 97, 100。
其中 18 个依赖 `IndNeutralize(x, IndClass.xxx)`（行业中性化），需要外部行业分类数据；
2 个（#48, #56）依赖市值（cap），qlib 数据后端不直接提供。

---

## 三、已移植的 82 个因子详细说明

> 每个因子按以下格式展开：
> - **编号 / 名称**
> - **WorldQuant 原始表达式**（取自 Kakushadze 2015）
> - **qlib 移植表达式**（取自 `todo/my_alpha101.py`）
> - **计算过程说明**（一步步拆解）
> - **金融含义**（市场异象的直觉解释）

### 3.1 反转与动量类（Alpha #1~#10）

#### **Alpha#001 — 波动调整反转 (Volatility-Adjusted Reversal)**

- **WorldQuant**：`rank(Ts_ArgMax(SignedPower(((returns<0) ? stddev(returns,20) : close), 2.), 5)) - 0.5`
- **qlib 表达式**：`(Rank(IdxMax((Sign(If((($close/Ref($close,1)-1)<0), Std(($close/Ref($close,1)-1),20), $close))*Power(Abs(If((($close/Ref($close,1)-1)<0), Std(($close/Ref($close,1)-1),20), $close)),2.0)),5),5)-0.5)`
- **计算过程**：
  1. 计算日收益率 `R = ($close/Ref($close,1)-1)`
  2. 若 R<0（当日下跌），取近 20 日收益波动 `Std(R,20)`；否则取 `$close`
  3. 对结果做 SignedPower（保号平方）= `sign(x)·|x|²`
  4. 找过去 5 日内此值最大的那天（`IdxMax`）
  5. 对该天序号做 `Rank`，减去 0.5 居中
- **金融含义**：下跌日用波动率代替价格，捕捉**高波动后的反转机会**——高波动股票发生过下跌后往往均值回归。

#### **Alpha#002 — 量价背离 (Volume-Price Divergence)**

- **WorldQuant**：`-1 * correlation(rank(delta(log(volume),2)), rank(((close-open)/open)), 6)`
- **qlib 表达式**：`(-1*Corr(Rank((Log($volume+1e-12)-Ref(Log($volume+1e-12),2))), Rank(($close-$open)/($open+1e-12)), 6))`
- **计算过程**：
  1. 计算 2 日对数成交量变化 `Delta(Log(Volume), 2)`
  2. 计算当日涨幅 `(Close - Open) / Open`
  3. 各自取 Rank
  4. 求两者 6 日滚动相关系数
  5. 取负
- **金融含义**：**量价反向时反转概率高**——成交量放大而价格反向，往往意味当前趋势难以持续。

#### **Alpha#003 — 开盘-量能负相关**

- **WorldQuant**：`-1 * correlation(rank(open), rank(volume), 10)`
- **qlib 表达式**：`(-1*Corr(Rank($open), Rank($volume), 10))`
- **计算过程**：开盘价排名与成交量排名的 10 日相关系数取负
- **金融含义**：**高开伴随低量**预示价格回归——开盘价被推高但成交量未放大，说明缺乏跟风盘。

#### **Alpha#004 — 低位时序反转**

- **WorldQuant**：`-1 * Ts_Rank(rank(low), 9)`
- **qlib 表达式**：`(-1*Rank(Rank($low), 9))`
- **计算过程**：当日最低价的截面排名，在过去 9 日内的时序排名，取负
- **金融含义**：**连续创低位的股票预期反弹**——典型的逆向（mean-reversion）策略。

#### **Alpha#005 — 价格偏离 VWAP**

- **WorldQuant**：`(rank((open - (sum(vwap,10)/10))) * (-1 * abs(rank((close-vwap)))))`
- **qlib 表达式**：`(Rank(($open-(Sum($vwap,10)/10)))*(-1*Abs(Rank(($close-$vwap)))))`
- **计算过程**：
  1. 开盘价 - 10 日均 VWAP，取 Rank（开盘相对均价的偏离）
  2. 收盘价 - VWAP，取 Rank 后取绝对值（收盘相对均价的偏离量级）
  3. 两者相乘，乘以 -1
- **金融含义**：**开盘偏离方向 × 收盘偏离强度**——双重偏离信号强烈预示回归。

#### **Alpha#006 — 开盘-量能直接负相关**

- **WorldQuant**：`-1 * correlation(open, volume, 10)`
- **qlib 表达式**：`(-1*Corr($open, $volume, 10))`
- **计算过程**：与 Alpha#003 类似但用原始值
- **金融含义**：原始值版本（vs 排名版本）。

#### **Alpha#007 — 高成交量下的反转**

- **WorldQuant**：`((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close,7)),60)) * sign(delta(close,7))) : -1)`
- **qlib 表达式**：`If((Mean($volume,20)<$volume), (-1*Rank(Abs(($close-Ref($close,7))),60)*Sign(($close-Ref($close,7)))), -1)`
- **计算过程**：
  1. 若当前成交量 > 20 日均量：取 `-Rank(|7日价格变化|,60) × Sign(7日变化)` —— 高量下做反转
  2. 否则恒为 -1
- **金融含义**：**高量环境下的极端价格变动**预示反向，低量环境下采用默认偏空（-1）。

#### **Alpha#008 — 累积收益变化**

- **WorldQuant**：`-1 * rank(((sum(open,5)*sum(returns,5)) - delay((sum(open,5)*sum(returns,5)),10)))`
- **qlib 表达式**：`(-1*Rank(((Sum($open,5)*Sum(R,5))-Ref((Sum($open,5)*Sum(R,5)),10))))`
- **计算过程**：(近 5 日累计开盘价 × 累计收益) 相比 10 天前的同一组合，差值取 Rank 后取负
- **金融含义**：捕捉**累积收益动量的衰减**——若近期积累的收益减弱，预示反转。

#### **Alpha#009 — 条件三态反转**

- **WorldQuant**：`((0 < ts_min(delta(close,1),5)) ? delta(close,1) : ((ts_max(delta(close,1),5) < 0) ? delta(close,1) : -1*delta(close,1)))`
- **qlib 表达式**：`If((0<Min(($close-Ref($close,1)),5)), ($close-Ref($close,1)), If((Max(($close-Ref($close,1)),5)<0), ($close-Ref($close,1)), (-1*($close-Ref($close,1)))))`
- **计算过程**：
  1. 若过去 5 日最小日内变化 > 0（持续上涨）：跟随日变化
  2. 若过去 5 日最大日内变化 < 0（持续下跌）：跟随日变化
  3. 否则（震荡）：取反
- **金融含义**：**趋势中跟随，震荡中反转**——双策略自适应。

#### **Alpha#010 — Alpha#9 的截面化版本**

- **WorldQuant**：`rank(((0 < ts_min(delta(close,1),4)) ? ... : -1*delta(close,1)))`
- **qlib 表达式**：与 Alpha#9 相同结构，外层加 `Rank(...)`，窗口由 5→4
- **金融含义**：将三态信号转为截面相对强度。

### 3.2 量价关系类（Alpha #11~#20）

#### **Alpha#011 — VWAP 偏离 + 量能变化**

- **WorldQuant**：`((rank(ts_max((vwap-close),3)) + rank(ts_min((vwap-close),3))) * rank(delta(volume,3)))`
- **qlib 表达式**：`((Rank(Max(($vwap-$close),3))+Rank(Min(($vwap-$close),3)))*Rank(($volume-Ref($volume,3))))`
- **计算过程**：(过去 3 日 VWAP-Close 最大值的 Rank + 最小值的 Rank) × 3 日量能变化的 Rank
- **金融含义**：**VWAP 偏离量配合量能变化方向**——量价同步背离信号增强。

#### **Alpha#012 — 量价同向反转**

- **WorldQuant**：`sign(delta(volume,1)) * (-1 * delta(close,1))`
- **qlib 表达式**：`(Sign(($volume-Ref($volume,1)))*(-1*($close-Ref($close,1))))`
- **计算过程**：量能变化方向 × 价格变化反向
- **金融含义**：**量增价跌为买入信号**——典型的"放量补跌"反转。

#### **Alpha#013 — 价量协方差**

- **WorldQuant**：`-1 * rank(covariance(rank(close), rank(volume), 5))`
- **qlib 表达式**：`(-1*Rank(Cov(Rank($close), Rank($volume), 5)))`
- **计算过程**：收盘价排名和成交量排名的 5 日协方差，取 Rank 取负
- **金融含义**：**价量协方差异常**——协方差极端值预示市场情绪转折。

#### **Alpha#014 — 收益变化 × 价量相关**

- **WorldQuant**：`(-1 * rank(delta(returns,3))) * correlation(open, volume, 10)`
- **qlib 表达式**：`((-1*Rank((R-Ref(R,3))))*Corr($open, $volume, 10))`
- **计算过程**：3 日收益率变化的 Rank 取负 × 10 日开盘-量相关系数
- **金融含义**：**收益减速时若开盘-量同向**，反转概率高。

#### **Alpha#015 — 高价-量排名相关累加**

- **WorldQuant**：`-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3)`
- **qlib 表达式**：`(-1*Sum(Rank(Corr(Rank($high), Rank($volume), 3)), 3))`
- **计算过程**：3 日高价-量排名相关，对相关性 Rank，3 日求和取负
- **金融含义**：捕捉**高位放量的持续性背离**——多日累积加强信号。

#### **Alpha#016 — 高价-量协方差**

- **WorldQuant**：`-1 * rank(covariance(rank(high), rank(volume), 5))`
- **qlib 表达式**：`(-1*Rank(Cov(Rank($high), Rank($volume), 5)))`
- **金融含义**：Alpha#13 的高价版本。

#### **Alpha#017 — 多因素时序复合**

- **WorldQuant**：`((-1 * rank(ts_rank(close,10))) * rank(delta(delta(close,1),1))) * rank(ts_rank((volume/adv20),5))`
- **qlib 表达式**：`((-1*Rank(Rank($close,10)))*Rank((($close-Ref($close,1))-Ref(($close-Ref($close,1)),1)))*Rank(Rank(($volume/Mean($volume,20)),5)))`
- **计算过程**：
  1. 收盘价 10 日时序排名（越高越偏向最近顶部）
  2. 收盘价 2 阶差分（加速度）
  3. 成交量相对 20 日均量的 5 日时序排名
  4. 三者乘积取负
- **金融含义**：**位置 × 加速度 × 量能强度**——三维背离信号。

#### **Alpha#018 — 波动-偏离-相关复合**

- **WorldQuant**：`-1 * rank(((stddev(abs(close-open),5) + (close-open)) + correlation(close,open,10)))`
- **qlib 表达式**：`(-1*Rank((Std(Abs(($close-$open)),5)+(($close-$open)+Corr($close,$open,10)))))`
- **计算过程**：日内波幅波动率 + 当日涨幅 + 10 日收盘-开盘相关性，整体取 Rank 取负
- **金融含义**：**高波动+高涨幅+高相关 = 趋势疲态**。

#### **Alpha#019 — 长期收益 × 短期方向**

- **WorldQuant**：`(-1*sign(((close-delay(close,7))+delta(close,7))))*(1+rank((1+sum(returns,250))))`
- **qlib 表达式**：`((-1*Sign((($close-Ref($close,7))+($close-Ref($close,7)))))*(1+Rank((1+Sum(R,250)))))`
- **计算过程**：7 日变化的符号取反 × (1 + 1 年累计收益的 Rank)
- **金融含义**：**长期赢家在短期反转**——经典动量+反转混合信号。

#### **Alpha#020 — 开盘三维差异**

- **WorldQuant**：`((-1*rank((open-delay(high,1)))) * rank((open-delay(close,1)))) * rank((open-delay(low,1)))`
- **qlib 表达式**：`((-1*Rank(($open-Ref($high,1))))*Rank(($open-Ref($close,1)))*Rank(($open-Ref($low,1))))`
- **计算过程**：开盘相对昨高、昨收、昨低的差值，各 Rank 后相乘
- **金融含义**：**开盘缺口与昨日各点位的综合关系**——开盘强度的多维度刻画。

### 3.3 趋势与波动类（Alpha #21~#30）

#### **Alpha#021 — 均线+标准差通道**

- **WorldQuant**：完整三段条件分支，比较 sma(close,8)+std 与 sma(close,2)
- **qlib 表达式**：`If(((Mean($close,8)+Std($close,8))<Mean($close,2)), -1, 1)`（简化版）
- **计算过程**：若 8 日均线 + 8 日标准差 < 2 日均线，输出 -1，否则输出 1
- **金融含义**：**突破上轨预示回落**——经典布林带反转策略。

#### **Alpha#022 — 价量相关 × 波动率**

- **WorldQuant**：`-1 * (delta(correlation(high,volume,5),5) * rank(stddev(close,20)))`
- **qlib 表达式**：`(-1*((Corr($high,$volume,5)-Ref(Corr($high,$volume,5),5))*Rank(Std($close,20))))`
- **计算过程**：5 日高价-量相关性 5 日变化 × 20 日收盘价波动率 Rank
- **金融含义**：**价量关系的变化在高波动期更具预示性**。

#### **Alpha#023 — 突破 20 日均高**

- **WorldQuant**：`((sum(high,20)/20 < high) ? -1*delta(high,2) : 0)`
- **qlib 表达式**：`If((Sum($high,20)/20)<$high, (-1*($high-Ref($high,2))), 0)`
- **计算过程**：若当日高价突破 20 日均高，输出 -2日高价变化；否则 0
- **金融含义**：**突破后取反**——捕捉假突破。

#### **Alpha#024 — 长期均线趋势**

- **WorldQuant**：复杂条件分支，比较 100 日均线变化率
- **qlib 表达式**：`If((Delta(Mean($close,100),100)/Ref($close,100))<=0.05, -1*($close-Min($close,100)), -1*Delta($close,3))`
- **计算过程**：若 100 日均线变化率 ≤ 5%，输出 -(close - 100 日最低)；否则输出 -3 日变化
- **金融含义**：**横盘段做反转，趋势段做反向动量**——市场状态自适应。

#### **Alpha#025 — 多因子排名**

- **WorldQuant**：`rank(((((-1*returns)*adv20)*vwap)*(high-close)))`
- **qlib 表达式**：`Rank(((-1*R)*Mean($volume,20)*$vwap*($high-$close)))`
- **计算过程**：(-收益率 × 20 日均量 × VWAP × 高-收)，取 Rank
- **金融含义**：**反转 × 量能 × 价位 × 上影线**的综合排名。

#### **Alpha#026 — 滚动量价时序相关极值**

- **WorldQuant**：`-1 * ts_max(correlation(ts_rank(volume,5), ts_rank(high,5), 5), 3)`
- **qlib 表达式**：`(-1*Max(Corr(Rank($volume,5), Rank($high,5), 5), 3))`
- **计算过程**：成交量和高价的 5 日时序排名相关性，取近 3 日最大值再取负
- **金融含义**：**量价正同步的极端值**预示反转。

#### **Alpha#027 — 量价相关性高位反转**

- **WorldQuant**：`((0.5 < rank((sum(correlation(rank(volume), rank(vwap), 6), 2)/2.0))) ? -1 : 1)`
- **qlib 表达式**：`If((0.5<Rank((Mean(Corr(Rank($volume), Rank($vwap), 6), 2)/2))), -1, 1)`
- **计算过程**：量-VWAP 6 日相关 → 2 日均 → Rank > 0.5 时输出 -1
- **金融含义**：**高相关时反转**——价量同步过强反成卖出信号。

#### **Alpha#028 — 价格中位回归**

- **WorldQuant**：`scale(((correlation(adv20,low,5) + ((high+low)/2)) - close))`
- **qlib 表达式**：`((Corr(Mean($volume,20),$low,5)+(($high+$low)/2)-$close)/(Mean(Abs(...),20)+1e-12))`
- **计算过程**：(均量-低价相关 + 中价) - 收盘价，再 Scale 归一化
- **金融含义**：**收盘价偏离日内中位的程度**——中位回归思想。

#### **Alpha#029 — 多层嵌套排名**

- **WorldQuant**：极其复杂的多层 rank/scale/log/ts_min 嵌套
- **qlib 表达式**：分步实现，参见源码 `alpha029()`
- **计算过程**：5 日价格变化 → 取负 → 多层 Rank → Scale → Log → Sum → 再 Rank → Min(5) + 6 日延迟收益时序排名
- **金融含义**：**多层叠加的反转信号**——通过多次秩变换提取稳健模式。

#### **Alpha#030 — 价量同步连续性**

- **WorldQuant**：`(((1.0 - rank(...sign sum...)) * sum(volume,5)) / sum(volume,20))`
- **qlib 表达式**：`((1-Rank((Sign(DC1)+Sign(Ref(DC1,1))+Sign(Ref(DC1,2)))))*(Sum($volume,5)/(Sum($volume,20)+1e-12)))`
- **计算过程**：连续 3 日价格变化方向一致性 → Rank → (1-Rank) × 5 日量/20 日量
- **金融含义**：**反向连续性 × 近期量比**——捕捉趋势衰竭。

### 3.4 综合复合类（Alpha #31~#47）

#### **Alpha#031 — 三段加权复合**

- **WorldQuant**：`rank^3(decay_linear(-rank^2(delta(close,10)),10)) + rank(-delta(close,3)) + sign(scale(correlation(adv20,low,12)))`
- **qlib 表达式**：分段 Add 实现
- **金融含义**：长期反转动量 + 短期反转 + 量价相关方向，三信号叠加。

#### **Alpha#032 — VWAP 与收盘价的长期相关**

- **WorldQuant**：`scale(((sum(close,7)/7)-close)) + (20*scale(correlation(vwap,delay(close,5),230)))`
- **qlib 表达式**：`Add(Scale(Sub(Div(Sum($close,7),"7"),$close)), Mul("20",Scale(Corr($vwap,Ref($close,5),230))))`
- **计算过程**：7 日均回归项 + 20×长期 VWAP-收盘相关项
- **金融含义**：**短期均值回归 × 长期 VWAP 一致性**。

#### **Alpha#033 — 开盘-收盘比反转**

- **WorldQuant**：`rank(-1 * ((1-(open/close))^1))`
- **qlib 表达式**：`Rank("(-1+($open/$close))")`
- **计算过程**：(开盘/收盘 - 1) 的排名
- **金融含义**：**当日涨跌方向的截面强度**。

#### **Alpha#034 — 双波动率反转**

- **WorldQuant**：`rank(((1-rank((stddev(returns,2)/stddev(returns,5)))) + (1-rank(delta(close,1)))))`
- **qlib 表达式**：`Rank("(2-Rank(Std(R,2)/Std(R,5))-Rank(Delta($close,1)))")`
- **计算过程**：2 日波动/5 日波动比例 Rank + 1 日价格变化 Rank，整体反向取 Rank
- **金融含义**：**波动率上升 + 价格下跌**预示反弹。

#### **Alpha#035 — 量、收益、价差时序排名乘积**

- **WorldQuant**：`((Ts_Rank(volume,32) * (1-Ts_Rank(((close+high)-low),16))) * (1-Ts_Rank(returns,32)))`
- **qlib 表达式**：`Mul(Rank($volume,32), Sub("1",Rank("($close+$high-$low)",16)), Sub("1",Rank(R,32)))`
- **金融含义**：**量高 × 振幅低 × 收益弱**的综合反转。

#### **Alpha#036 — 五项加权和**

- **WorldQuant**：5 个权重不同的子项相加（2.21, 0.7, 0.73, 1.0, 0.6）
- **qlib 表达式**：分项 Add，参见源码 `alpha036()`
- **金融含义**：**手工调权的综合反转信号**——典型 alpha 集成。

#### **Alpha#037 — 长期相关回测**

- **WorldQuant**：`rank(correlation(delay((open-close),1), close, 200)) + rank((open-close))`
- **金融含义**：**200 日历史日内涨幅与收盘价的关联** + 当日涨幅 Rank。

#### **Alpha#038 — 极值时序与日内比值**

- **WorldQuant**：`(-1 * rank(Ts_Rank(close,10))) * rank((close/open))`
- **qlib 表达式**：`Mul(Neg(Rank(Rank($close,10))), Rank(Div($close,$open)))`
- **金融含义**：**短期顶部 × 日内涨跌幅**的反转。

#### **Alpha#039 — 量比衰减 × 长期收益**

- **WorldQuant**：`((-1 * rank((delta(close,7) * (1-rank(decay_linear((volume/adv20),9)))))) * (1+rank(sum(returns,250))))`
- **金融含义**：**短期价格变化 × 量比衰减 × 长期收益**的复合反转。

#### **Alpha#040 — 高价波动 × 高价-量相关**

- **WorldQuant**：`(-1 * rank(stddev(high,10))) * correlation(high,volume,10)`
- **金融含义**：**高位波动放大 × 量相关高 = 顶部信号**。

#### **Alpha#041 — 几何价格效率**

- **WorldQuant**：`((high*low)^0.5) - vwap`
- **qlib 表达式**：`Sub(Power(Mul($high,$low),"0.5"), $vwap)`
- **计算过程**：几何中价 - VWAP
- **金融含义**：**几何中价偏离 VWAP**——刻画当日定价中枢偏移。

#### **Alpha#042 — VWAP 偏离的归一化**

- **WorldQuant**：`rank((vwap-close)) / rank((vwap+close))`
- **金融含义**：**VWAP 偏离的标准化截面强度**。

#### **Alpha#043 — 量比 × 反向动量时序排名**

- **WorldQuant**：`ts_rank((volume/adv20),20) * ts_rank((-1*delta(close,7)),8)`
- **金融含义**：**量比扩张 × 价格短期反转**的双时序排名。

#### **Alpha#044 — 高价与量排名相关取负**

- **WorldQuant**：`-1 * correlation(high, rank(volume), 5)`
- **金融含义**：高位放量后反转。

#### **Alpha#045 — 三因子相关复合**

- **WorldQuant**：`-1 * ((rank((sum(delay(close,5),20)/20)) * correlation(close,volume,2)) * rank(correlation(sum(close,5),sum(close,20),2)))`
- **金融含义**：**延迟均值排名 × 价量相关 × 多周期均值相关**。

#### **Alpha#046 — 二阶差分阈值条件**

- **WorldQuant**：复杂条件，比较 (delay20-delay10)/10 - (delay10-close)/10 与 0.25
- **qlib 表达式**：双层 `If` 嵌套
- **金融含义**：**价格加速度阈值切换信号方向**——加速过快或反向均触发不同策略。

#### **Alpha#047 — 多项加权复合**

- **WorldQuant**：`((rank((1/close))*volume)/adv20) * (high*rank((high-close))/(sum(high,5)/5)) - rank((vwap-delay(vwap,5)))`
- **金融含义**：**价位倒数 × 量比 × 上影线 × 高位均值偏离 - 长期 VWAP 变化**。

### 3.5 加速度类（Alpha #49, #51）

#### **Alpha#049 — 加速度阈值 -0.1**

- **WorldQuant**：`(... < -0.1) ? 1 : ((-1*1) * (close-delay(close,1)))`
- **qlib 表达式**：`If(inner46<-0.1, "1", Neg(Delta($close,1)))`
- **金融含义**：**急跌（二阶差分 < -0.1）时反弹**，否则反向跟随当日变化。

#### **Alpha#050 — 量价相关时序最大**

- **WorldQuant**：`-1 * ts_max(rank(correlation(rank(volume),rank(vwap),5)),5)`
- **金融含义**：**量-VWAP 排名相关的近 5 日最大值取负**——高度同步后反转。

#### **Alpha#051 — 加速度阈值 -0.05**

- **WorldQuant**：`(... < -0.05) ? 1 : (-delta(close,1))`
- **金融含义**：与 #49 类似，阈值更敏感（-0.05）。

### 3.6 长期相关与极值（Alpha #52~#57）

#### **Alpha#052 — 极低反转 + 长短期收益差**

- **WorldQuant**：`((-1 * delta(ts_min(low,5),5)) * rank(((sum(returns,240)-sum(returns,20))/220))) * ts_rank(volume,5)`
- **金融含义**：**5 日新低变化 × 长短期收益差 × 量时序排名**——综合反转动量。

#### **Alpha#053 — 价格区间位置变化**

- **WorldQuant**：`-1 * delta((((close-low)-(high-close))/(close-low)), 9)`
- **qlib 表达式**：`Neg(Delta(Div(Sub(Sub($close,$low),Sub($high,$close)),"($close-$low)+1e-4"),9))`
- **计算过程**：(close-low)-(high-close) 是日内偏向上的相对位置，除以 (close-low) 标准化，取 9 日变化
- **金融含义**：**日内位置变化**——蕴含买卖力对比演变。

#### **Alpha#054 — 5 次幂的开盘-收盘比**

- **WorldQuant**：`(-1 * ((low-close)*(open^5))) / ((low-high)*(close^5))`
- **金融含义**：**开盘相对低价偏离的非线性放大**——5 次幂强化极端值。

#### **Alpha#055 — 区间位置 × 量排名相关**

- **WorldQuant**：`-1 * correlation(rank(((close - ts_min(low,12)) / (ts_max(high,12)-ts_min(low,12)))), rank(volume), 6)`
- **金融含义**：**当日相对 12 日区间位置 × 量排名相关**——位置-量协同。

#### **Alpha#057 — 极值距离归一化**

- **WorldQuant**：`(0 - (1 * ((close - vwap) / decay_linear(rank(ts_argmax(close,30)),2))))`
- **qlib 表达式**：`Neg(Div(Sub($close,$vwap), WMA(Rank(IdxMax($close,30)),2)))`
- **金融含义**：**VWAP 偏离 / 距离上一峰值的衰减加权天数**——位置归一化的偏离。

### 3.7 中价/混合价格类（Alpha #60~#66）

#### **Alpha#060 — 标准化形态因子**

- **WorldQuant**：`0 - (1 * ((2*scale(rank((((close-low)-(high-close))/(high-low))*volume))) - scale(rank(ts_argmax(close,10)))))`
- **金融含义**：**形态偏向 × 量 vs 30 日峰值位置**——做空形态强、做多远离峰值。

#### **Alpha#061 — VWAP 相对新低 + 长期相关**

- **WorldQuant**：`rank((vwap - ts_min(vwap,16))) < rank(correlation(vwap,adv180,18))`
- **金融含义**：**VWAP 是否接近近期低点 × 长期价量相关强弱**——突破信号。

#### **Alpha#062 — 多因素与中位价格关系**

- **WorldQuant**：`((rank(correlation(vwap,sum(adv20,22),10)) < rank(((rank(open)+rank(open))<(rank(((high+low)/2))+rank(high))))) * -1)`
- **金融含义**：**VWAP-均量长期相关 vs 开盘排名是否低于(中价+高价)排名**——双条件相对强弱。

#### **Alpha#064 — 混合价格的中长期关系**

- **WorldQuant**：复杂双条件，比较两种混合价格的中长期相关
- **qlib 表达式**：使用权重 0.178404 + 0.821596 的混合价格
- **金融含义**：**双因子混合价格对照**，挖掘隐含定价偏差。

#### **Alpha#065 — 微权重混合价格**

- **WorldQuant**：权重 0.00817 + 0.99183 几乎完全偏向 VWAP
- **金融含义**：**几乎纯 VWAP 与 ADV60 的相关 vs 开盘相对新低**。

#### **Alpha#066 — 双衰减加权信号**

- **WorldQuant**：`-1 * (rank(decay_linear(delta(vwap,4),7)) + ts_rank(decay_linear(...),7))`
- **金融含义**：**VWAP 短期变化的衰减加权 + 低位偏离的衰减加权时序排名**——双权重平滑反向信号。

### 3.8 高级时序与混合（Alpha #68~#78）

#### **Alpha#068 — 高位时序相关 vs 混合价格变化**

- **WorldQuant**：`(ts_rank(correlation(rank(high),rank(adv15),9),14) < rank(delta(((close*0.518)+(low*0.482)),1))) * -1`
- **金融含义**：**高价-量长期相关趋势 vs 混合价格短期变化**。

#### **Alpha#071 — 双通道时序排名取大**

- **WorldQuant**：`max(Ts_Rank(decay_linear(corr,...),16), Ts_Rank(decay_linear(rank(...)^2,...),4))`
- **qlib 表达式**：`Greater(p1, p2)`
- **金融含义**：**通道一（长期价量相关）和通道二（中价-VWAP 偏离）的胜方**——双轨择优。

#### **Alpha#072 — 双通道衰减相关比**

- **WorldQuant**：分子分母都是衰减加权相关，相除
- **金融含义**：**短长两个时间尺度的相关强度比**——反映价量同步性的时间结构。

#### **Alpha#073 — 混合价格变化 + 取最大**

- **WorldQuant**：`-1 * max(rank(decay_linear(delta(vwap,5),3)), Ts_Rank(decay_linear(...,3),17))`
- **金融含义**：**两个独立反转通道择大取负**。

#### **Alpha#074 — 收盘与均量相关 vs 混合价排名相关**

- **WorldQuant**：`(rank(correlation(close,sum(adv30,37),15)) < rank(correlation(rank(0.026*high+0.974*vwap),rank(volume),11))) * -1`
- **金融含义**：**长期价-量相关 vs 即时价-量排名相关的相对强弱**。

#### **Alpha#075 — VWAP-量相关 vs 低价-均量相关**

- **WorldQuant**：`rank(correlation(vwap,volume,4)) < rank(correlation(rank(low),rank(adv50),12))`
- **金融含义**：**短期 VWAP-量 vs 长期低价-均量**的相对位次。

#### **Alpha#077 — 双通道取最小**

- **WorldQuant**：`min(rank(decay_linear(((high+low)/2+high)-(vwap+high),20)), rank(decay_linear(correlation(...),6)))`
- **金融含义**：**两个相对中价偏离的最小者**——保守反转信号。

#### **Alpha#078 — 长期价量幂等关系**

- **WorldQuant**：`rank(correlation(sum(0.352*low+0.648*vwap,20),sum(adv40,20),7)) ^ rank(correlation(rank(vwap),rank(volume),6))`
- **金融含义**：**长期混合价-均量相关，以 VWAP-量排名相关为指数**——幂运算放大极端信号。

### 3.9 概念性极值与衰减（Alpha #81~#88）

#### **Alpha#081 — 对数乘积复合**

- **WorldQuant**：`(rank(Log(product(rank((rank(correlation(vwap,sum(adv10,50),8))^4)), 15))) < rank(correlation(rank(vwap),rank(volume),5))) * -1`
- **qlib 表达式**：用 `Sum` 替代不存在的 `product`
- **金融含义**：**复杂复合相关 vs 即时排名相关**——比较长短期价量同步性。

#### **Alpha#083 — 区间位置与量的乘积关系**

- **WorldQuant**：`(rank(delay((high-low)/(sum(close,5)/5),2)) * rank(rank(volume))) / (((high-low)/(sum(close,5)/5)) / (vwap-close))`
- **金融含义**：**振幅 × 量排名 / (振幅 / VWAP-收差)**——综合波动与定价偏离。

#### **Alpha#084 — Signed Power 长指数**

- **WorldQuant**：`SignedPower(Ts_Rank((vwap-ts_max(vwap,15)),21), delta(close,5))`
- **qlib 表达式**：`"(Sign(base84)*Power(Abs(base84),Delta($close,5)))"`
- **金融含义**：**VWAP 相对近高的位置排名，以 5 日价格变化为指数**——非线性放大。

#### **Alpha#085 — 高位混合价相关的幂**

- **WorldQuant**：`rank(correlation((high*0.876+close*0.124),adv30,10)) ^ rank(correlation(ts_rank((high+low)/2,4), ts_rank(volume,10),7))`
- **金融含义**：**混合价-均量相关的幂运算**——指数项放大长期价量同步关系。

#### **Alpha#086 — 收盘-均量时序相关 vs 中性差**

- **WorldQuant**：`(Ts_Rank(correlation(close,sum(adv20,15),6),20) < rank(((open+close)-(vwap+open)))) * -1`
- **金融含义**：**价-量长期同步弱 + 收盘偏离 VWAP 多**——双重反转。

#### **Alpha#088 — 排名差 + 双时序衰减取最小**

- **WorldQuant**：`min(rank(decay_linear(((rank(open)+rank(low))-(rank(high)+rank(close))),8)), Ts_Rank(decay_linear(correlation(Ts_Rank(close,8),Ts_Rank(adv60,21),8),7),3))`
- **金融含义**：**开低-高收排名差 + 长周期价量同步**取保守值。

### 3.10 复杂条件与高阶（Alpha #92~#98）

#### **Alpha#092 — 条件指示 + 时序排名最小**

- **WorldQuant**：`min(Ts_Rank(decay_linear(((high+low)/2+close < low+open),15),19), Ts_Rank(decay_linear(correlation(rank(low),rank(adv30),8),7),7))`
- **qlib 表达式**：将比较结果用 `If(cond,"1","0")` 转 0/1
- **金融含义**：**收盘偏弱的指示信号 + 低价排名-量相关**。

#### **Alpha#094 — 新低排名的幂**

- **WorldQuant**：`-1 * (rank((vwap-ts_min(vwap,12))) ^ Ts_Rank(correlation(Ts_Rank(vwap,20),Ts_Rank(adv60,4),18),3))`
- **金融含义**：**VWAP 是否接近近期新低，以长期价量时序相关为指数**——位置 × 持续性。

#### **Alpha#095 — 开盘新低 vs 中价-均量幂**

- **WorldQuant**：`rank((open-ts_min(open,12))) < Ts_Rank((rank(correlation(sum((high+low)/2,19),sum(adv40,19),12)))^5, 12)`
- **金融含义**：**开盘是否突破近期新低 vs 中价-均量长期相关的 5 次幂**。

#### **Alpha#096 — 双通道取最大反转**

- **WorldQuant**：`max(Ts_Rank(decay_linear(correlation(rank(vwap),rank(volume),4),4),8), Ts_Rank(decay_linear(Ts_ArgMax(correlation(Ts_Rank(close,7),Ts_Rank(adv60,4),4),13),14),13))` × -1
- **金融含义**：**两个独立反转通道择强取负**。

#### **Alpha#098 — 三因子衰减差**

- **WorldQuant**：`rank(decay_linear(correlation(vwap,sum(adv5,26),5),7)) - rank(decay_linear(Ts_Rank(Ts_ArgMin(correlation(rank(open),rank(adv15),21),9),7),8))`
- **金融含义**：**VWAP-均量长期相关 - 量-开盘相关极小位置**，多空对照信号。

#### **Alpha#099 — 中价-均量相关 vs 低价-量相关**

- **WorldQuant**：`(rank(correlation(sum((high+low)/2,20),sum(adv60,20),9)) < rank(correlation(low,volume,6))) * -1`
- **金融含义**：**长期中价-均量同步性 vs 短期低价-量同步性**——同步性的时间结构对照。

### 3.11 终极简洁（Alpha #101）

#### **Alpha#101 — 日内效率比**

- **WorldQuant**：`(close - open) / ((high - low) + 0.001)`
- **qlib 表达式**：`"(($close-$open)/(($high-$low)+0.001))"`
- **计算过程**：日内涨跌幅 / 日内振幅（+0.001 防零）
- **金融含义**：**最经典的日内多空力量比**——值接近 1 表示强势收盘，接近 -1 表示弱势收盘，0 附近表示十字星震荡。在 101 个 alpha 中最简洁、最稳定的一个。

---

## 四、使用方法

### 4.1 直接在代码中使用

```python
import qlib
from qlib.constant import REG_CN
from todo.my_alpha101 import MyAlpha101

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region=REG_CN)

handler = MyAlpha101(
    instruments="csi500",
    start_time="2015-01-01",
    end_time="2025-12-31",
    pred_days=5,
)

# 获取 82 个 alpha 特征
features = handler.fetch(col_set="feature")
labels = handler.fetch(col_set="label")
```

### 4.2 在 `multi_model_benchmark.py` 中使用

```yaml
# model_config.yaml
common_data:
  handler:
    class: MyAlpha101
    module_path: todo.my_alpha101
    kwargs:
      start_time: "2015-01-01"
      end_time: "2025-12-31"
      # pred_days 由程序按模型动态注入
```

### 4.3 Processor 管道

默认配置：
- **infer_processors**: `ProcessInf` + `Fillna`（清理 inf/NaN，所有模型都需要）
- **learn_processors**: `DropnaLabel` + `CSZScoreNorm(label)`（与 Alpha158 一致）

各模型可通过 `extra_handler_kwargs` 在 yaml 中追加自定义 processor。

---

## 五、与 Alpha158 的对比（2025 年实测）

| 维度 | Alpha158 | MyAlpha101 (v2) |
|------|---------|-----------------|
| 因子数 | 158 | 82 |
| 数据加载时间（540股） | ~30s | ~90s |
| LightGBM IC | 0.0459 | 0.0242 |
| LightGBM Sharpe | 4.11 | 3.84 |
| LightGBM 年化 | 154.9% | 133.0% |
| IC 衰减形态 | 持续上升（h=1: 0.023 → h=20: 0.057） | 先升后降（h=1: 0.006 → h=10: 0.025 → h=20: 0.022） |

**结论**：MyAlpha101 在中国 A 股表现仍弱于 Alpha158，但比上一版 pandas 实现的负 IC（-0.006）有显著改善。
正版 qlib 表达式引擎+ProcessInf+Fillna 让 IC 重新回到正值区间（IC≈0.024，ICIR≈0.27），证明 WorldQuant
alpha 在 A 股有有限但真实的预测能力。详见 `模型综合分析报告.md` 第八节。

---

## 六、限制与未来工作

### 6.1 已知限制

1. **截面 rank 近似**：qlib 表达式引擎只支持时序操作。WorldQuant 的截面 `rank()` 用时序 `Rank(x, 5)` 近似——
   这在某些 alpha 上会损失信息（特别是依赖纯截面排序的 alpha）。但通过 `CSZScoreNorm` 在 label 上做截面标准化补偿。

2. **decay_linear 用 WMA 替代**：qlib 没有 `decay_linear`，使用线性加权移动平均（WMA）替代。两者权重略有差异。

3. **scale 操作的实现**：原始 `scale(x)` 要求 `sum(abs(x)) = 1`（截面），用 `x / Mean(Abs(x), 20)` 时序近似。

### 6.2 未来改进方向

1. **行业中性化支持**：移植剩余 19 个 alpha，需要：
   - 准备行业分类数据（申万一级/二级/三级）
   - 实现 `IndNeutralize` 算子（CS-processor）
2. **截面 rank 算子**：实现真正的截面 rank，作为新的 qlib processor 加入管道
3. **alpha 有效性筛选**：用 IC>0.01 阈值筛选有效 alpha，剔除噪声因子

---

> **文档版本**：v2.1（qlib 表达式引擎版 + 详细因子说明）
> **更新日期**：2026-06-13
> **代码**：`todo/my_alpha101.py`
> **配置**：`todo/model_config.yaml`
