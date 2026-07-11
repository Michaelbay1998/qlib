# A股行情数据处理管道

从 [Tushare Pro](https://tushare.pro) 下载 A 股日线行情数据，标准化为 [Qlib](https://github.com/microsoft/qlib) 格式，并转换为 Qlib 二进制数据。

## 目录结构

```
handledata/
├── config/
│   └── config.yaml          # 配置文件（token、路径、参数）
├── src/
│   ├── __init__.py
│   ├── config_loader.py     # 配置加载（YAML + 环境变量）
│   ├── code_utils.py        # 股票代码格式转换
│   ├── rate_limiter.py      # API 速率限制
│   ├── downloader.py        # Tushare 数据下载
│   ├── normalizer.py        # Qlib 格式标准化
│   ├── dumper.py            # Qlib 二进制转储
│   └── pipeline.py          # 流水线控制器
├── main.py                  # CLI 入口
├── requirements.txt
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install tushare pyyaml
```

### 2. 配置 Tushare Token

在 [Tushare 官网](https://tushare.pro) 注册并获取 API token：

```bash
# Linux / macOS
export TUSHARE_TOKEN="your_token_here"

# Windows PowerShell
$env:TUSHARE_TOKEN="your_token_here"
```

### 3. 修改配置文件

编辑 `config/config.yaml`，设置正确的路径：

```yaml
paths:
  data_root: "./data"                        # 中间数据存放目录
  qlib_dir: "../qlib/qlib_data/cn_data"      # Qlib 二进制数据目标目录
```

### 4. 运行

程序只接受一个命令 `python main.py`，所有操作模式在 `config/config.yaml` 中切换：

```bash
cd handledata/
python main.py
```

#### 运行模式

编辑 `config/config.yaml` 中的 `mode` 字段选择操作：

| mode | 说明 | 适用场景 |
|------|------|----------|
| `"initial"` | 全量流水线：下载 → 标准化 → 二进制 | 首次构建数据 |
| `"incremental"` | 增量流水线：下载新数据 → 对齐 → 追加 | 每日定时更新 |
| `"download"` | 仅下载：从 Tushare 拉取原始 CSV | 调试下载环节 |
| `"normalize"` | 仅标准化：raw CSV → Qlib 格式 CSV | 单独调整标准化参数 |
| `"dump"` | 仅转二进制：normalized CSV → .day.bin | 单独重建二进制 |

**首次运行（全量）：**

设置 `mode: "initial"`，然后：

```bash
python main.py
```

**增量更新（每日）：**

设置 `mode: "incremental"`，然后：

```bash
python main.py
```

## 数据流

```
Tushare pro_bar(qfq, adjfactor=True)
  │
  ▼
raw/{symbol}.csv              ← 原始 CSV（每只股票一个文件）
  字段: ts_code, trade_date, open, high, low, close,
        vol, amount, adj_factor, vwap, pct_chg, adjclose
  │
  ▼
QlibNormalizer                ← 标准化处理
  1. adjusted_price: factor = adjclose/close, prices *= factor
  2. _manual_adj_data: close 首日归一化为 1.0
  │
  ▼
normalized/{symbol}.csv       ← Qlib 格式 CSV
  字段: symbol, date, open, high, low, close,
        adjclose, factor, volume, amount, vwap, change
  │
  ▼
DumpDataAll / DumpDataUpdate  ← 二进制转换
  │
  ▼
qlib_data/cn_data/
  ├── calendars/day.txt       ← 交易日历
  ├── instruments/all.txt     ← 股票清单
  └── features/{symbol}/
      ├── close.day.bin       ← 复权后收市价（首日=1）
      ├── open.day.bin
      ├── high.day.bin
      ├── low.day.bin
      ├── volume.day.bin
      ├── amount.day.bin
      ├── vwap.day.bin
      ├── factor.day.bin      ← 复权因子（常数）
      ├── change.day.bin      ← 涨跌幅（比值）
      └── adjclose.day.bin    ← 实际历史收市价
```

## Qlib 数据格式说明

### 价格标准化（前复权 + 首日归一化）

Qlib 对行情数据做了两层处理：

**第一层：前复权（Forward Adjustment）**

与股票分红、拆股等事件相关。前复权使历史价格与最新价格可比。
通过 `factor = adjclose / close` 计算复权因子，计算方式：
- 所有价格（open、high、low、close、vwap）× factor
- 成交量（volume）÷ factor

**第二层：首日归一化（First-Day Normalization）**

将所有价格除以第一天的收市价，使第一天的 close = 1.0。
- 所有价格（open、high、low、close、vwap）÷ 首日 close
- 成交量（volume）× 首日 close
- adjclose 保持不变（存储实际历史价格）

### 字段说明

| 字段 | 说明 | 示例 |
|------|------|------|
| `close` | 标准化收市价 | 首日=1.0，后续按比例变化 |
| `open/high/low` | 标准化开/高/低价 | 与 close 同比例 |
| `adjclose` | 实际历史收市价（复原后） | 58.35（上市首日实际价格） |
| `factor` | 标准化价格→实际价格转换因子 | constant = 1/first_adjclose |
| `volume` | 标准化成交量 | vol × first_close |
| `amount` | 标准化成交额 | amount / first_close |
| `vwap` | 标准化均价 | 与 close 同比例 |
| `change` | 涨跌幅（比值） | 0.10 表示涨 10% |

### 价格还原公式

要获取实际历史价格：

```
实际价格 = Qlib标准化价格 / factor
实际成交量 = Qlib标准化成交量 / first_close
```

或者直接用 `adjclose` 字段，它记录了未经标准化的实际历史收市价。

### 为什么首日归一化为 1？

1. **跨股票可比**：所有股票从 1 开始，可以直接比较相对涨幅
2. **机器学习友好**：数值在 1 附近，避免梯度爆炸/消失
3. **可逆性**：通过 factor 字段可以还原真实价格

## 数据源

- **行情数据**：Tushare Pro `pro_bar` 接口，前复权（qfq）模式
- **股票列表**：Tushare Pro `stock_basic` 接口，获取全部上市股票
- **VWAP 计算**：`(成交额 × 1000) / (成交量 × 100)`
- **复权收市价**：`close × adj_factor`

## 配置文件说明

| 配置项 | 类型 | 说明 |
|--------|------|------|
| `tushare.token` | string | Tushare API token（支持 `${TUSHARE_TOKEN}` 环境变量） |
| `mode` | string | `"initial"` 全量 / `"incremental"` 增量 |
| `date_range.start` | string | 全量下载起始日期（仅 initial 模式） |
| `date_range.end` | string | 全量下载结束日期（null = 今天） |
| `paths.data_root` | string | 中间数据 (raw/normalized) 存放目录 |
| `paths.qlib_dir` | string | Qlib 二进制数据目标目录 |
| `download.max_workers` | int | 并发下载线程数（建议 ≤2） |
| `download.requests_per_minute` | int | API 速率限制（Tushare 免费版 ~800/min） |
| `normalize.max_workers` | int | 标准化并发进程数 |
| `dump.max_workers` | int | 二进制转储并发进程数 |

## 注意事项

1. **Tushare 积分**：`pro_bar` 接口需要 Tushare 积分。免费注册可获得基础积分，足够日线数据下载。
2. **下载耗时**：全量下载约 5000 只股票 × 20 年数据，预计需要数小时，请耐心等待。
3. **网络环境**：国内网络直接访问 Tushare API 通常稳定。如遇超时，可适当增加 `retry_count` 和 `retry_delay`。
4. **增量更新时机**：建议在每日收盘后（15:30 之后）运行，确保当日数据已入库。
5. **Windows 兼容性**：本程序使用 `ProcessPoolExecutor`，Windows 下需在 `if __name__ == "__main__"` 保护下运行（已内置在 `main.py` 中）。
6. **断点续传**：数据按股票分别存储为独立 CSV 文件，中断后重新运行会自动覆盖已有文件。
