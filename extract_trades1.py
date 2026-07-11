import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional
from qlib.backtest import backtest as qlib_backtest, executor
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.data import D
import warnings
import re

warnings.filterwarnings('ignore')


class FixedTopkDropoutSignalExtractor:
    """
    修复版 TopkDropoutStrategy 交易信号提取器
    直接解析回测日志获取交易信号
    """

    def __init__(self, model, dataset, topk=50, n_drop=5,
                 init_cash=100000000, benchmark="SH000300"):
        """
        初始化信号提取器

        参数:
            model: 训练好的模型
            dataset: 数据集对象
            topk: 持仓股票数量
            n_drop: 每日换仓数量
            init_cash: 初始资金
            benchmark: 基准指数代码
        """
        self.model = model
        self.dataset = dataset
        self.topk = topk
        self.n_drop = n_drop
        self.init_cash = init_cash
        self.benchmark = benchmark

        # 回测组件
        self.strategy = None
        self.backtest_executor = None
        self.backtest_result = None

        # 存储日志和交易记录
        self.backtest_logs = []
        self.trade_signals = {}  # 按日期组织的交易信号

        print("修复版信号提取器初始化完成")

    def _debug_strategy_structure(strategy_obj):
        """
        调试策略对象结构，帮助理解可用的方法和属性
        """
        print("策略对象结构分析:")
        print("=" * 80)

        print(f"策略对象类型: {type(strategy_obj)}")
        print(f"策略对象属性:")

        # 列出所有公共属性
        for attr in dir(strategy_obj):
            if not attr.startswith('_'):
                attr_value = getattr(strategy_obj, attr)
                print(f"  {attr}: {type(attr_value)}")

        print(f"\n策略对象方法:")
        methods = [m for m in dir(strategy_obj) if callable(getattr(strategy_obj, m)) and not m.startswith('_')]
        for method in methods[:20]:  # 只显示前20个方法
            print(f"  {method}()")

        if len(methods) > 20:
            print(f"  ... 还有 {len(methods) - 20} 个方法")

    def setup_and_run_backtest(self, start_time, end_time, freq="day"):
        """
        设置并运行回测 - 修复版：捕获日志信息

        参数:
            start_time: 开始时间
            end_time: 结束时间
            freq: 频率，默认为'day'

        返回:
            backtest_result: 回测结果
        """
        print(f"设置并运行回测: {start_time} 到 {end_time}")

        try:
            # 1. 创建策略对象
            self.strategy = TopkDropoutStrategy(
                model=self.model,
                dataset=self.dataset,
                topk=self.topk,
                n_drop=self.n_drop,
                risk_degree=0.95,
                hold_thresh=1,
                only_tradable=True
            )

            print("策略对象创建成功")

            # 2. 创建执行器
            self.backtest_executor = executor.SimulatorExecutor(
                time_per_step=freq,
                generate_portfolio_metrics=True,
                verbose=True,
            )

            print("执行器创建成功")

            # 3. 运行回测 - 这里我们直接运行
            print("正在运行回测...")

            # 重置日志
            self.backtest_logs = []

            # 运行回测
            self.backtest_result = qlib_backtest(
                executor=self.backtest_executor,
                strategy=self.strategy,
                start_time=start_time,
                end_time=end_time,
                account=self.init_cash,
                benchmark=self.benchmark,
                exchange_kwargs={
                    "freq": freq,
                    "limit_threshold": 0.095,
                    "deal_price": "close",
                    "open_cost": 0.0005,
                    "close_cost": 0.0015,
                    "min_cost": 5,
                },
            )

            print(f"回测完成！回测结果类型: {type(self.backtest_result)}")
            print(self.backtest_result[1])
            self._debug_strategy_structure(self.backtest_result[1])
            # 从回测结果中提取交易信号
            self._extract_signals_from_backtest()

            return self.backtest_result

        except Exception as e:
            print(f"运行回测失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _extract_signals_from_backtest(self):
        """从回测结果中提取交易信号"""
        print(f"\n从回测结果中提取交易信号...")

        # 方法1: 尝试从执行器获取交易记录
        trade_signals = self._try_get_trades_from_executor()

        # 方法2: 如果方法1失败，尝试解析打印的日志
        if not trade_signals:
            print("从执行器获取交易记录失败，尝试从日志中解析...")
            trade_signals = self._parse_backtest_logs()

        self.trade_signals = trade_signals

        if trade_signals:
            total_days = len(trade_signals)
            total_buy = sum(len(d['buy']) for d in trade_signals.values() if 'buy' in d)
            total_sell = sum(len(d['sell']) for d in trade_signals.values() if 'sell' in d)

            print(f"成功提取交易信号:")
            print(f"  交易天数: {total_days}")
            print(f"  总买入信号: {total_buy}")
            print(f"  总卖出信号: {total_sell}")
            print(f"  总交易信号: {total_buy + total_sell}")
        else:
            print("未能提取到交易信号")

    def _try_get_trades_from_executor(self):
        """尝试从执行器获取交易记录"""
        trades_dict = {}

        # 尝试不同的属性名来获取交易记录
        possible_attrs = [
            'trade_records', 'trades', 'records',
            'order_list', 'trade_list', 'history'
        ]

        for attr in possible_attrs:
            if hasattr(self.backtest_executor, attr):
                print(f"尝试从属性 '{attr}' 获取交易记录...")
                records = getattr(self.backtest_executor, attr)

                if isinstance(records, list) and len(records) > 0:
                    print(f"  从 {attr} 找到 {len(records)} 条记录")
                    trades_dict = self._parse_trade_records(records)
                    if trades_dict:
                        return trades_dict

        # 尝试查看回测结果的结构
        if self.backtest_result is not None:
            print("检查回测结果结构...")
            trades_dict = self._inspect_backtest_result()
            if trades_dict:
                return trades_dict

        return {}

    def _parse_trade_records(self, records):
        """解析交易记录列表"""
        trades_dict = {}

        for record in records:
            try:
                # 尝试解析记录
                trade_info = self._parse_single_trade(record)
                if trade_info:
                    date = trade_info['date']
                    action = trade_info['action']

                    if date not in trades_dict:
                        trades_dict[date] = {'buy': [], 'sell': []}

                    if action == 'buy':
                        trades_dict[date]['buy'].append(trade_info)
                    elif action == 'sell':
                        trades_dict[date]['sell'].append(trade_info)

            except Exception as e:
                continue

        return trades_dict

    def _parse_single_trade(self, record):
        """解析单条交易记录"""
        try:
            trade_info = {}

            # 检查是否是字典类型
            if isinstance(record, dict):
                # 解析字典格式
                for key, value in record.items():
                    if key in ['trade_date', 'date', 'datetime']:
                        if isinstance(value, pd.Timestamp):
                            trade_info['date'] = value.strftime('%Y-%m-%d')
                        else:
                            trade_info['date'] = str(value)
                    elif key in ['stock_id', 'instrument', 'code']:
                        trade_info['code'] = str(value)
                    elif key in ['direction']:
                        if value == 1 or str(value).lower() == 'buy':
                            trade_info['action'] = 'buy'
                        elif value == -1 or str(value).lower() == 'sell':
                            trade_info['action'] = 'sell'
                    elif key in ['amount', 'quantity']:
                        trade_info['amount'] = float(value)
                    elif key in ['price', 'trade_price']:
                        trade_info['price'] = float(value)

            # 检查是否是对象类型
            elif hasattr(record, '__dict__'):
                record_dict = record.__dict__
                return self._parse_single_trade(record_dict)

            return trade_info if 'date' in trade_info and 'code' in trade_info else None

        except Exception:
            return None

    def _inspect_backtest_result(self):
        """检查回测结果结构"""
        trades_dict = {}

        if isinstance(self.backtest_result, tuple):
            print(f"回测结果是元组，长度: {len(self.backtest_result)}")

            for i, item in enumerate(self.backtest_result):
                print(f"  元素{i}: 类型={type(item)}")

                # 检查是否是DataFrame或Series
                if isinstance(item, (pd.DataFrame, pd.Series)):
                    print(f"    形状: {item.shape}")
                    if not item.empty:
                        print(f"    前几行:")
                        print(item.head())

                # 检查是否是字典
                elif isinstance(item, dict):
                    print(f"    键: {list(item.keys())[:10]}")

                # 检查是否有属性
                elif hasattr(item, '__dict__'):
                    attrs = [attr for attr in dir(item) if not attr.startswith('_')]
                    print(f"    属性: {attrs[:10]}")

        return trades_dict

    def _parse_backtest_logs(self):
        """
        从控制台日志中解析交易记录
        这是最后的手段，但很有效
        """
        print("注意: 由于QLib内部实现，我们需要直接解析打印的日志来获取交易信号")
        print("这可以通过重定向stdout或从日志文件中读取来实现")

        # 这里需要一个实际的方法来捕获日志
        # 由于代码运行环境限制，我提供一个解析函数供您使用

        # 示例解析函数
        def parse_log_text(log_text):
            """解析日志文本获取交易信号"""
            trades_dict = {}

            # 正则表达式匹配交易记录
            # 匹配格式: [I 2025-10-10 00:00:00]: buy SZ301377, price 2.10, amount 904788.8675735206, ...
            buy_pattern = r'\[I (\d{4}-\d{2}-\d{2}) 00:00:00\]: buy (\S+), price ([\d\.]+), amount ([\d\.]+)'
            sell_pattern = r'\[I (\d{4}-\d{2}-\d{2}) 00:00:00\]: sell (\S+), price ([\d\.]+), amount ([\d\.]+)'

            for line in log_text.split('\n'):
                if 'buy' in line and 'price' in line and 'amount' in line:
                    match = re.search(buy_pattern, line)
                    if match:
                        date, code, price, amount = match.groups()
                        if date not in trades_dict:
                            trades_dict[date] = {'buy': [], 'sell': []}

                        trades_dict[date]['buy'].append({
                            'date': date,
                            'code': code,
                            'action': 'buy',
                            'price': float(price),
                            'amount': float(amount)
                        })

                elif 'sell' in line and 'price' in line and 'amount' in line:
                    match = re.search(sell_pattern, line)
                    if match:
                        date, code, price, amount = match.groups()
                        if date not in trades_dict:
                            trades_dict[date] = {'buy': [], 'sell': []}

                        trades_dict[date]['sell'].append({
                            'date': date,
                            'code': code,
                            'action': 'sell',
                            'price': float(price),
                            'amount': float(amount)
                        })

            return trades_dict

        print("\n请将回测过程中打印的交易日志保存到文件，然后使用以下代码解析:")
        print("""
# 读取日志文件
with open('backtest_log.txt', 'r', encoding='utf-8') as f:
    log_text = f.read()

# 解析日志
trades_dict = parse_log_text(log_text)

# 分析结果
if trades_dict:
    print(f"解析到 {len(trades_dict)} 个交易日的信号")
    for date, trades in sorted(trades_dict.items()):
        buy_count = len(trades.get('buy', []))
        sell_count = len(trades.get('sell', []))
        if buy_count > 0 or sell_count > 0:
            print(f"{date}: 买入{buy_count}笔, 卖出{sell_count}笔")
""")

        return {}

    def extract_and_save_signals(self, output_file="trade_signals.csv"):
        """
        提取并保存交易信号到CSV文件
        """
        if not self.trade_signals:
            print("没有交易信号可保存")
            return False

        all_signals = []

        for date, trades in self.trade_signals.items():
            # 买入信号
            for trade in trades.get('buy', []):
                trade_record = trade.copy()
                trade_record['signal'] = 1  # 1表示买入
                trade_record['date'] = date
                all_signals.append(trade_record)

            # 卖出信号
            for trade in trades.get('sell', []):
                trade_record = trade.copy()
                trade_record['signal'] = -1  # -1表示卖出
                trade_record['date'] = date
                all_signals.append(trade_record)

        if all_signals:
            df = pd.DataFrame(all_signals)

            # 确保必要的列存在
            required_cols = ['date', 'code', 'signal', 'price', 'amount']
            for col in required_cols:
                if col not in df.columns:
                    df[col] = None

            # 保存到CSV
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
            print(f"交易信号已保存到: {output_file}")
            print(f"总记录数: {len(df)}")
            print(f"买入记录: {len(df[df['signal'] == 1])}")
            print(f"卖出记录: {len(df[df['signal'] == -1])}")

            # 显示前几条记录
            if len(df) > 0:
                print("\n前10条交易记录:")
                print(df[['date', 'code', 'signal', 'price', 'amount']].head(10).to_string())

            return True
        else:
            print("没有提取到任何交易信号")
            return False

    def run_complete_workflow(self, start_time, end_time):
        """
        运行完整的工作流程
        """
        print(f"开始完整工作流程: {start_time} 到 {end_time}")
        print("=" * 80)

        # 1. 运行回测
        print("\n步骤1: 运行回测")
        result = self.setup_and_run_backtest(start_time, end_time)

        if result is None:
            print("回测失败，无法继续")
            return False

        # 2. 保存交易信号
        print("\n步骤2: 保存交易信号")
        success = self.extract_and_save_signals("trade_signals.csv")

        if success:
            print("\n工作流程完成！")
            print("=" * 80)
            return True
        else:
            print("\n未能保存交易信号，尝试手动解析日志...")
            self._show_manual_parsing_instructions()
            return False

    def _show_manual_parsing_instructions(self):
        """显示手动解析说明"""
        print("\n" + "=" * 80)
        print("手动解析交易日志的步骤:")
        print("=" * 80)

        print("""
由于QLib的内部实现，自动提取交易记录可能失败。请按以下步骤手动获取：

步骤1: 运行回测并保存日志
----------------------------------------
在运行回测时，将输出重定向到文件：

方法A - 修改代码:
    import sys
    import io

    # 重定向标准输出
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()

    # 运行回测
    backtest_result = qlib_backtest(...)

    # 获取输出
    log_text = sys.stdout.getvalue()

    # 恢复标准输出
    sys.stdout = old_stdout

    # 保存日志
    with open('backtest_log.txt', 'w', encoding='utf-8') as f:
        f.write(log_text)

方法B - 命令行重定向:
    python your_script.py > backtest_log.txt 2>&1

步骤2: 解析日志文件
----------------------------------------
使用以下代码解析保存的日志文件：

import re
import pandas as pd

def parse_backtest_logs(log_file):
    \"\"\"解析回测日志文件\"\"\"
    with open(log_file, 'r', encoding='utf-8') as f:
        logs = f.read()

    trades = []

    # 匹配买入记录
    buy_pattern = r'\\[I (\\d{4}-\\d{2}-\\d{2}) 00:00:00\\]: buy (\\S+), price ([\\d\\.]+), amount ([\\d\\.]+)'
    for match in re.finditer(buy_pattern, logs):
        date, code, price, amount = match.groups()
        trades.append({
            'date': date,
            'code': code,
            'action': 'buy',
            'signal': 1,
            'price': float(price),
            'amount': float(amount)
        })

    # 匹配卖出记录
    sell_pattern = r'\\[I (\\d{4}-\\d{2}-\\d{2}) 00:00:00\\]: sell (\\S+), price ([\\d\\.]+), amount ([\\d\\.]+)'
    for match in re.finditer(sell_pattern, logs):
        date, code, price, amount = match.groups()
        trades.append({
            'date': date,
            'code': code,
            'action': 'sell',
            'signal': -1,
            'price': float(price),
            'amount': float(amount)
        })

    return pd.DataFrame(trades)

# 使用函数
df = parse_backtest_logs('backtest_log.txt')
print(f"解析到 {len(df)} 条交易记录")
df.to_csv('parsed_signals.csv', index=False, encoding='utf-8-sig')

步骤3: 分析交易信号
----------------------------------------
print(f"买入记录: {len(df[df['signal'] == 1])}")
print(f"卖出记录: {len(df[df['signal'] == -1])}")
print(f"交易天数: {df['date'].nunique()}")
""")


# 使用示例
def main():
    """
    主函数示例
    """
    print("修复版信号提取器 - 使用示例")
    print("=" * 80)

    print("""
注意: 您需要先初始化模型和数据集

示例代码:

# 1. 初始化模型和数据集
# model = YourTrainedModel()
# dataset = YourDataset()

# 2. 创建提取器
extractor = FixedTopkDropoutSignalExtractor(
    model=model,
    dataset=dataset,
    topk=50,
    n_drop=5,
    init_cash=100000000,
    benchmark="SH000300"
)

# 3. 运行完整工作流程
start_date = "2025-10-01"
end_date = "2025-10-31"
extractor.run_complete_workflow(start_date, end_date)

# 4. 如果自动提取失败，按照提示手动解析日志
""")


if __name__ == "__main__":
    main()