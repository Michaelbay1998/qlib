import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional, Union
from qlib.backtest import backtest as qlib_backtest, executor
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.data import D
import warnings
import copy
import sys
import io
import re
import os

warnings.filterwarnings('ignore')


class TopkDropoutStrategyWithSignalExtraction(TopkDropoutStrategy):
    """
    增强版 TopkDropoutStrategy，能够记录策略信号和实际交易明细
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # 用于记录策略信号
        self.strategy_signals = {
            'buy_orders': [],
            'sell_orders': [],
            'trade_decisions': {}
        }

        # 用于记录实际交易
        self.actual_trades = {
            'executed_buy': [],
            'executed_sell': [],
            'trade_details': {}
        }

        # 持仓跟踪
        self.position_history = []

    def generate_trade_decision(self, execute_result=None):
        trade_decision = super().generate_trade_decision(execute_result)

        # 获取当前交易日
        trade_step = self.trade_calendar.get_trade_step()
        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        trade_date = trade_start_time.strftime('%Y-%m-%d')

        # 解析交易决策中的订单
        if hasattr(trade_decision, 'order_list'):
            orders = trade_decision.order_list

            # 记录策略信号
            buy_orders = []
            sell_orders = []

            for order in orders:
                order_info = self._parse_order_to_dict(order)
                order_info['trade_date'] = trade_date
                order_info['is_strategy_signal'] = True

                if order.direction == order.BUY:
                    buy_orders.append(order_info)
                    self.strategy_signals['buy_orders'].append(order_info)
                elif order.direction == order.SELL:
                    sell_orders.append(order_info)
                    self.strategy_signals['sell_orders'].append(order_info)

            # 记录每日交易决策
            self.strategy_signals['trade_decisions'][trade_date] = {
                'date': trade_date,
                'buy_orders': buy_orders,
                'sell_orders': sell_orders,
                'total_buy': len(buy_orders),
                'total_sell': len(sell_orders),
                'trade_decision_obj': trade_decision
            }

        return trade_decision

    def _parse_order_to_dict(self, order):
        """
        解析订单对象为字典，确保买入和卖出订单都有相同的字段
        """
        # 基础字段
        order_dict = {
            'stock_id': order.stock_id,
            'direction': order.direction,
            'amount': order.amount,
            'start_time': order.start_time,
            'end_time': order.end_time,
            'price': None,
            'factor': None,
            'trade_price': None,
            'order_type': None,
            'status': None
        }

        # 尝试获取更多信息
        for attr in ['price', 'factor', 'trade_price', 'order_type', 'status', 'order_id', 'position_id']:
            try:
                if hasattr(order, attr):
                    value = getattr(order, attr)
                    # 处理特殊情况
                    if value is not None and not isinstance(value, (str, int, float, bool)):
                        # 如果是对象，尝试转换为字符串或简单类型
                        if hasattr(value, '__str__'):
                            value = str(value)
                    order_dict[attr] = value
            except:
                order_dict[attr] = None

        # 特别处理买入订单的factor字段
        # 买入订单可能没有factor属性，或者factor为None
        if order.direction == order.BUY and order_dict['factor'] is None:
            # 对于买入订单，factor通常为1.0（表示不调整）
            order_dict['factor'] = 1.0
        elif order.direction == order.SELL and order_dict['factor'] is None:
            # 对于卖出订单，如果没有factor，可能是持仓调整，设为1.0
            order_dict['factor'] = 1.0

        # 特殊处理price字段
        if order_dict['price'] is None and order_dict['trade_price'] is not None:
            order_dict['price'] = order_dict['trade_price']
        elif order_dict['price'] is None:
            # 如果没有价格信息，设为0
            order_dict['price'] = 0.0

        return order_dict

    def get_strategy_signals_df(self):
        """
        获取策略信号的DataFrame
        """
        all_signals = []

        # 买入信号
        for order in self.strategy_signals['buy_orders']:
            order_copy = order.copy()
            order_copy['signal_type'] = 'strategy_buy'
            order_copy['signal_direction'] = 1
            all_signals.append(order_copy)

        # 卖出信号
        for order in self.strategy_signals['sell_orders']:
            order_copy = order.copy()
            order_copy['signal_type'] = 'strategy_sell'
            order_copy['signal_direction'] = -1
            all_signals.append(order_copy)

        if not all_signals:
            return pd.DataFrame()

        df = pd.DataFrame(all_signals)

        # 确保所有记录都有factor字段
        if 'factor' not in df.columns:
            df['factor'] = None

        # 填充缺失的factor值
        df['factor'] = df['factor'].fillna(1.0)

        return df


class CompleteTradeAnalysis:
    """
    完整的交易分析类：运行回测、提取信号、保存结果
    """

    def __init__(self, model, dataset, topk=50, n_drop=5,
                 init_cash=100000000, benchmark="SH000300", output_dir="backtest_results"):
        """
        初始化分析器

        参数:
            model: 训练好的模型
            dataset: 数据集对象
            topk: 持仓股票数量
            n_drop: 每日换仓数量
            init_cash: 初始资金
            benchmark: 基准指数代码
            output_dir: 输出目录
        """
        self.model = model
        self.dataset = dataset
        self.topk = topk
        self.n_drop = n_drop
        self.init_cash = init_cash
        self.benchmark = benchmark
        self.output_dir = output_dir

        # 确保输出目录存在
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 回测组件
        self.strategy = None
        self.backtest_executor = None
        self.backtest_result = None
        self.backtest_logs = ""  # 用于存储回测日志

    def capture_backtest_logs(self, start_date, end_date):
        """
        捕获回测过程中的日志输出

        参数:
            start_date: 开始日期
            end_date: 结束日期
        """
        # 创建StringIO对象来捕获输出
        log_capture_string = io.StringIO()

        # 保存旧的stdout
        old_stdout = sys.stdout

        try:
            # 重定向stdout到StringIO
            sys.stdout = log_capture_string

            # 运行回测（所有输出将被捕获到StringIO）
            result = self._run_backtest_internal(start_date, end_date)

            # 获取捕获的日志
            self.backtest_logs = log_capture_string.getvalue()

            return result

        finally:
            # 恢复stdout
            sys.stdout = old_stdout

    def _run_backtest_internal(self, start_date, end_date):
        """
        内部方法：运行回测

        参数:
            start_date: 开始日期
            end_date: 结束日期
        """
        print(f"开始运行回测: {start_date} 到 {end_date}")

        # 创建增强版策略
        self.strategy = TopkDropoutStrategyWithSignalExtraction(
            model=self.model,
            dataset=self.dataset,
            topk=self.topk,
            n_drop=self.n_drop,
            risk_degree=0.95,
            hold_thresh=1,
            only_tradable=True
        )

        # 创建执行器
        self.backtest_executor = executor.SimulatorExecutor(
            time_per_step="day",
            generate_portfolio_metrics=True,
            verbose=True,
        )

        # 运行回测
        self.backtest_result = qlib_backtest(
            executor=self.backtest_executor,
            strategy=self.strategy,
            start_time=start_date,
            end_time=end_date,
            account=self.init_cash,
            benchmark=self.benchmark,
            exchange_kwargs={
                "freq": "day",
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
            },
        )

        print(f"回测完成！")
        return self.backtest_result

    def run_backtest(self, start_date="2025-10-01", end_date="2025-10-31"):
        """
        运行回测并捕获日志

        参数:
            start_date: 开始日期
            end_date: 结束日期

        返回:
            backtest_result: 回测结果
        """
        print(f"运行回测: {start_date} 到 {end_date}")
        print("=" * 80)

        # 运行回测并捕获日志
        result = self.capture_backtest_logs(start_date, end_date)

        # 保存日志到文件
        log_file = os.path.join(self.output_dir, 'backtest_logs.txt')
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(self.backtest_logs)

        print(f"回测日志已保存到: {log_file}")
        print(f"回测结果类型: {type(result)}")

        return result

    def parse_actual_trades_from_logs(self):
        """
        从日志中解析实际交易记录

        返回:
            DataFrame包含所有实际交易记录
        """
        if not self.backtest_logs:
            print("没有回测日志可用")
            return pd.DataFrame()

        print("解析回测日志中的实际交易记录...")

        actual_trades = []
        lines = self.backtest_logs.strip().split('\n')

        for line in lines:
            line = line.strip()

            # 跳过非交易行
            if not line.startswith('[I') or '00:00:00' not in line:
                continue

            # 解析交易行
            trade = self._parse_trade_line(line)
            if trade:
                actual_trades.append(trade)

        df = pd.DataFrame(actual_trades)
        print(f"解析到 {len(df)} 条实际交易记录")

        return df

    def _parse_trade_line(self, line):
        """解析交易行"""
        try:
            # 使用正则表达式匹配完整的交易记录
            # 格式: [I 2025-10-10 00:00:00]: buy SZ301377, price 2.10, amount 904788.8675735206, deal_amount 904788.8675735206, factor 0.030614877119660378, value 1896896.04, cash 98102155.51.
            pattern = r'\[I (\d{4}-\d{2}-\d{2}) 00:00:00\]: (\w+) (\S+), price ([\d\.]+), amount ([\d\.]+), deal_amount ([\d\.]+), factor ([\d\.]+), value ([\d\.]+), cash ([\d\.]+)\.'
            match = re.search(pattern, line)

            if not match:
                # 尝试匹配可能缺少某些字段的格式
                pattern2 = r'\[I (\d{4}-\d{2}-\d{2}) 00:00:00\]: (\w+) (\S+), price ([\d\.]+), amount ([\d\.]+),'
                match = re.search(pattern2, line)
                if not match:
                    return None

                # 基础匹配
                date_str, action, stock_id, price_str, amount_str = match.groups()

                # 尝试提取其他字段
                deal_amount = None
                factor = None
                value = None
                cash = None

                # 提取deal_amount
                deal_match = re.search(r'deal_amount ([\d\.]+)', line)
                if deal_match:
                    deal_amount = float(deal_match.group(1))

                # 提取factor
                factor_match = re.search(r'factor ([\d\.]+)', line)
                if factor_match:
                    factor = float(factor_match.group(1))

                # 提取value
                value_match = re.search(r'value ([\d\.]+)', line)
                if value_match:
                    value = float(value_match.group(1))

                # 提取cash
                cash_match = re.search(r'cash ([\d\.]+)', line)
                if cash_match:
                    cash = float(cash_match.group(1))
            else:
                # 完整匹配
                date_str, action, stock_id, price_str, amount_str, deal_amount_str, factor_str, value_str, cash_str = match.groups()

                deal_amount = float(deal_amount_str)
                factor = float(factor_str)
                value = float(value_str)
                cash = float(cash_str)

            # 解析基础数值
            price = float(price_str)
            amount = float(amount_str)

            # 确定方向
            direction = 1 if action.lower() == 'buy' else -1

            trade_record = {
                'trade_date': date_str,
                'stock_id': stock_id,
                'action': action.lower(),
                'direction': direction,
                'price': price,
                'amount': amount,
                'deal_amount': deal_amount,
                'factor': factor,
                'value': value,
                'cash': cash,
                'is_actual_trade': True,
                'is_strategy_signal': False
            }

            return trade_record

        except Exception as e:
            # 静默处理解析错误，只打印错误行
            print(f"解析行失败: {line[:100]}...")
            return None

    def analyze_and_save_results(self):
        """
        完整的分析流程：获取策略信号、实际交易，并保存结果
        """
        print("\n开始分析交易信号...")
        print("=" * 80)

        # 1. 获取策略信号
        print("1. 获取策略信号...")
        if self.strategy:
            try:
                strategy_df = self.strategy.get_strategy_signals_df()
                print(f"   策略信号数量: {len(strategy_df)}")

                # 检查factor字段
                if 'factor' in strategy_df.columns:
                    print(f"   factor字段统计:")
                    print(
                        f"     买入信号中factor非空值: {strategy_df[strategy_df['signal_type'] == 'strategy_buy']['factor'].notna().sum()}")
                    print(
                        f"     卖出信号中factor非空值: {strategy_df[strategy_df['signal_type'] == 'strategy_sell']['factor'].notna().sum()}")
                    print(
                        f"     买入信号中factor唯一值: {strategy_df[strategy_df['signal_type'] == 'strategy_buy']['factor'].unique()[:5]}")
                    print(
                        f"     卖出信号中factor唯一值: {strategy_df[strategy_df['signal_type'] == 'strategy_sell']['factor'].unique()[:5]}")

                    # 如果买入信号的factor为空，填充默认值1.0
                    buy_mask = strategy_df['signal_type'] == 'strategy_buy'
                    if strategy_df.loc[buy_mask, 'factor'].isna().any():
                        print(f"   检测到买入信号factor缺失，填充默认值1.0")
                        strategy_df.loc[buy_mask, 'factor'] = strategy_df.loc[buy_mask, 'factor'].fillna(1.0)

                # 保存策略信号
                strategy_file = os.path.join(self.output_dir, 'strategy_signals.csv')
                strategy_df.to_csv(strategy_file, index=False, encoding='utf-8-sig')
                print(f"   策略信号已保存到: {strategy_file}")

                # 显示前几条记录
                if len(strategy_df) > 0:
                    print(f"   前5条策略信号:")
                    # 显示可用的列
                    available_cols = [col for col in
                                      ['stock_id', 'direction', 'amount', 'start_time', 'end_time', 'price', 'factor',
                                       'signal_type']
                                      if col in strategy_df.columns]
                    if available_cols:
                        print(strategy_df[available_cols].head(5).to_string())
            except Exception as e:
                print(f"   获取策略信号时出错: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("   策略对象未初始化")
            strategy_df = pd.DataFrame()

        # 2. 解析实际交易
        print("\n2. 解析实际交易...")
        actual_df = self.parse_actual_trades_from_logs()

        if not actual_df.empty:
            # 保存实际交易
            actual_file = os.path.join(self.output_dir, 'actual_trades.csv')
            actual_df.to_csv(actual_file, index=False, encoding='utf-8-sig')
            print(f"   实际交易已保存到: {actual_file}")

            # 显示前几条记录
            print(f"   前5条实际交易:")
            available_cols = [col for col in ['trade_date', 'stock_id', 'action', 'price', 'amount', 'value', 'cash']
                              if col in actual_df.columns]
            if available_cols:
                print(actual_df[available_cols].head(5).to_string())
        else:
            print("   没有解析到实际交易")

        # 3. 创建对比报告（如果有数据）
        print("\n3. 创建对比报告...")
        if not strategy_df.empty and not actual_df.empty:
            try:
                comparison_df = self.create_comparison_report(strategy_df, actual_df)
                comparison_file = os.path.join(self.output_dir, 'comparison_report.csv')
                comparison_df.to_csv(comparison_file, index=False, encoding='utf-8-sig')
                print(f"   对比报告已保存到: {comparison_file}")

                # 显示对比报告
                print(f"   对比报告摘要:")
                available_cols = [col for col in ['date', 'strategy_buy_count', 'actual_buy_count',
                                                  'strategy_sell_count', 'actual_sell_count']
                                  if col in comparison_df.columns]
                if available_cols:
                    print(comparison_df[available_cols].head(10).to_string())
            except Exception as e:
                print(f"   创建对比报告时出错: {e}")

        # 4. 分析策略表现
        print("\n4. 分析策略表现...")
        self.analyze_strategy_performance()

        # 5. 生成汇总统计
        print("\n5. 生成汇总统计...")
        self.generate_summary_statistics(strategy_df, actual_df)

        print("\n" + "=" * 80)
        print("分析完成!")
        print("=" * 80)

    def create_comparison_report(self, strategy_df, actual_df):
        """创建策略信号与实际交易的对比报告"""
        comparison_data = []

        # 获取所有日期
        strategy_dates = []
        actual_dates = []

        if not strategy_df.empty and 'trade_date' in strategy_df.columns:
            strategy_dates = strategy_df['trade_date'].unique()

        if not actual_df.empty and 'trade_date' in actual_df.columns:
            actual_dates = actual_df['trade_date'].unique()

        all_dates = sorted(set(list(strategy_dates) + list(actual_dates)))

        for date in all_dates:
            # 当日策略信号
            strategy_buy = pd.DataFrame()
            strategy_sell = pd.DataFrame()
            strategy_buy_stocks = set()
            strategy_sell_stocks = set()

            if not strategy_df.empty and 'trade_date' in strategy_df.columns:
                date_strategy = strategy_df[strategy_df['trade_date'] == date]
                if not date_strategy.empty:
                    if 'signal_direction' in date_strategy.columns:
                        strategy_buy = date_strategy[date_strategy['signal_direction'] == 1]
                        strategy_sell = date_strategy[date_strategy['signal_direction'] == -1]

                    if 'stock_id' in strategy_buy.columns:
                        strategy_buy_stocks = set(strategy_buy['stock_id'].unique())
                    if 'stock_id' in strategy_sell.columns:
                        strategy_sell_stocks = set(strategy_sell['stock_id'].unique())

            # 当日实际交易
            actual_buy = pd.DataFrame()
            actual_sell = pd.DataFrame()
            actual_buy_stocks = set()
            actual_sell_stocks = set()

            if not actual_df.empty and 'trade_date' in actual_df.columns:
                date_actual = actual_df[actual_df['trade_date'] == date]
                if not date_actual.empty:
                    if 'direction' in date_actual.columns:
                        actual_buy = date_actual[date_actual['direction'] == 1]
                        actual_sell = date_actual[date_actual['direction'] == -1]

                    if 'stock_id' in actual_buy.columns:
                        actual_buy_stocks = set(actual_buy['stock_id'].unique())
                    if 'stock_id' in actual_sell.columns:
                        actual_sell_stocks = set(actual_sell['stock_id'].unique())

            # 计算匹配度
            matched_buy = strategy_buy_stocks.intersection(actual_buy_stocks)
            matched_sell = strategy_sell_stocks.intersection(actual_sell_stocks)

            # 未执行的策略信号
            not_executed_buy = strategy_buy_stocks - actual_buy_stocks
            not_executed_sell = strategy_sell_stocks - actual_sell_stocks

            # 意外交易（策略没有但实际执行了）
            unexpected_buy = actual_buy_stocks - strategy_buy_stocks
            unexpected_sell = actual_sell_stocks - strategy_sell_stocks

            comparison_data.append({
                'date': date,
                'strategy_buy_count': len(strategy_buy_stocks),
                'strategy_sell_count': len(strategy_sell_stocks),
                'actual_buy_count': len(actual_buy_stocks),
                'actual_sell_count': len(actual_sell_stocks),
                'matched_buy_count': len(matched_buy),
                'matched_sell_count': len(matched_sell),
                'not_executed_buy_count': len(not_executed_buy),
                'not_executed_sell_count': len(not_executed_sell),
                'unexpected_buy_count': len(unexpected_buy),
                'unexpected_sell_count': len(unexpected_sell),
                'execution_rate_buy': len(matched_buy) / len(strategy_buy_stocks) if len(
                    strategy_buy_stocks) > 0 else 0,
                'execution_rate_sell': len(matched_sell) / len(strategy_sell_stocks) if len(
                    strategy_sell_stocks) > 0 else 0,
                'strategy_buy_stocks': ','.join(sorted(strategy_buy_stocks)) if strategy_buy_stocks else '',
                'strategy_sell_stocks': ','.join(sorted(strategy_sell_stocks)) if strategy_sell_stocks else '',
                'actual_buy_stocks': ','.join(sorted(actual_buy_stocks)) if actual_buy_stocks else '',
                'actual_sell_stocks': ','.join(sorted(actual_sell_stocks)) if actual_sell_stocks else ''
            })

        return pd.DataFrame(comparison_data)

    def analyze_strategy_performance(self):
        """分析策略表现"""
        if self.backtest_result is None:
            print("   没有回测结果可分析")
            return

        print("   回测结果分析:")

        # 尝试获取投资组合指标
        try:
            if hasattr(self.backtest_result, 'portfolio_metrics'):
                portfolio = self.backtest_result.portfolio_metrics

                metrics = {
                    'total_return': '总收益率',
                    'annual_return': '年化收益率',
                    'sharpe_ratio': '夏普比率',
                    'max_drawdown': '最大回撤',
                    'volatility': '波动率',
                    'information_ratio': '信息比率'
                }

                for metric, name in metrics.items():
                    if hasattr(portfolio, metric):
                        value = getattr(portfolio, metric)
                        print(f"     {name}: {value:.4f}")
        except Exception as e:
            print(f"   分析回测结果时出错: {e}")

    def generate_summary_statistics(self, strategy_df, actual_df):
        """生成汇总统计"""
        print("   汇总统计:")

        # 策略信号统计
        if not strategy_df.empty:
            strategy_buy_count = len(
                strategy_df[
                    strategy_df['signal_type'] == 'strategy_buy']) if 'signal_type' in strategy_df.columns else 0
            strategy_sell_count = len(
                strategy_df[
                    strategy_df['signal_type'] == 'strategy_sell']) if 'signal_type' in strategy_df.columns else 0
            print(f"     策略信号: 买入{strategy_buy_count}条, 卖出{strategy_sell_count}条")

            # factor字段统计
            if 'factor' in strategy_df.columns:
                print(f"     买入信号factor统计:")
                buy_factors = strategy_df[strategy_df['signal_type'] == 'strategy_buy']['factor']
                print(f"       非空值: {buy_factors.notna().sum()}")
                if buy_factors.notna().any():
                    print(f"       均值: {buy_factors.mean():.4f}")
                    print(f"       最小值: {buy_factors.min():.4f}")
                    print(f"       最大值: {buy_factors.max():.4f}")

                print(f"     卖出信号factor统计:")
                sell_factors = strategy_df[strategy_df['signal_type'] == 'strategy_sell']['factor']
                print(f"       非空值: {sell_factors.notna().sum()}")
                if sell_factors.notna().any():
                    print(f"       均值: {sell_factors.mean():.4f}")
                    print(f"       最小值: {sell_factors.min():.4f}")
                    print(f"       最大值: {sell_factors.max():.4f}")

        # 实际交易统计
        if not actual_df.empty:
            actual_buy_count = len(actual_df[actual_df['direction'] == 1]) if 'direction' in actual_df.columns else 0
            actual_sell_count = len(actual_df[actual_df['direction'] == -1]) if 'direction' in actual_df.columns else 0

            # 计算总交易金额
            total_buy_value = actual_df[actual_df['direction'] == 1][
                'value'].sum() if 'value' in actual_df.columns else 0
            total_sell_value = actual_df[actual_df['direction'] == -1][
                'value'].sum() if 'value' in actual_df.columns else 0

            print(f"     实际交易: 买入{actual_buy_count}条, 卖出{actual_sell_count}条")
            print(f"     交易金额: 买入¥{total_buy_value:,.2f}, 卖出¥{total_sell_value:,.2f}")

            # 交易日期统计
            if 'trade_date' in actual_df.columns:
                trade_dates = actual_df['trade_date'].nunique()
                print(f"     交易天数: {trade_dates}")

            # 股票统计
            if 'stock_id' in actual_df.columns:
                unique_stocks = actual_df['stock_id'].nunique()
                print(f"     涉及股票: {unique_stocks}只")

    def run_complete_analysis(self, start_date, end_date):
        """
        运行完整的分析流程

        参数:
            start_date: 开始日期
            end_date: 结束日期
        """
        print(f"开始完整分析流程: {start_date} 到 {end_date}")
        print("=" * 80)

        # 1. 运行回测
        print("步骤1: 运行回测")
        self.run_backtest(start_date, end_date)

        # 2. 分析并保存结果
        print("\n步骤2: 分析并保存结果")
        self.analyze_and_save_results()


# 使用示例
def main():
    """
    主函数示例
    """
    print("交易信号提取与分析系统")
    print("=" * 80)

    # 获取用户输入的参数
    start_date = "2025-12-01"
    end_date = "2025-12-30"
    topk = 50
    n_drop = 5
    init_cash = 100000000
    benchmark = "SH000300"
    output_dir = "dat"

    print(f"\n回测参数:")
    print(f"  开始日期: {start_date}")
    print(f"  结束日期: {end_date}")
    print(f"  持仓股票数量: {topk}")
    print(f"  每日换仓数量: {n_drop}")
    print(f"  初始资金: ¥{init_cash:,.2f}")
    print(f"  基准指数: {benchmark}")
    print(f"  输出目录: {output_dir}")

    # 注意：这里需要您提供实际的model和dataset
    print("\n注意: 您需要提供实际的model和dataset")
    print("\n示例代码:")

    print(f"""
# 1. 导入您的模型和数据集
# from your_model import YourTrainedModel
# from your_dataset import YourDataset

# 2. 创建分析器
analyzer = CompleteTradeAnalysis(
    model=YourTrainedModel(),
    dataset=YourDataset(),
    topk={topk},
    n_drop={n_drop},
    init_cash={init_cash},
    benchmark="{benchmark}",
    output_dir="{output_dir}"
)

# 3. 运行完整分析
analyzer.run_complete_analysis(
    start_date="{start_date}",
    end_date="{end_date}"
)
""")

    # 询问是否运行虚拟模型测试
    answer = input("\n是否运行虚拟模型测试？(y/n): ")
    if answer.lower() == 'y':
        run_dummy_test(start_date, end_date, topk, n_drop, init_cash, benchmark, output_dir)
    else:
        print("\n请根据您的实际情况修改代码并运行。")


def run_dummy_test(start_date, end_date, topk, n_drop, init_cash, benchmark, output_dir):
    """
    使用虚拟模型运行测试
    """
    print("\n使用虚拟模型运行测试...")
    print("=" * 80)

    # 创建虚拟模型和数据集
    class DummyModel:
        def predict(self, dataset):
            # 返回随机预测分数
            import numpy as np
            instruments = dataset.get_instruments()
            dates = dataset.get_index()['datetime'].unique()

            predictions = {}
            for date in dates:
                date_str = pd.Timestamp(date).strftime('%Y-%m-%d')
                scores = np.random.randn(len(instruments))
                predictions[date_str] = pd.Series(scores, index=instruments)

            return predictions

    class DummyDataset:
        def __init__(self):
            self.instruments = ['SZ000001', 'SZ000002', 'SZ000004', 'SZ000005', 'SZ000006']

        def get_instruments(self):
            return self.instruments

        def get_index(self):
            dates = pd.date_range(start_date, end_date, freq='D')
            index_data = []
            for date in dates:
                for inst in self.instruments:
                    index_data.append({'datetime': date, 'instrument': inst})
            return pd.DataFrame(index_data)

    # 创建分析器
    analyzer = CompleteTradeAnalysis(
        model=DummyModel(),
        dataset=DummyDataset(),
        topk=min(topk, 3),  # 使用较小的topk便于测试
        n_drop=min(n_drop, 1),
        init_cash=1000000,
        benchmark=benchmark,
        output_dir=output_dir
    )

    # 运行完整分析
    analyzer.run_complete_analysis(start_date, end_date)

    print("\n测试完成！")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"程序运行出错: {e}")
        import traceback

        traceback.print_exc()
        print("\n请检查您的参数配置。")