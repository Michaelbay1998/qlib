import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional
from qlib.backtest import backtest as qlib_backtest, executor
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.data import D
import warnings

warnings.filterwarnings('ignore')


class TopkDropoutSignalExtractor:
    """
    TopkDropoutStrategy 交易信号提取器 - 修正参数版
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

        print("信号提取器初始化完成")

    def setup_and_run_backtest(self, start_time, end_time, freq="day"):
        """
        设置并运行回测 - 一站式解决方案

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

            # 2. 创建执行器 - 修正参数名
            self.backtest_executor = executor.SimulatorExecutor(
                time_per_step=freq,  # 注意：这里是time_per_step，不是freq
                generate_portfolio_metrics=True,
                verbose=True,
            )

            print("执行器创建成功")

            # 3. 运行回测
            print("正在运行回测...")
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

            # 分析回测结果
            self._analyze_backtest_result()

            return self.backtest_result

        except Exception as e:
            print(f"运行回测失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _analyze_backtest_result(self):
        """分析回测结果"""
        if self.backtest_result is None:
            print("没有回测结果可分析")
            return

        print(f"\n回测结果分析:")
        print(f"{'=' * 50}")

        try:
            # 尝试获取投资组合指标
            if hasattr(self.backtest_result, 'portfolio_metrics'):
                portfolio = self.backtest_result.portfolio_metrics
                print(f"投资组合指标可用")

                # 提取常见指标
                metrics_to_check = [
                    'total_return', 'annual_return', 'sharpe_ratio',
                    'max_drawdown', 'volatility', 'information_ratio'
                ]

                for metric in metrics_to_check:
                    if hasattr(portfolio, metric):
                        value = getattr(portfolio, metric)
                        print(f"  {metric}: {value:.4f}")

            # 尝试获取交易记录
            if hasattr(self.backtest_executor, 'trade_records'):
                trades = self.backtest_executor.trade_records
                if trades and len(trades) > 0:
                    print(f"交易记录数量: {len(trades)}")

                    # 按日期统计
                    trade_dates = {}
                    for trade in trades:
                        date = trade.get('trade_date', '未知')
                        if isinstance(date, pd.Timestamp):
                            date = date.strftime('%Y-%m-%d')

                        if date not in trade_dates:
                            trade_dates[date] = {'buy': 0, 'sell': 0}

                        direction = trade.get('direction', 0)
                        if direction == 1:
                            trade_dates[date]['buy'] += 1
                        elif direction == -1:
                            trade_dates[date]['sell'] += 1

                    print(f"交易天数: {len(trade_dates)}")

                    # 显示交易最多的几天
                    if trade_dates:
                        sorted_dates = sorted(trade_dates.items(),
                                              key=lambda x: x[1]['buy'] + x[1]['sell'],
                                              reverse=True)
                        print(f"交易最活跃的5天:")
                        for date, counts in sorted_dates[:5]:
                            total = counts['buy'] + counts['sell']
                            print(f"  {date}: 买入{counts['buy']}笔, 卖出{counts['sell']}笔, 总计{total}笔")
                else:
                    print(f"交易记录为空")

        except Exception as e:
            print(f"分析回测结果时出错: {e}")

    def extract_signals_from_executor(self):
        """
        从执行器的交易记录中提取信号

        返回:
            signals_dict: 按日期组织的交易信号字典
        """
        if self.backtest_executor is None:
            print("请先运行回测")
            return {}

        print(f"\n从执行器交易记录中提取信号...")

        signals_dict = {}

        try:
            # 检查是否有交易记录
            if not hasattr(self.backtest_executor, 'trade_records'):
                print("执行器没有trade_records属性")
                return {}

            trades = self.backtest_executor.trade_records

            if not trades or len(trades) == 0:
                print("交易记录为空")
                return {}

            print(f"找到 {len(trades)} 条交易记录")

            # 按日期分组
            for trade in trades:
                try:
                    # 获取交易日期
                    trade_date = trade.get('trade_date', '未知')
                    if isinstance(trade_date, pd.Timestamp):
                        trade_date = trade_date.strftime('%Y-%m-%d')

                    if trade_date not in signals_dict:
                        signals_dict[trade_date] = {
                            'trade_date': trade_date,
                            'buy_signals': [],
                            'sell_signals': [],
                            'buy_count': 0,
                            'sell_count': 0
                        }

                    # 解析交易记录
                    signal = self._parse_trade_record(trade)

                    if signal:
                        if signal['direction'] == 1:  # 买入
                            signals_dict[trade_date]['buy_signals'].append(signal)
                            signals_dict[trade_date]['buy_count'] += 1
                        elif signal['direction'] == -1:  # 卖出
                            signals_dict[trade_date]['sell_signals'].append(signal)
                            signals_dict[trade_date]['sell_count'] += 1

                except Exception as e:
                    print(f"  解析单条交易记录失败: {e}")

            print(f"成功提取 {len(signals_dict)} 个交易日的信号")

            # 统计信息
            if signals_dict:
                total_buy = sum(s['buy_count'] for s in signals_dict.values())
                total_sell = sum(s['sell_count'] for s in signals_dict.values())
                print(f"  总买入信号: {total_buy}")
                print(f"  总卖出信号: {total_sell}")
                print(f"  总交易信号: {total_buy + total_sell}")

            return signals_dict

        except Exception as e:
            print(f"从执行器提取信号失败: {e}")
            import traceback
            traceback.print_exc()
            return {}

    def _parse_trade_record(self, trade_record):
        """解析交易记录"""
        signal = {}

        try:
            # 股票代码
            for key in ['stock_id', 'instrument', 'code']:
                if key in trade_record:
                    signal['stock_id'] = trade_record[key]
                    break

            # 数量/金额
            for key in ['amount', 'quantity', 'position']:
                if key in trade_record:
                    signal['amount'] = trade_record[key]
                    break

            # 方向 (1=买入, -1=卖出)
            if 'direction' in trade_record:
                direction = trade_record['direction']
                if isinstance(direction, int):
                    signal['direction'] = direction
                elif isinstance(direction, str):
                    signal['direction'] = 1 if direction.lower() == 'buy' else -1

            # 价格
            for key in ['price', 'trade_price', 'deal_price']:
                if key in trade_record:
                    signal['price'] = trade_record[key]
                    break

            # 交易金额
            if 'amount' in signal and 'price' in signal:
                try:
                    signal['value'] = float(signal['amount']) * float(signal['price'])
                except:
                    pass

            # 交易时间
            if 'trade_date' in trade_record:
                trade_date = trade_record['trade_date']
                if isinstance(trade_date, pd.Timestamp):
                    signal['trade_date_str'] = trade_date.strftime('%Y-%m-%d')
                else:
                    signal['trade_date_str'] = str(trade_date)

            return signal

        except Exception as e:
            print(f"  解析交易记录失败: {e}")
            return {}

    def extract_signals_from_strategy(self, start_time, end_time):
        """
        从策略对象生成信号

        参数:
            start_time: 开始时间
            end_time: 结束时间

        返回:
            signals_dict: 按日期组织的交易信号字典
        """
        if self.strategy is None:
            print("策略对象未初始化")
            return {}

        print(f"\n从策略对象生成信号: {start_time} 到 {end_time}")

        # 获取交易日历
        trade_dates = self._get_trade_calendar(start_time, end_time)
        if not trade_dates:
            print("无法获取交易日历")
            return {}

        print(f"获取到 {len(trade_dates)} 个交易日")

        signals_dict = {}

        for i, trade_date in enumerate(trade_dates):
            try:
                if (i + 1) % 10 == 0 or i == len(trade_dates) - 1:
                    print(f"  处理第 {i + 1}/{len(trade_dates)} 个交易日: {trade_date}")

                # 生成交易决策
                trade_decision = self.strategy.generate_trade_decision(trade_date)

                if trade_decision:
                    # 解析交易决策
                    signals = self._parse_trade_decision(trade_decision, trade_date)
                    if signals:
                        signals_dict[trade_date] = signals
                else:
                    signals_dict[trade_date] = {
                        'trade_date': trade_date,
                        'buy_signals': [],
                        'sell_signals': [],
                        'buy_count': 0,
                        'sell_count': 0,
                        'note': '无交易决策'
                    }

            except Exception as e:
                print(f"  交易日 {trade_date} 处理失败: {e}")
                signals_dict[trade_date] = {
                    'trade_date': trade_date,
                    'buy_signals': [],
                    'sell_signals': [],
                    'buy_count': 0,
                    'sell_count': 0,
                    'error': str(e)
                }

        print(f"成功处理 {len(signals_dict)} 个交易日的信号")
        return signals_dict

    def _parse_trade_decision(self, trade_decision, trade_date):
        """解析交易决策对象"""
        signals = {
            'trade_date': trade_date,
            'buy_signals': [],
            'sell_signals': [],
            'buy_count': 0,
            'sell_count': 0
        }

        try:
            # 检查order_list
            if hasattr(trade_decision, 'order_list'):
                orders = trade_decision.order_list
                if orders and len(orders) > 0:
                    for order in orders:
                        order_info = self._parse_order_object(order)
                        if order_info:
                            if order_info.get('direction') == 1:
                                signals['buy_signals'].append(order_info)
                            elif order_info.get('direction') == -1:
                                signals['sell_signals'].append(order_info)

            # 检查buy_order_list和sell_order_list
            if hasattr(trade_decision, 'buy_order_list'):
                buy_orders = trade_decision.buy_order_list or []
                for order in buy_orders:
                    order_info = self._parse_order_object(order)
                    if order_info:
                        order_info['direction'] = 1
                        signals['buy_signals'].append(order_info)

            if hasattr(trade_decision, 'sell_order_list'):
                sell_orders = trade_decision.sell_order_list or []
                for order in sell_orders:
                    order_info = self._parse_order_object(order)
                    if order_info:
                        order_info['direction'] = -1
                        signals['sell_signals'].append(order_info)

            # 更新计数
            signals['buy_count'] = len(signals['buy_signals'])
            signals['sell_count'] = len(signals['sell_signals'])

        except Exception as e:
            print(f"  解析交易决策时出错: {e}")

        return signals

    def _parse_order_object(self, order):
        """解析订单对象"""
        order_info = {}

        try:
            # 股票代码
            for attr in ['stock_id', 'code', 'instrument']:
                if hasattr(order, attr):
                    order_info['stock_id'] = getattr(order, attr)
                    break

            # 数量
            for attr in ['amount', 'quantity', 'position', 'weight']:
                if hasattr(order, attr):
                    order_info['amount'] = getattr(order, attr)
                    break

            # 方向
            if hasattr(order, 'direction'):
                direction = getattr(order, 'direction')
                if isinstance(direction, int):
                    order_info['direction'] = direction
                elif isinstance(direction, str):
                    order_info['direction'] = 1 if direction.lower() == 'buy' else -1

            # 价格
            for attr in ['price', 'trade_price', 'deal_price']:
                if hasattr(order, attr):
                    order_info['price'] = getattr(order, attr)
                    break

        except Exception as e:
            print(f"  解析订单对象时出错: {e}")

        return order_info

    def _get_trade_calendar(self, start_date, end_date):
        """获取交易日历"""
        try:
            # 尝试从QLIB获取交易日历
            trade_dates = D.calendar(start_time=start_date, end_time=end_date)
            if trade_dates is not None and len(trade_dates) > 0:
                return [d.strftime('%Y-%m-%d') for d in trade_dates]
        except:
            pass

        # 如果无法获取，生成一个简单的日期范围（跳过周末）
        start = datetime.strptime(start_date, '%Y-%m-%d')
        end = datetime.strptime(end_date, '%Y-%m-%d')

        trade_dates = []
        current = start

        while current <= end:
            # 跳过周末 (0=周一, 6=周日)
            if current.weekday() < 5:
                trade_dates.append(current.strftime('%Y-%m-%d'))
            current += timedelta(days=1)

        return trade_dates

    def analyze_and_report_signals(self, signals_dict, source="未知"):
        """
        分析和报告交易信号

        参数:
            signals_dict: 交易信号字典
            source: 信号来源
        """
        if not signals_dict:
            print("没有信号可分析")
            return

        print(f"\n{'=' * 80}")
        print(f"交易信号分析报告 - 来源: {source}")
        print(f"{'=' * 80}")

        # 计算统计信息
        total_days = len(signals_dict)
        days_with_signals = sum(1 for s in signals_dict.values()
                                if s.get('buy_count', 0) > 0 or s.get('sell_count', 0) > 0)

        total_buy = sum(s.get('buy_count', 0) for s in signals_dict.values())
        total_sell = sum(s.get('sell_count', 0) for s in signals_dict.values())
        total_signals = total_buy + total_sell

        print(f"统计摘要:")
        print(f"  总交易日数: {total_days}")
        print(f"  有信号的交易日: {days_with_signals} ({days_with_signals / total_days * 100:.1f}%)")
        print(f"  总买入信号: {total_buy}")
        print(f"  总卖出信号: {total_sell}")
        print(f"  总交易信号: {total_signals}")

        if days_with_signals > 0:
            avg_signals = total_signals / days_with_signals
            print(f"  有信号日平均信号数: {avg_signals:.1f}")

        # 显示有信号的交易日
        if days_with_signals > 0:
            print(f"\n有信号的交易日:")
            print(f"{'日期':<12} {'买入':<6} {'卖出':<6} {'总计':<6}")
            print(f"{'-' * 40}")

            signal_days = [(date, s) for date, s in signals_dict.items()
                           if s.get('buy_count', 0) > 0 or s.get('sell_count', 0) > 0]
            signal_days.sort(key=lambda x: x[0])

            for date, signals in signal_days:
                buy_count = signals.get('buy_count', 0)
                sell_count = signals.get('sell_count', 0)
                print(f"{date:<12} {buy_count:<6} {sell_count:<6} {buy_count + sell_count:<6}")

        # 保存详细报告
        self._save_detailed_report(signals_dict, f"signals_report_{source}.csv")

    def _save_detailed_report(self, signals_dict, filename):
        """保存详细报告到CSV"""
        all_signals = []

        for date, signals in signals_dict.items():
            # 买入信号
            for order in signals.get('buy_signals', []):
                if isinstance(order, dict):
                    order_record = order.copy()
                    order_record['trade_date'] = date
                    order_record['direction'] = '买入'
                    all_signals.append(order_record)

            # 卖出信号
            for order in signals.get('sell_signals', []):
                if isinstance(order, dict):
                    order_record = order.copy()
                    order_record['trade_date'] = date
                    order_record['direction'] = '卖出'
                    all_signals.append(order_record)

        if all_signals:
            df = pd.DataFrame(all_signals)
            df.to_csv(filename, index=False, encoding='utf-8-sig')
            print(f"\n详细报告已保存到: {filename}")
            print(f"  总记录数: {len(df)}")

            # 显示前几行
            if len(df) > 0:
                print(f"\n前5条记录:")
                print(df.head().to_string())
        else:
            print("\n没有详细信号数据可保存")

    def run_complete_analysis(self, start_time, end_time):
        """
        运行完整的分析流程

        参数:
            start_time: 开始时间
            end_time: 结束时间
        """
        print(f"开始完整分析流程: {start_time} 到 {end_time}")
        print(f"{'=' * 80}")

        # 1. 运行回测
        print(f"\n步骤1: 运行回测")
        backtest_result = self.setup_and_run_backtest(start_time, end_time)

        if backtest_result is None:
            print("回测失败，无法继续")
            return

        # 2. 从执行器提取信号
        print(f"\n步骤2: 从执行器提取信号")
        signals_from_executor = self.extract_signals_from_executor()

        if signals_from_executor:
            self.analyze_and_report_signals(signals_from_executor, "执行器交易记录")
        else:
            print("从执行器提取信号失败")

        # 3. 从策略对象提取信号
        print(f"\n步骤3: 从策略对象提取信号")
        signals_from_strategy = self.extract_signals_from_strategy(start_time, end_time)

        if signals_from_strategy:
            self.analyze_and_report_signals(signals_from_strategy, "策略对象生成")
        else:
            print("从策略对象提取信号失败")

        print(f"\n{'=' * 80}")
        print(f"完整分析流程完成")
        print(f"{'=' * 80}")

def debug_strategy_structure(strategy_obj):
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


# 主函数示例
def main():
    """
    主函数示例
    """
    print("TopkDropoutStrategy 交易信号提取器 - 完整分析流程")
    print("=" * 80)

    # 注意：以下代码需要您根据实际情况填充

    # 假设您已经有了model和dataset
    # model = ...  # 您的模型
    # dataset = ...  # 您的数据集

    # 创建信号提取器
    # extractor = TopkDropoutSignalExtractor(
    #     model=model,
    #     dataset=dataset,
    #     topk=50,
    #     n_drop=5,
    #     init_cash=100000000,
    #     benchmark="SH000300"
    # )

    # 运行完整分析
    # start_date = "2025-10-01"
    # end_date = "2025-10-31"
    # extractor.run_complete_analysis(start_date, end_date)

    print("\n请根据您的实际情况初始化模型和数据集")
    print("然后调用 run_complete_analysis() 方法进行完整分析")


# 直接运行的入口
if __name__ == "__main__":
    main()
