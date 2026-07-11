import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional
from qlib.backtest import backtest, executor
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.contrib.evaluate import risk_analysis, backtest_daily


def extract_trade_signals(strategy_obj: TopkDropoutStrategy,
                          trade_date: str,
                          market: str = "csi300") -> Dict[str, Any]:
    """
    提取TopkDropoutStrategy的交易信号（买入/卖出）

    参数:
        strategy_obj: TopkDropoutStrategy对象
        trade_date: 交易日期，格式如'2023-01-01'
        market: 股票市场，默认为'csi300'

    返回:
        包含交易信号的字典
    """

    # 确保策略对象已准备好
    if not hasattr(strategy_obj, 'generate_trade_decision'):
        raise AttributeError("策略对象没有generate_trade_decision方法")

    # 生成交易决策
    try:
        trade_decision = strategy_obj.generate_trade_decision(trade_date)

        # 检查返回的决策对象类型
        print(f"交易决策类型: {type(trade_decision)}")

        # 初始化结果字典
        signals = {
            'trade_date': trade_date,
            'buy_signals': [],
            'sell_signals': [],
            'buy_count': 0,
            'sell_count': 0,
            'decision_object': str(type(trade_decision))
        }

        # 方法1: 尝试获取order_list属性
        if hasattr(trade_decision, 'order_list'):
            orders = trade_decision.order_list
            print(f"通过order_list获取到 {len(orders)} 个订单")

            # 解析订单列表
            for order in orders:
                order_info = extract_order_info(order)
                if order_info['direction'] == 1:  # 买入
                    signals['buy_signals'].append(order_info)
                elif order_info['direction'] == -1:  # 卖出
                    signals['sell_signals'].append(order_info)

        # 方法2: 尝试获取buy_order_list和sell_order_list属性
        elif hasattr(trade_decision, 'buy_order_list') and hasattr(trade_decision, 'sell_order_list'):
            buy_orders = trade_decision.buy_order_list
            sell_orders = trade_decision.sell_order_list

            print(f"通过buy_order_list获取到 {len(buy_orders)} 个买入订单")
            print(f"通过sell_order_list获取到 {len(sell_orders)} 个卖出订单")

            # 解析买入订单
            for order in buy_orders:
                order_info = extract_order_info(order)
                order_info['direction'] = 1  # 明确标记为买入
                signals['buy_signals'].append(order_info)

            # 解析卖出订单
            for order in sell_orders:
                order_info = extract_order_info(order)
                order_info['direction'] = -1  # 明确标记为卖出
                signals['sell_signals'].append(order_info)

        # 方法3: 尝试获取get_decision方法
        elif hasattr(trade_decision, 'get_decision'):
            decisions = trade_decision.get_decision()
            print(f"通过get_decision获取到决策数据")

            # 解析决策数据（假设返回字典）
            if isinstance(decisions, dict):
                if 'buy' in decisions:
                    for stock, amount in decisions['buy'].items():
                        signals['buy_signals'].append({
                            'stock_id': stock,
                            'amount': amount,
                            'direction': 1
                        })

                if 'sell' in decisions:
                    for stock, amount in decisions['sell'].items():
                        signals['sell_signals'].append({
                            'stock_id': stock,
                            'amount': amount,
                            'direction': -1
                        })

        # 更新计数
        signals['buy_count'] = len(signals['buy_signals'])
        signals['sell_count'] = len(signals['sell_signals'])

        return signals

    except Exception as e:
        print(f"生成交易决策时出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def extract_order_info(order) -> Dict[str, Any]:
    """
    从订单对象中提取信息

    参数:
        order: 订单对象

    返回:
        包含订单信息的字典
    """
    order_info = {
        'direction': None,  # 1=买入, -1=卖出
        'stock_id': None,
        'amount': None,
        'weight': None,
        'price': None
    }

    # 尝试获取股票代码
    if hasattr(order, 'stock_id'):
        order_info['stock_id'] = order.stock_id
    elif hasattr(order, 'code'):
        order_info['stock_id'] = order.code
    elif hasattr(order, 'instrument'):
        order_info['stock_id'] = order.instrument

    # 尝试获取数量/权重
    if hasattr(order, 'amount'):
        order_info['amount'] = order.amount
    elif hasattr(order, 'weight'):
        order_info['weight'] = order.weight
    elif hasattr(order, 'position'):
        order_info['amount'] = order.position

    # 尝试获取方向
    if hasattr(order, 'direction'):
        order_info['direction'] = order.direction
    elif hasattr(order, 'side'):
        # 假设'side'属性：'buy'或'sell'
        side = order.side.lower()
        order_info['direction'] = 1 if side == 'buy' else -1

    # 尝试获取价格
    if hasattr(order, 'price'):
        order_info['price'] = order.price
    elif hasattr(order, 'trade_price'):
        order_info['price'] = order.trade_price

    return order_info


def analyze_and_visualize_signals(signals: Dict[str, Any],
                                  top_n: int = 10) -> None:
    """
    分析和可视化交易信号

    参数:
        signals: 交易信号字典
        top_n: 显示前N个信号
    """
    if not signals:
        print("没有可分析的交易信号")
        return

    print(f"\n{'=' * 80}")
    print(f"交易信号分析 - {signals['trade_date']}")
    print(f"{'=' * 80}")

    # 打印买入信号
    if signals['buy_signals']:
        print(f"\n买入信号 ({signals['buy_count']}个):")
        print(f"{'序号':<5} {'股票代码':<10} {'数量/权重':<15} {'方向':<8}")
        print("-" * 50)

        for i, signal in enumerate(signals['buy_signals'][:top_n]):
            stock_id = signal.get('stock_id', '未知')
            amount = signal.get('amount', signal.get('weight', '未知'))
            print(f"{i + 1:<5} {stock_id:<10} {str(amount):<15} {'买入':<8}")

    # 打印卖出信号
    if signals['sell_signals']:
        print(f"\n卖出信号 ({signals['sell_count']}个):")
        print(f"{'序号':<5} {'股票代码':<10} {'数量/权重':<15} {'方向':<8}")
        print("-" * 50)

        for i, signal in enumerate(signals['sell_signals'][:top_n]):
            stock_id = signal.get('stock_id', '未知')
            amount = signal.get('amount', signal.get('weight', '未知'))
            print(f"{i + 1:<5} {stock_id:<10} {str(amount):<15} {'卖出':<8}")

    # 统计信息
    print(f"\n统计信息:")
    print(f"  总交易信号: {signals['buy_count'] + signals['sell_count']}")
    print(f"  买入信号: {signals['buy_count']}")
    print(f"  卖出信号: {signals['sell_count']}")
    print(f"  净买入数: {signals['buy_count'] - signals['sell_count']}")


def save_signals_to_csv(signals: Dict[str, Any],
                        filename: str = None) -> str:
    """
    将交易信号保存到CSV文件

    参数:
        signals: 交易信号字典
        filename: 文件名，如未提供则自动生成

    返回:
        保存的文件路径
    """
    if not signals:
        print("没有信号可保存")
        return ""

    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"trade_signals_{signals['trade_date']}_{timestamp}.csv"

    # 准备数据
    all_signals = []

    # 合并买入和卖出信号
    for signal in signals['buy_signals']:
        signal_copy = signal.copy()
        signal_copy['direction_str'] = '买入'
        all_signals.append(signal_copy)

    for signal in signals['sell_signals']:
        signal_copy = signal.copy()
        signal_copy['direction_str'] = '卖出'
        all_signals.append(signal_copy)

    # 创建DataFrame
    if all_signals:
        df = pd.DataFrame(all_signals)

        # 添加交易日期列
        df['trade_date'] = signals['trade_date']

        # 保存到CSV
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"交易信号已保存到: {filename}")
        return filename
    else:
        print("没有交易信号数据可保存")
        return ""


def monitor_strategy_performance(strategy_obj: TopkDropoutStrategy,
                                 start_date: str,
                                 end_date: str,
                                 market: str = "csi300") -> pd.DataFrame:
    """
    监控策略在一段时间内的表现，收集每日交易信号

    参数:
        strategy_obj: TopkDropoutStrategy对象
        start_date: 开始日期
        end_date: 结束日期
        market: 股票市场

    返回:
        包含每日交易信号的DataFrame
    """
    # 生成日期序列
    date_range = pd.date_range(start=start_date, end=end_date, freq='B')  # 交易日
    date_str_list = [d.strftime('%Y-%m-%d') for d in date_range]

    all_daily_signals = []

    print(f"开始监控策略表现: {start_date} 到 {end_date}")
    print(f"共 {len(date_str_list)} 个交易日")

    for i, trade_date in enumerate(date_str_list):
        try:
            print(f"\n处理第 {i + 1}/{len(date_str_list)} 个交易日: {trade_date}")

            # 获取当日交易信号
            signals = extract_trade_signals(strategy_obj, trade_date, market)

            if signals:
                # 分析信号
                analyze_and_visualize_signals(signals, top_n=5)

                # 保存到列表
                daily_summary = {
                    'trade_date': trade_date,
                    'buy_count': signals['buy_count'],
                    'sell_count': signals['sell_count'],
                    'total_signals': signals['buy_count'] + signals['sell_count'],
                    'net_buy': signals['buy_count'] - signals['sell_count']
                }

                # 添加买入股票列表（前5个）
                buy_stocks = [s.get('stock_id', '未知') for s in signals['buy_signals'][:5]]
                daily_summary['top_buy_stocks'] = ', '.join(buy_stocks) if buy_stocks else '无'

                # 添加卖出股票列表（前5个）
                sell_stocks = [s.get('stock_id', '未知') for s in signals['sell_signals'][:5]]
                daily_summary['top_sell_stocks'] = ', '.join(sell_stocks) if sell_stocks else '无'

                all_daily_signals.append(daily_summary)

                # 保存当日详细信号
                daily_filename = f"signals_{trade_date}.csv"
                save_signals_to_csv(signals, daily_filename)
            else:
                print(f"  交易日 {trade_date} 没有交易信号")
                all_daily_signals.append({
                    'trade_date': trade_date,
                    'buy_count': 0,
                    'sell_count': 0,
                    'total_signals': 0,
                    'net_buy': 0,
                    'top_buy_stocks': '无',
                    'top_sell_stocks': '无'
                })

        except Exception as e:
            print(f"  处理交易日 {trade_date} 时出错: {e}")
            all_daily_signals.append({
                'trade_date': trade_date,
                'buy_count': 0,
                'sell_count': 0,
                'total_signals': 0,
                'net_buy': 0,
                'top_buy_stocks': '错误',
                'top_sell_stocks': '错误',
                'error': str(e)
            })

    # 创建汇总DataFrame
    summary_df = pd.DataFrame(all_daily_signals)

    # 保存汇总结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_filename = f"strategy_monitoring_{start_date}_to_{end_date}_{timestamp}.csv"
    summary_df.to_csv(summary_filename, index=False, encoding='utf-8-sig')

    print(f"\n{'=' * 80}")
    print(f"策略监控完成")
    print(f"汇总结果已保存到: {summary_filename}")

    # 打印汇总统计
    print(f"\n汇总统计:")
    print(f"  总交易日: {len(summary_df)}")
    print(f"  有信号的交易日: {len(summary_df[summary_df['total_signals'] > 0])}")
    print(f"  总买入信号: {summary_df['buy_count'].sum()}")
    print(f"  总卖出信号: {summary_df['sell_count'].sum()}")
    print(f"  平均每日信号数: {summary_df['total_signals'].mean():.2f}")

    return summary_df


def create_trade_signal_report(strategy_obj: TopkDropoutStrategy,
                               report_date: str = None,
                               lookback_days: int = 5) -> None:
    """
    创建交易信号报告，包含历史信号分析

    参数:
        strategy_obj: TopkDropoutStrategy对象
        report_date: 报告日期，默认为当天
        lookback_days: 回顾天数
    """
    if report_date is None:
        report_date = datetime.now().strftime('%Y-%m-%d')

    print(f"\n{'=' * 80}")
    print(f"交易信号分析报告 - {report_date}")
    print(f"{'=' * 80}")

    # 获取当日信号
    print(f"\n1. 当日交易信号 ({report_date}):")
    current_signals = extract_trade_signals(strategy_obj, report_date)

    if current_signals:
        analyze_and_visualize_signals(current_signals)

        # 保存当日信号
        save_signals_to_csv(current_signals, f"current_signals_{report_date}.csv")
    else:
        print("  当日无交易信号")

    # 历史信号回顾
    print(f"\n2. 历史信号回顾 (最近{lookback_days}个交易日):")

    # 计算历史日期
    end_date = datetime.strptime(report_date, '%Y-%m-%d')
    start_date = end_date - timedelta(days=lookback_days * 2)  # 乘以2以确保有足够的交易日

    # 获取历史信号
    historical_signals = monitor_strategy_performance(
        strategy_obj,
        start_date.strftime('%Y-%m-%d'),
        end_date.strftime('%Y-%m-%d')
    )

    # 分析信号模式
    if len(historical_signals) > 0:
        print(f"\n3. 信号模式分析:")

        # 计算信号频率
        avg_signals_per_day = historical_signals['total_signals'].mean()
        max_signals = historical_signals['total_signals'].max()
        min_signals = historical_signals['total_signals'].min()

        print(f"  平均每日信号数: {avg_signals_per_day:.2f}")
        print(f"  最大每日信号数: {max_signals}")
        print(f"  最小每日信号数: {min_signals}")

        # 检查信号稳定性
        signal_std = historical_signals['total_signals'].std()
        if signal_std > avg_signals_per_day * 0.5:
            print(f"  ⚠️  信号数量波动较大 (标准差: {signal_std:.2f})")
        else:
            print(f"  ✅ 信号数量相对稳定 (标准差: {signal_std:.2f})")

        # 检查买入卖出平衡
        total_buy = historical_signals['buy_count'].sum()
        total_sell = historical_signals['sell_count'].sum()
        buy_ratio = total_buy / (total_buy + total_sell) if (total_buy + total_sell) > 0 else 0

        print(f"  总买入信号: {total_buy}")
        print(f"  总卖出信号: {total_sell}")
        print(f"  买入比例: {buy_ratio:.2%}")

        if buy_ratio > 0.7:
            print(f"  ⚠️  策略偏向买入，可能过于乐观")
        elif buy_ratio < 0.3:
            print(f"  ⚠️  策略偏向卖出，可能过于悲观")
        else:
            print(f"  ✅ 买卖信号相对平衡")


# 使用示例
def main_example():
    """
    主函数示例，展示如何使用上述功能
    """
    # 注意：以下代码需要您根据实际情况填充

    print("交易信号提取程序示例")
    print("=" * 80)

    # 假设您已经创建了TopkDropoutStrategy对象
    # strategy_obj = TopkDropoutStrategy(...)

    # 示例1: 提取单日交易信号
    # trade_date = "2023-06-01"
    # signals = extract_trade_signals(strategy_obj, trade_date)

    # if signals:
    #     analyze_and_visualize_signals(signals)
    #     save_signals_to_csv(signals)

    # 示例2: 监控一段时间内的策略表现
    # start_date = "2023-06-01"
    # end_date = "2023-06-30"
    # summary_df = monitor_strategy_performance(strategy_obj, start_date, end_date)

    # 示例3: 生成交易信号报告
    # create_trade_signal_report(strategy_obj, "2023-06-15", lookback_days=10)

    print("\n注意：请确保您已经正确初始化了TopkDropoutStrategy对象")
    print("并提供了正确的交易日期")


# 调试辅助函数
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


# 直接运行的入口
if __name__ == "__main__":
    print("交易信号提取模块")
    print("=" * 80)
    print("请根据您的实际情况调用相应的函数:")
    print("1. extract_trade_signals() - 提取单日交易信号")
    print("2. monitor_strategy_performance() - 监控策略表现")
    print("3. create_trade_signal_report() - 生成交易信号报告")
    print("\n使用前请确保已正确初始化TopkDropoutStrategy对象")