import matplotlib
matplotlib.use('TkAgg')  # 或 'Qt5Agg'
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from datetime import datetime


def plot_backtest_with_matplotlib(report_df, start_date=None, end_date=None):
    """
    使用matplotlib绘制回测图表，可指定时间范围

    参数:
    report_df: 回测报告DataFrame，索引为日期
    start_date: 开始日期，格式为'YYYY-MM-DD'，如'2020-07-01'
    end_date: 结束日期，格式为'YYYY-MM-DD'，如'2020-11-30'
    """

    # 1. 筛选指定时间范围的数据
    if start_date is not None or end_date is not None:
        # 确保索引是datetime类型
        if not isinstance(report_df.index, pd.DatetimeIndex):
            report_df.index = pd.to_datetime(report_df.index)

        # 创建日期掩码
        mask = pd.Series(True, index=report_df.index)

        if start_date:
            start_dt = pd.to_datetime(start_date)
            mask = mask & (report_df.index >= start_dt)

        if end_date:
            end_dt = pd.to_datetime(end_date)
            mask = mask & (report_df.index <= end_dt)

        # 应用筛选
        filtered_df = report_df[mask].copy()

        if len(filtered_df) == 0:
            print(f"警告：在时间范围 {start_date} 到 {end_date} 内没有数据")
            print(f"原始数据时间范围: {report_df.index.min()} 到 {report_df.index.max()}")
            return
    else:
        filtered_df = report_df.copy()

    # 2. 打印筛选后的数据信息
    print(f"筛选后数据时间范围: {filtered_df.index.min()} 到 {filtered_df.index.max()}")
    print(f"筛选后数据行数: {len(filtered_df)}")

    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 3. 创建图表
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    # 3.1 累计收益曲线
    ax1 = axes[0]
    if 'return' in filtered_df.columns and 'bench' in filtered_df.columns:
        cumulative_returns = (1 + filtered_df['return']).cumprod()
        cumulative_bench = (1 + filtered_df['bench']).cumprod()

        ax1.plot(cumulative_returns.index, cumulative_returns.values,
                 label='策略收益', linewidth=2)
        ax1.plot(cumulative_bench.index, cumulative_bench.values,
                 label='基准收益', linewidth=2, linestyle='--')
        ax1.set_title(f'\n累计收益对比 ({start_date or "开始"} - {end_date or "结束"})')
        ax1.set_ylabel('累计收益')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 添加网格线
        ax1.xaxis.grid(True, which='major', alpha=0.2)
        ax1.yaxis.grid(True, which='major', alpha=0.2)

        # 旋转x轴标签
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    # 3.2 每日收益
    ax2 = axes[1]
    if 'return' in filtered_df.columns:
        ax2.bar(filtered_df.index, filtered_df['return'], alpha=0.5, width=0.8)
        ax2.axhline(y=0, color='black', linewidth=0.5)
        ax2.set_title('每日收益率')
        ax2.set_ylabel('收益率')
        ax2.grid(True, alpha=0.3)

        # 添加网格线
        ax2.xaxis.grid(True, which='major', alpha=0.2)
        ax2.yaxis.grid(True, which='major', alpha=0.2)

        # 旋转x轴标签
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

    # 3.3 回撤曲线
    ax3 = axes[2]
    if 'return' in filtered_df.columns:
        cumulative = (1 + filtered_df['return']).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max

        ax3.fill_between(drawdown.index, drawdown.values, 0,
                         where=drawdown.values < 0, color='red', alpha=0.3)
        ax3.plot(drawdown.index, drawdown.values, color='darkred', linewidth=1)
        ax3.set_title('回撤曲线')
        ax3.set_xlabel('日期')
        ax3.set_ylabel('回撤')
        ax3.grid(True, alpha=0.3)

        # 添加网格线
        ax3.xaxis.grid(True, which='major', alpha=0.2)
        ax3.yaxis.grid(True, which='major', alpha=0.2)

        # 标记最大回撤
        if len(drawdown) > 0:
            max_dd = drawdown.min()
            max_dd_date = drawdown.idxmin()
            ax3.axvline(x=max_dd_date, color='blue', linestyle=':', alpha=0.5)
            ax3.text(max_dd_date, max_dd, f'最大回撤: {max_dd:.2%}',
                     fontsize=9, verticalalignment='top')

        # 旋转x轴标签
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()

    # 4. 计算并显示关键指标
    if 'return' in filtered_df.columns and len(filtered_df) > 0:
        print(f"\n{'=' * 50}")
        print(f"时间范围: {start_date or '开始'} 到 {end_date or '结束'}")
        print(f"{'=' * 50}")

        # 计算关键指标
        total_return = cumulative_returns.iloc[-1] - 1
        annual_return = (1 + total_return) ** (252 / len(filtered_df)) - 1
        volatility = filtered_df['return'].std() * np.sqrt(252)
        sharpe_ratio = annual_return / volatility if volatility > 0 else 0

        # 计算最大回撤
        max_drawdown = drawdown.min() if 'drawdown' not in locals() else drawdown.min()

        # 计算胜率
        win_rate = (filtered_df['return'] > 0).mean() * 100

        # 计算信息比率（如果基准存在）
        if 'bench' in filtered_df.columns:
            excess_return = filtered_df['return'] - filtered_df['bench']
            tracking_error = excess_return.std() * np.sqrt(252)
            info_ratio = (annual_return - (
                annual_bench_return if 'annual_bench_return' in locals() else 0)) / tracking_error if tracking_error > 0 else 0
        else:
            info_ratio = None

        # 计算卡玛比率
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

        print(f"总收益: {total_return:.2%}")
        print(f"年化收益: {annual_return:.2%}")
        print(f"年化波动率: {volatility:.2%}")
        print(f"夏普比率: {sharpe_ratio:.2f}")
        print(f"最大回撤: {max_drawdown:.2%}")
        print(f"卡玛比率: {calmar_ratio:.2f}")
        print(f"胜率: {win_rate:.1f}%")

        if info_ratio is not None:
            print(f"信息比率: {info_ratio:.2f}")

        # 在图表标题中添加关键指标
        fig.suptitle(
            f"\n\n回测分析报告 ({start_date or '开始'} - {end_date or '结束'})\n"
            f"年化收益: {annual_return:.2%} | 夏普比率: {sharpe_ratio:.2f} | 最大回撤: {max_drawdown:.2%}",
            fontsize=12,
            y=1.02
        )

    # 5. 保存图表
    date_range_str = f"{start_date or 'full'}_{end_date or 'range'}"
    filename = f'dat\\backtest_matplotlib_{date_range_str}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\nMatplotlib图表已保存为 {filename}")

    # 6. 显示图表
    plt.show()


def plot_risk_analysis_with_matplotlib(analysis_df, report_df, start_date=None, end_date=None):
    """
    使用matplotlib绘制风险分析图表，可指定时间范围

    参数:
    analysis_df: 风险分析DataFrame
    report_df: 回测报告DataFrame，索引为日期
    start_date: 开始日期，格式为'YYYY-MM-DD'，如'2020-07-01'
    end_date: 结束日期，格式为'YYYY-MM-DD'，如'2020-11-30'
    """

    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 筛选指定时间范围的数据
    if start_date is not None or end_date is not None:
        # 确保索引是datetime类型
        if not isinstance(report_df.index, pd.DatetimeIndex):
            report_df.index = pd.to_datetime(report_df.index)

        # 创建日期掩码
        mask = pd.Series(True, index=report_df.index)

        if start_date:
            start_dt = pd.to_datetime(start_date)
            mask = mask & (report_df.index >= start_dt)

        if end_date:
            end_dt = pd.to_datetime(end_date)
            mask = mask & (report_df.index <= end_dt)

        # 应用筛选
        filtered_report = report_df[mask].copy()

        if len(filtered_report) == 0:
            print(f"警告：在时间范围 {start_date} 到 {end_date} 内没有数据")
            print(f"原始数据时间范围: {report_df.index.min()} 到 {report_df.index.max()}")
            return
    else:
        filtered_report = report_df.copy()

    print(f"风险分析数据时间范围: {filtered_report.index.min()} 到 {filtered_report.index.max()}")
    print(f"风险分析数据行数: {len(filtered_report)}")

    # 2. 提取关键风险指标
    if 'return' in filtered_report.columns:
        returns = filtered_report['return']

        # 计算基本风险指标
        total_return = (1 + returns).prod() - 1
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1 if len(returns) > 0 else 0
        volatility = returns.std() * np.sqrt(252) if len(returns) > 0 else 0
        sharpe_ratio = annual_return / volatility if volatility > 0 else 0

        # 计算最大回撤
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min() if len(drawdown) > 0 else 0
        max_dd_date = drawdown.idxmin() if len(drawdown) > 0 else None

        # 计算胜率
        win_rate = (returns > 0).mean() * 100 if len(returns) > 0 else 0

        # 计算盈亏比
        winning_returns = returns[returns > 0]
        losing_returns = returns[returns < 0]
        profit_loss_ratio = abs(winning_returns.mean() / losing_returns.mean()) if len(
            losing_returns) > 0 and losing_returns.mean() != 0 else 0

        # 计算卡玛比率
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

        # 计算索提诺比率（只考虑下行风险）
        downside_returns = returns[returns < 0]
        downside_volatility = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino_ratio = annual_return / downside_volatility if downside_volatility > 0 else 0

        # 计算偏度和峰度
        skewness = returns.skew()
        kurtosis = returns.kurtosis()

        # 计算VaR（风险价值）
        var_95 = returns.quantile(0.05)
        var_99 = returns.quantile(0.01)

        # 计算CVaR（条件风险价值）
        cvar_95 = returns[returns <= var_95].mean()
        cvar_99 = returns[returns <= var_99].mean()

    # 3. 创建风险指标表格
    risk_metrics = pd.DataFrame({
        '指标': [
            '总收益率', '年化收益率', '年化波动率', '夏普比率', '最大回撤',
            '卡玛比率', '索提诺比率', '胜率', '盈亏比', '偏度', '峰度',
            'VaR(95%)', 'CVaR(95%)', 'VaR(99%)', 'CVaR(99%)'
        ],
        '值': [
            f'{total_return:.2%}', f'{annual_return:.2%}', f'{volatility:.2%}',
            f'{sharpe_ratio:.2f}', f'{max_drawdown:.2%}', f'{calmar_ratio:.2f}',
            f'{sortino_ratio:.2f}', f'{win_rate:.1f}%', f'{profit_loss_ratio:.2f}',
            f'{skewness:.3f}', f'{kurtosis:.3f}', f'{var_95:.2%}', f'{cvar_95:.2%}',
            f'{var_99:.2%}', f'{cvar_99:.2%}'
        ],
        '说明': [
            '策略总收益', '年化收益率', '收益率年化标准差', '风险调整后收益',
            '最大亏损幅度', '收益与最大回撤比', '考虑下行风险的夏普比率',
            '盈利交易比例', '平均盈利/平均亏损', '收益率分布偏度', '收益率分布峰度',
            '95%置信度下最大损失', '95%置信度下平均损失', '99%置信度下最大损失',
            '99%置信度下平均损失'
        ]
    })

    # 4. 创建图表
    fig = plt.figure(figsize=(15, 12))

    # 4.1 收益率分布直方图
    ax1 = plt.subplot(3, 2, 1)
    if 'return' in filtered_report.columns:
        ax1.hist(returns, bins=50, alpha=0.7, color='blue', edgecolor='black')
        ax1.axvline(x=returns.mean(), color='red', linestyle='--', linewidth=2,
                    label=f'均值: {returns.mean():.4%}')
        ax1.axvline(x=0, color='green', linestyle='-', linewidth=1, alpha=0.5)
        ax1.set_title('收益率分布直方图')
        ax1.set_xlabel('收益率')
        ax1.set_ylabel('频数')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

    # 4.2 QQ图（检验正态性）
    ax2 = plt.subplot(3, 2, 2)
    if 'return' in filtered_report.columns:
        from scipy import stats

        # 生成理论正态分位数
        (osm, osr), (slope, intercept, r) = stats.probplot(returns, dist="norm", plot=ax2)
        ax2.get_lines()[0].set_marker('o')
        ax2.get_lines()[0].set_markersize(4)
        ax2.get_lines()[0].set_markerfacecolor('blue')
        ax2.get_lines()[0].set_markeredgecolor('blue')
        ax2.get_lines()[0].set_alpha(0.6)

        ax2.get_lines()[1].set_color('red')
        ax2.get_lines()[1].set_linewidth(2)

        ax2.set_title('QQ图（正态性检验）')
        ax2.set_xlabel('理论分位数')
        ax2.set_ylabel('样本分位数')
        ax2.text(0.05, 0.95, f'R² = {r ** 2:.4f}', transform=ax2.transAxes,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax2.grid(True, alpha=0.3)

    # 4.3 回撤分析图
    ax3 = plt.subplot(3, 2, 3)
    if 'return' in filtered_report.columns:
        # 绘制回撤曲线
        ax3.fill_between(drawdown.index, drawdown.values, 0,
                         where=drawdown.values < 0, color='red', alpha=0.3, label='回撤')
        ax3.plot(drawdown.index, drawdown.values, color='darkred', linewidth=1, alpha=0.8)

        # 标记最大回撤
        if max_dd_date:
            ax3.axvline(x=max_dd_date, color='blue', linestyle=':', alpha=0.7, linewidth=1.5)
            ax3.text(max_dd_date, max_drawdown * 0.9,
                     f'最大回撤: {max_drawdown:.2%}\n{max_dd_date.strftime("%Y-%m-%d")}',
                     fontsize=9, verticalalignment='top', horizontalalignment='center',
                     bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

        ax3.set_title('回撤分析图')
        ax3.set_xlabel('日期')
        ax3.set_ylabel('回撤')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

    # 4.4 滚动风险指标
    ax4 = plt.subplot(3, 2, 4)
    if 'return' in filtered_report.columns:
        # 计算滚动窗口指标
        window = min(60, len(returns))  # 60天滚动窗口
        if window > 10:
            rolling_vol = returns.rolling(window=window).std() * np.sqrt(252)
            rolling_sharpe = (returns.rolling(window=window).mean() * 252) / \
                             (returns.rolling(window=window).std() * np.sqrt(252))

            # 绘制滚动波动率
            ax4.plot(rolling_vol.index, rolling_vol.values,
                     color='blue', linewidth=1.5, label=f'{window}日滚动波动率')
            ax4.axhline(y=volatility, color='red', linestyle='--', alpha=0.7,
                        label=f'整体波动率: {volatility:.2%}')

            ax4.set_title(f'{window}日滚动波动率')
            ax4.set_xlabel('日期')
            ax4.set_ylabel('年化波动率')
            ax4.legend()
            ax4.grid(True, alpha=0.3)

    # 4.5 风险指标表格
    ax5 = plt.subplot(3, 2, (5, 6))
    ax5.axis('tight')
    ax5.axis('off')

    # 创建表格
    table = ax5.table(cellText=risk_metrics.values,
                      colLabels=risk_metrics.columns,
                      cellLoc='center',
                      loc='center',
                      colWidths=[0.2, 0.2, 0.6])

    # 设置表格样式
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    # 设置表头颜色
    for i in range(len(risk_metrics.columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # 设置交替行颜色
    for i in range(1, len(risk_metrics) + 1):
        if i % 2 == 0:
            for j in range(len(risk_metrics.columns)):
                table[(i, j)].set_facecolor('#f0f0f0')

    ax5.set_title('\n风险指标汇总', fontsize=12, fontweight='bold', y=1.05)

    # 5. 设置主标题
    date_range_str = f"{start_date or filtered_report.index.min().strftime('%Y-%m-%d')} 至 {end_date or filtered_report.index.max().strftime('%Y-%m-%d')}"
    fig.suptitle(
        f'\n\n风险分析报告\n{date_range_str}\n年化收益: {annual_return:.2%} | 夏普比率: {sharpe_ratio:.2f} | 最大回撤: {max_drawdown:.2%}',
        fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()

    # 6. 保存图表
    date_range_str = f"{start_date or 'full'}_{end_date or 'range'}"
    filename = f'dat\\risk_analysis_matplotlib_{date_range_str}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"风险分析图表已保存为 {filename}")

    # 7. 打印关键风险指标
    print(f"\n{'=' * 60}")
    print("关键风险指标汇总:")
    print(f"{'=' * 60}")

    for i, row in risk_metrics.iterrows():
        print(f"{row['指标']:15} : {row['值']:15} ({row['说明']})")

    # 8. 显示图表
    plt.show()


def plot_ic_analysis_with_matplotlib(pred_label, start_date=None, end_date=None, freq='D'):
    """
    使用matplotlib绘制IC分析图表，可指定时间范围

    参数:
    pred_label: DataFrame，包含'label'(实际收益)和'score'(预测收益)列，索引为(datetime, instrument)
    start_date: 开始日期，格式为'YYYY-MM-DD'
    end_date: 结束日期，格式为'YYYY-MM-DD'
    freq: 频率，'D'表示日度，'W'表示周度，'M'表示月度
    """

    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 确保索引是MultiIndex且包含datetime
    if not isinstance(pred_label.index, pd.MultiIndex):
        print("警告: pred_label 索引不是MultiIndex格式")
        # 尝试转换为MultiIndex
        if 'datetime' in pred_label.columns and 'instrument' in pred_label.columns:
            pred_label = pred_label.set_index(['datetime', 'instrument'])
        else:
            print("错误: 无法确定datetime和instrument列")
            return

    # 2. 筛选指定时间范围
    if start_date is not None or end_date is not None:
        # 提取datetime索引级别
        datetime_index = pred_label.index.get_level_values('datetime')

        if not isinstance(datetime_index[0], pd.Timestamp):
            datetime_index = pd.to_datetime(datetime_index)

        # 创建掩码
        mask = pd.Series(True, index=pred_label.index)

        if start_date:
            start_dt = pd.to_datetime(start_date)
            mask = mask & (datetime_index >= start_dt)

        if end_date:
            end_dt = pd.to_datetime(end_date)
            mask = mask & (datetime_index <= end_dt)

        # 应用筛选
        filtered_pred_label = pred_label[mask].copy()

        if len(filtered_pred_label) == 0:
            print(f"警告：在时间范围 {start_date} 到 {end_date} 内没有数据")
            return
    else:
        filtered_pred_label = pred_label.copy()

    # 3. 重命名列以便使用
    if 'score' not in filtered_pred_label.columns:
        # 尝试找到预测列
        pred_cols = [col for col in filtered_pred_label.columns if col not in ['label']]
        if len(pred_cols) > 0:
            filtered_pred_label = filtered_pred_label.rename(columns={pred_cols[0]: 'score'})
        else:
            print("错误: 找不到预测分数列")
            return

    # 4. 计算每日IC
    daily_ic_data = []
    daily_rank_ic_data = []
    dates = []

    # 获取所有交易日
    datetime_idx = filtered_pred_label.index.get_level_values('datetime')
    unique_dates = sorted(set(datetime_idx))

    for date in unique_dates:
        daily_data = filtered_pred_label.xs(date, level='datetime')

        if len(daily_data) > 5:  # 至少需要5只股票才有意义
            # 计算普通IC（皮尔逊相关系数）
            ic = daily_data['score'].corr(daily_data['label'])

            # 计算Rank IC（斯皮尔曼秩相关系数）
            rank_ic = daily_data['score'].corr(daily_data['label'], method='spearman')

            daily_ic_data.append(ic)
            daily_rank_ic_data.append(rank_ic)
            dates.append(date)

    # 转换为DataFrame
    ic_df = pd.DataFrame({
        'date': dates,
        'IC': daily_ic_data,
        'Rank_IC': daily_rank_ic_data
    }).set_index('date')

    if len(ic_df) == 0:
        print("错误: 没有足够的数据计算IC")
        return

    print(f"IC分析数据时间范围: {ic_df.index.min()} 到 {ic_df.index.max()}")
    print(f"IC分析天数: {len(ic_df)}")
    print(f"平均每期股票数: {len(filtered_pred_label) / len(unique_dates):.1f}")

    # 5. 计算IC统计指标
    ic_mean = ic_df['IC'].mean()
    ic_std = ic_df['IC'].std()
    ic_ir = ic_mean / ic_std if ic_std != 0 else 0
    ic_positive_rate = (ic_df['IC'] > 0).mean() * 100

    rank_ic_mean = ic_df['Rank_IC'].mean()
    rank_ic_std = ic_df['Rank_IC'].std()
    rank_ic_ir = rank_ic_mean / rank_ic_std if rank_ic_std != 0 else 0
    rank_ic_positive_rate = (ic_df['Rank_IC'] > 0).mean() * 100

    # 计算累计IC
    cumulative_ic = (1 + ic_df['IC']).cumprod() - 1
    cumulative_rank_ic = (1 + ic_df['Rank_IC']).cumprod() - 1

    # 6. 创建图表
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))

    # 6.1 IC时间序列图
    ax1 = axes[0, 0]
    ax1.plot(ic_df.index, ic_df['IC'], 'b-', linewidth=1.5, alpha=0.8, label='IC')
    ax1.axhline(y=ic_mean, color='red', linestyle='--', alpha=0.7,
                label=f'均值: {ic_mean:.4f}')
    ax1.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax1.fill_between(ic_df.index, ic_df['IC'], 0,
                     where=ic_df['IC'] > 0, color='green', alpha=0.3)
    ax1.fill_between(ic_df.index, ic_df['IC'], 0,
                     where=ic_df['IC'] < 0, color='red', alpha=0.3)
    ax1.set_title('IC时间序列')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('IC')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 6.2 Rank IC时间序列图
    ax2 = axes[0, 1]
    ax2.plot(ic_df.index, ic_df['Rank_IC'], 'g-', linewidth=1.5, alpha=0.8, label='Rank IC')
    ax2.axhline(y=rank_ic_mean, color='red', linestyle='--', alpha=0.7,
                label=f'均值: {rank_ic_mean:.4f}')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.fill_between(ic_df.index, ic_df['Rank_IC'], 0,
                     where=ic_df['Rank_IC'] > 0, color='green', alpha=0.3)
    ax2.fill_between(ic_df.index, ic_df['Rank_IC'], 0,
                     where=ic_df['Rank_IC'] < 0, color='red', alpha=0.3)
    ax2.set_title('Rank IC时间序列')
    ax2.set_xlabel('日期')
    ax2.set_ylabel('Rank IC')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 6.3 IC分布直方图
    ax3 = axes[1, 0]
    ax3.hist(ic_df['IC'], bins=30, alpha=0.7, color='blue', edgecolor='black')
    ax3.axvline(x=ic_mean, color='red', linestyle='--', linewidth=2,
                label=f'均值: {ic_mean:.4f}')
    ax3.axvline(x=ic_mean + ic_std, color='orange', linestyle=':', linewidth=1.5, alpha=0.7)
    ax3.axvline(x=ic_mean - ic_std, color='orange', linestyle=':', linewidth=1.5, alpha=0.7)
    ax3.set_title(f'IC分布 (均值={ic_mean:.4f}, 标准差={ic_std:.4f})')
    ax3.set_xlabel('IC')
    ax3.set_ylabel('频数')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 6.4 Rank IC分布直方图
    ax4 = axes[1, 1]
    ax4.hist(ic_df['Rank_IC'], bins=30, alpha=0.7, color='green', edgecolor='black')
    ax4.axvline(x=rank_ic_mean, color='red', linestyle='--', linewidth=2,
                label=f'均值: {rank_ic_mean:.4f}')
    ax4.axvline(x=rank_ic_mean + rank_ic_std, color='orange', linestyle=':', linewidth=1.5, alpha=0.7)
    ax4.axvline(x=rank_ic_mean - rank_ic_std, color='orange', linestyle=':', linewidth=1.5, alpha=0.7)
    ax4.set_title(f'Rank IC分布 (均值={rank_ic_mean:.4f}, 标准差={rank_ic_std:.4f})')
    ax4.set_xlabel('Rank IC')
    ax4.set_ylabel('频数')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 6.5 累计IC图
    ax5 = axes[2, 0]
    ax5.plot(cumulative_ic.index, cumulative_ic.values,
             'b-', linewidth=2, alpha=0.8, label='累计IC')
    ax5.plot(cumulative_rank_ic.index, cumulative_rank_ic.values,
             'g-', linewidth=2, alpha=0.8, label='累计Rank IC')
    ax5.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax5.set_title('累计IC曲线')
    ax5.set_xlabel('日期')
    ax5.set_ylabel('累计IC')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6.6 IC指标汇总表
    ax6 = axes[2, 1]
    ax6.axis('tight')
    ax6.axis('off')

    # 准备表格数据
    ic_stats_data = [
        ['指标', 'IC', 'Rank IC'],
        ['均值', f'{ic_mean:.4f}', f'{rank_ic_mean:.4f}'],
        ['标准差', f'{ic_std:.4f}', f'{rank_ic_std:.4f}'],
        ['IR (信息比率)', f'{ic_ir:.4f}', f'{rank_ic_ir:.4f}'],
        ['正比例', f'{ic_positive_rate:.1f}%', f'{rank_ic_positive_rate:.1f}%'],
        ['T统计量', f'{(ic_mean / (ic_std / np.sqrt(len(ic_df)))) if ic_std != 0 else 0:.2f}',
         f'{(rank_ic_mean / (rank_ic_std / np.sqrt(len(ic_df)))) if rank_ic_std != 0 else 0:.2f}'],
        ['样本数', str(len(ic_df)), str(len(ic_df))]
    ]

    # 创建表格
    table = ax6.table(cellText=ic_stats_data,
                      cellLoc='center',
                      loc='center',
                      colWidths=[0.3, 0.35, 0.35])

    # 设置表格样式
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)

    # 设置表头颜色
    for i in range(len(ic_stats_data[0])):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # 设置交替行颜色
    for i in range(1, len(ic_stats_data)):
        if i % 2 == 0:
            for j in range(len(ic_stats_data[0])):
                table[(i, j)].set_facecolor('#f0f0f0')

    ax6.set_title('IC指标汇总', fontsize=12, fontweight='bold', y=1.05)

    # 7. 设置主标题
    date_range_str = f"{start_date or ic_df.index.min().strftime('%Y-%m-%d')} 至 {end_date or ic_df.index.max().strftime('%Y-%m-%d')}"
    fig.suptitle(
        f'IC分析报告\n{date_range_str}\nIC均值: {ic_mean:.4f} | ICIR: {ic_ir:.4f} | IC正比例: {ic_positive_rate:.1f}%',
        fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()

    # 8. 保存图表
    date_range_str = f"{start_date or 'full'}_{end_date or 'range'}"
    filename = f'dat\\ic_analysis_matplotlib_{date_range_str}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"IC分析图表已保存为 {filename}")

    # 9. 打印IC统计摘要
    print(f"\n{'=' * 60}")
    print("IC分析统计摘要:")
    print(f"{'=' * 60}")
    print(f"IC均值: {ic_mean:.4f}")
    print(f"IC标准差: {ic_std:.4f}")
    print(f"ICIR (信息比率): {ic_ir:.4f}")
    print(f"IC正比例: {ic_positive_rate:.1f}%")
    print(f"Rank IC均值: {rank_ic_mean:.4f}")
    print(f"Rank IC标准差: {rank_ic_std:.4f}")
    print(f"Rank ICIR: {rank_ic_ir:.4f}")
    print(f"Rank IC正比例: {rank_ic_positive_rate:.1f}%")
    print(f"样本天数: {len(ic_df)}")

    # 10. IC显著性检验
    from scipy import stats

    # T检验: IC均值是否显著大于0
    t_stat, p_value = stats.ttest_1samp(ic_df['IC'].dropna(), 0)

    print(f"\nIC显著性检验:")
    print(f"T统计量: {t_stat:.4f}")
    print(f"P值: {p_value:.6f}")

    if p_value < 0.05:
        print("结论: IC在95%置信水平下显著异于0 (p < 0.05)")
    else:
        print("结论: IC在95%置信水平下不显著异于0 (p ≥ 0.05)")

    # 11. 显示图表
    plt.show()

    return ic_df


def plot_ic_decay_analysis(pred_label, max_lag=5):
    """
    绘制IC衰减分析（预测时效性分析）

    参数:
    pred_label: 包含预测和标签的DataFrame
    max_lag: 最大滞后天数
    """

    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 提取日期和股票信息
    dates = sorted(set(pred_label.index.get_level_values('datetime')))

    ic_decay = []
    rank_ic_decay = []
    lags = range(max_lag + 1)

    for lag in lags:
        lag_ic_values = []
        lag_rank_ic_values = []

        for i in range(len(dates) - lag):
            current_date = dates[i]
            future_date = dates[i + lag]

            # 获取当前日期的预测
            current_pred = pred_label.xs(current_date, level='datetime')

            # 获取未来日期的实际收益
            future_label = pred_label.xs(future_date, level='datetime')

            # 对齐股票
            common_instruments = set(current_pred.index) & set(future_label.index)

            if len(common_instruments) > 5:
                aligned_pred = current_pred.loc[list(common_instruments)]
                aligned_label = future_label.loc[list(common_instruments)]

                # 计算IC
                ic = aligned_pred['score'].corr(aligned_label['label'])
                rank_ic = aligned_pred['score'].corr(aligned_label['label'], method='spearman')

                lag_ic_values.append(ic)
                lag_rank_ic_values.append(rank_ic)

        if lag_ic_values:
            ic_decay.append(np.mean(lag_ic_values))
            rank_ic_decay.append(np.mean(lag_rank_ic_values))
        else:
            ic_decay.append(0)
            rank_ic_decay.append(0)

    # 绘制IC衰减图
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(lags, ic_decay, 'bo-', linewidth=2, markersize=8, label='IC衰减')
    ax.plot(lags, rank_ic_decay, 'go-', linewidth=2, markersize=8, label='Rank IC衰减')
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)

    # 添加数据标签
    for i, (ic, ric) in enumerate(zip(ic_decay, rank_ic_decay)):
        ax.text(i, ic + 0.002, f'{ic:.3f}', fontsize=9, ha='center')
        ax.text(i, ric - 0.003, f'{ric:.3f}', fontsize=9, ha='center')

    ax.set_xlabel('滞后天数')
    ax.set_ylabel('IC值')
    ax.set_title('IC衰减分析（预测时效性）')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('dat\\ic_decay_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

    return pd.DataFrame({
        '滞后天数': list(lags),
        'IC衰减': ic_decay,
        'Rank_IC衰减': rank_ic_decay
    })



def plot_model_performance_with_matplotlib(pred_label, start_date=None, end_date=None):
    """
    使用matplotlib绘制模型性能评估图表，可指定时间范围

    参数:
    pred_label: DataFrame，包含'label'(实际收益)和预测值列，索引为(datetime, instrument)
    start_date: 开始日期，格式为'YYYY-MM-DD'
    end_date: 结束日期，格式为'YYYY-MM-DD'
    """

    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 准备数据
    if isinstance(pred_label.index, pd.MultiIndex):
        # MultiIndex格式，需要转换为常规格式进行分析
        # 提取预测值列（假设除了'label'列外都是预测值）
        pred_columns = [col for col in pred_label.columns if col != 'label']

        if len(pred_columns) == 0:
            print("错误: 找不到预测值列")
            return None

        # 使用第一个预测值列
        pred_col = pred_columns[0]

        # 按时间筛选数据
        if start_date is not None or end_date is not None:
            # 提取datetime索引
            datetime_idx = pred_label.index.get_level_values('datetime')

            if not isinstance(datetime_idx[0], pd.Timestamp):
                datetime_idx = pd.to_datetime(datetime_idx)

            mask = pd.Series(True, index=pred_label.index)

            if start_date:
                start_dt = pd.to_datetime(start_date)
                mask = mask & (datetime_idx >= start_dt)

            if end_date:
                end_dt = pd.to_datetime(end_date)
                mask = mask & (datetime_idx <= end_dt)

            filtered_data = pred_label[mask].copy()
        else:
            filtered_data = pred_label.copy()

        # 检查和处理NaN值
        print(f"原始数据形状: {filtered_data.shape}")

        # 删除包含NaN的行
        filtered_data = filtered_data.dropna(subset=['label', pred_col])

        print(f"删除NaN后数据形状: {filtered_data.shape}")

        if len(filtered_data) == 0:
            print("错误: 删除NaN后没有数据")
            return None

        # 转换为普通DataFrame以便分析
        y_true = filtered_data['label'].values
        y_pred = filtered_data[pred_col].values

        # 获取日期和股票信息
        dates = filtered_data.index.get_level_values('datetime').unique()
        instruments = filtered_data.index.get_level_values('instrument').unique()

        print(f"模型性能评估数据:")
        print(f"时间范围: {dates.min()} 到 {dates.max()}")
        print(f"交易日数: {len(dates)}")
        print(f"股票数量: {len(instruments)}")
        print(f"总样本数: {len(filtered_data)}")
        print(f"预测值列: {pred_col}")

    else:
        # 假设已经是普通DataFrame格式
        if 'label' not in pred_label.columns:
            print("错误: 找不到'label'列")
            return None

        # 找出预测值列
        pred_columns = [col for col in pred_label.columns if col != 'label']
        if len(pred_columns) == 0:
            print("错误: 找不到预测值列")
            return None

        pred_col = pred_columns[0]

        # 按时间筛选
        if start_date is not None or end_date is not None:
            if not isinstance(pred_label.index, pd.DatetimeIndex):
                print("警告: 索引不是日期类型，无法按时间筛选")
                filtered_data = pred_label.copy()
            else:
                mask = pd.Series(True, index=pred_label.index)

                if start_date:
                    start_dt = pd.to_datetime(start_date)
                    mask = mask & (pred_label.index >= start_dt)

                if end_date:
                    end_dt = pd.to_datetime(end_date)
                    mask = mask & (pred_label.index <= end_dt)

                filtered_data = pred_label[mask].copy()
        else:
            filtered_data = pred_label.copy()

        # 检查和处理NaN值
        print(f"原始数据形状: {filtered_data.shape}")
        filtered_data = filtered_data.dropna(subset=['label', pred_col])
        print(f"删除NaN后数据形状: {filtered_data.shape}")

        if len(filtered_data) == 0:
            print("错误: 删除NaN后没有数据")
            return None

        y_true = filtered_data['label'].values
        y_pred = filtered_data[pred_col].values

        print(f"模型性能评估数据:")
        print(f"样本数: {len(filtered_data)}")
        print(f"预测值列: {pred_col}")

    # 2. 计算模型性能指标
    # 首先检查数据是否有效
    if len(y_true) == 0 or len(y_pred) == 0:
        print("错误: 有效数据为空")
        return None

    if len(y_true) != len(y_pred):
        print(f"错误: 实际值和预测值长度不一致: {len(y_true)} vs {len(y_pred)}")
        return None

    # 检查是否有NaN值（应该已经处理过）
    if np.isnan(y_true).any() or np.isnan(y_pred).any():
        print("警告: 数据中仍有NaN值，正在处理...")
        # 创建一个掩码，标记非NaN值
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[mask]
        y_pred = y_pred[mask]

        if len(y_true) == 0:
            print("错误: 处理NaN后没有有效数据")
            return None

    # 计算基础指标
    try:
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        import scipy.stats as stats

        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)

        # 计算R²，处理可能的数值问题
        try:
            r2 = r2_score(y_true, y_pred)
        except:
            r2 = 0.0
            print("警告: R²计算失败，设置为0")

        # 相关系数
        try:
            pearson_corr, pearson_p = stats.pearsonr(y_true, y_pred)
        except:
            pearson_corr, pearson_p = 0.0, 1.0
            print("警告: Pearson相关系数计算失败")

        try:
            spearman_corr, spearman_p = stats.spearmanr(y_true, y_pred)
        except:
            spearman_corr, spearman_p = 0.0, 1.0
            print("警告: Spearman相关系数计算失败")

        # 方向准确率
        try:
            direction_correct = ((y_true > 0) & (y_pred > 0)).sum() + ((y_true < 0) & (y_pred < 0)).sum()
            direction_accuracy = direction_correct / len(y_true) * 100
        except:
            direction_accuracy = 0.0
            print("警告: 方向准确率计算失败")

        # 分位数回归指标（分组准确率）
        def calculate_quantile_accuracy(y_true, y_pred, n_quantiles=5):
            try:
                # 按预测值分组
                pred_quantiles = pd.qcut(y_pred, n_quantiles, labels=False, duplicates='drop')

                # 计算每组平均实际收益
                group_returns = []
                for q in range(n_quantiles):
                    mask = (pred_quantiles == q)
                    if mask.sum() > 0:
                        group_returns.append(y_true[mask].mean())

                return group_returns
            except:
                print("警告: 分位数计算失败")
                return [0] * n_quantiles

        # 分组收益（按预测值排序分组）
        n_groups = 10
        try:
            sorted_indices = np.argsort(y_pred)
            group_size = len(y_pred) // n_groups

            if group_size == 0:
                print(f"警告: 数据量不足，无法分为{n_groups}组")
                n_groups = min(5, len(y_pred) // 2)
                group_size = len(y_pred) // n_groups if n_groups > 0 else 1

            group_returns = []
            group_preds = []

            for i in range(n_groups):
                start_idx = i * group_size
                end_idx = (i + 1) * group_size if i < n_groups - 1 else len(y_pred)
                group_indices = sorted_indices[start_idx:end_idx]

                if len(group_indices) > 0:
                    group_returns.append(y_true[group_indices].mean())
                    group_preds.append(y_pred[group_indices].mean())
                else:
                    group_returns.append(0)
                    group_preds.append(0)
        except Exception as e:
            print(f"警告: 分组收益计算失败: {e}")
            group_returns = [0] * n_groups
            group_preds = [0] * n_groups

        # 计算单调性指标（组间收益是否单调）
        monotonic_score = 0
        for i in range(1, len(group_returns)):
            if group_returns[i] >= group_returns[i - 1]:
                monotonic_score += 1

        monotonic_percent = monotonic_score / (len(group_returns) - 1) * 100 if len(group_returns) > 1 else 0

    except Exception as e:
        print(f"错误: 计算模型性能指标时发生错误: {e}")
        return None

    # 3. 创建图表
    fig = plt.figure(figsize=(18, 12))

    # 3.1 预测值 vs 实际值散点图
    ax1 = plt.subplot(3, 3, 1)
    try:
        scatter = ax1.scatter(y_pred, y_true, alpha=0.5, s=10, c='blue', edgecolors='none')

        # 添加对角线
        min_val = min(y_pred.min(), y_true.min())
        max_val = max(y_pred.max(), y_true.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, linewidth=2)

        ax1.set_xlabel('预测值')
        ax1.set_ylabel('实际值')
        ax1.set_title('预测值 vs 实际值散点图')
        ax1.grid(True, alpha=0.3)

        # 添加拟合线
        if len(y_pred) > 1:
            try:
                z = np.polyfit(y_pred, y_true, 1)
                p = np.poly1d(z)
                ax1.plot(np.sort(y_pred), p(np.sort(y_pred)), "g-", alpha=0.8, linewidth=2, label='拟合线')
                ax1.legend()
            except:
                pass
    except Exception as e:
        print(f"警告: 绘制散点图时发生错误: {e}")
        ax1.text(0.5, 0.5, '绘图失败', horizontalalignment='center',
                 verticalalignment='center', transform=ax1.transAxes)
        ax1.set_title('预测值 vs 实际值散点图 (绘图失败)')

    # 3.2 残差分布图
    ax2 = plt.subplot(3, 3, 2)
    try:
        residuals = y_true - y_pred
        ax2.hist(residuals, bins=50, alpha=0.7, color='purple', edgecolor='black')
        ax2.axvline(x=0, color='red', linestyle='--', linewidth=1.5)
        ax2.axvline(x=residuals.mean(), color='blue', linestyle='--', linewidth=1.5,
                    label=f'均值: {residuals.mean():.6f}')
        ax2.set_xlabel('残差 (实际值 - 预测值)')
        ax2.set_ylabel('频数')
        ax2.set_title('残差分布')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    except Exception as e:
        print(f"警告: 绘制残差分布图时发生错误: {e}")
        ax2.text(0.5, 0.5, '绘图失败', horizontalalignment='center',
                 verticalalignment='center', transform=ax2.transAxes)
        ax2.set_title('残差分布 (绘图失败)')

    # 3.3 残差 vs 预测值图（检查异方差性）
    ax3 = plt.subplot(3, 3, 3)
    try:
        ax3.scatter(y_pred, residuals, alpha=0.5, s=10, c='green', edgecolors='none')
        ax3.axhline(y=0, color='red', linestyle='--', linewidth=1.5)
        ax3.set_xlabel('预测值')
        ax3.set_ylabel('残差')
        ax3.set_title('残差 vs 预测值 (异方差性检查)')
        ax3.grid(True, alpha=0.3)
    except Exception as e:
        print(f"警告: 绘制残差vs预测值图时发生错误: {e}")
        ax3.text(0.5, 0.5, '绘图失败', horizontalalignment='center',
                 verticalalignment='center', transform=ax3.transAxes)
        ax3.set_title('残差 vs 预测值 (绘图失败)')

    # 3.4 Q-Q图（检查正态性）
    ax4 = plt.subplot(3, 3, 4)
    try:
        stats.probplot(residuals, dist="norm", plot=ax4)
        ax4.get_lines()[0].set_marker('o')
        ax4.get_lines()[0].set_markersize(4)
        ax4.get_lines()[0].set_markerfacecolor('orange')
        ax4.get_lines()[0].set_markeredgecolor('orange')
        ax4.get_lines()[0].set_alpha(0.6)
        ax4.get_lines()[1].set_color('red')
        ax4.get_lines()[1].set_linewidth(2)
        ax4.set_title('残差Q-Q图 (正态性检验)')
        ax4.grid(True, alpha=0.3)
    except Exception as e:
        print(f"警告: 绘制Q-Q图时发生错误: {e}")
        ax4.text(0.5, 0.5, '绘图失败', horizontalalignment='center',
                 verticalalignment='center', transform=ax4.transAxes)
        ax4.set_title('Q-Q图 (绘图失败)')

    # 3.5 分组收益条形图
    ax5 = plt.subplot(3, 3, 5)
    try:
        x_pos = np.arange(len(group_returns))
        bars = ax5.bar(x_pos, group_returns, alpha=0.7, color='steelblue', edgecolor='black')

        # 添加数值标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width() / 2., height + 0.0001,
                     f'{height:.3%}' if height != 0 else '0%',
                     ha='center', va='bottom', fontsize=9)

        ax5.set_xlabel('分组 (按预测值排序)')
        ax5.set_ylabel('平均实际收益')
        ax5.set_title(f'分组收益 (单调性: {monotonic_percent:.1f}%)')
        ax5.set_xticks(x_pos)
        ax5.set_xticklabels([f'G{i + 1}' for i in range(len(group_returns))])
        ax5.grid(True, alpha=0.3, axis='y')
    except Exception as e:
        print(f"警告: 绘制分组收益图时发生错误: {e}")
        ax5.text(0.5, 0.5, '绘图失败', horizontalalignment='center',
                 verticalalignment='center', transform=ax5.transAxes)
        ax5.set_title('分组收益 (绘图失败)')

    # 3.6 预测值分布 vs 实际值分布
    ax6 = plt.subplot(3, 3, 6)
    try:
        ax6.hist(y_pred, bins=50, alpha=0.5, color='blue', label='预测值分布', density=True)
        ax6.hist(y_true, bins=50, alpha=0.5, color='red', label='实际值分布', density=True)
        ax6.set_xlabel('值')
        ax6.set_ylabel('密度')
        ax6.set_title('预测值与实际值分布对比')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
    except Exception as e:
        print(f"警告: 绘制分布对比图时发生错误: {e}")
        ax6.text(0.5, 0.5, '绘图失败', horizontalalignment='center',
                 verticalalignment='center', transform=ax6.transAxes)
        ax6.set_title('分布对比 (绘图失败)')

    # 3.7 时间序列预测误差（如果数据有时序）
    ax7 = plt.subplot(3, 3, 7)
    try:
        if isinstance(pred_label.index, pd.MultiIndex) and len(dates) > 1:
            # 按日期计算平均预测误差
            date_errors = []
            date_list = []

            for date in dates[:min(50, len(dates))]:  # 限制显示前50个交易日
                date_mask = (filtered_data.index.get_level_values('datetime') == date)
                if date_mask.sum() > 0:
                    date_true = filtered_data.loc[date_mask, 'label'].values
                    date_pred = filtered_data.loc[date_mask, pred_col].values

                    # 检查是否有NaN
                    mask = ~(np.isnan(date_true) | np.isnan(date_pred))
                    if mask.sum() > 0:
                        date_true = date_true[mask]
                        date_pred = date_pred[mask]
                        date_error = np.mean(np.abs(date_true - date_pred))
                        date_errors.append(date_error)
                        date_list.append(date)

            if len(date_errors) > 0:
                ax7.plot(date_list, date_errors, 'b-', linewidth=1.5, marker='o', markersize=3)
                ax7.axhline(y=np.mean(date_errors), color='red', linestyle='--',
                            label=f'平均误差: {np.mean(date_errors):.4f}')
                ax7.set_xlabel('日期')
                ax7.set_ylabel('平均绝对误差')
                ax7.set_title('预测误差时间序列 (前50个交易日)')
                ax7.legend()
                ax7.grid(True, alpha=0.3)
                plt.setp(ax7.xaxis.get_majorticklabels(), rotation=45)
            else:
                ax7.text(0.5, 0.5, '无法计算时间序列误差\n数据不足或全部为NaN',
                         horizontalalignment='center', verticalalignment='center',
                         transform=ax7.transAxes, fontsize=10)
                ax7.axis('off')
        else:
            ax7.text(0.5, 0.5, '无时间序列数据\n或数据量不足',
                     horizontalalignment='center', verticalalignment='center',
                     transform=ax7.transAxes, fontsize=12)
            ax7.axis('off')
    except Exception as e:
        print(f"警告: 绘制时间序列误差图时发生错误: {e}")
        ax7.text(0.5, 0.5, '绘图失败', horizontalalignment='center',
                 verticalalignment='center', transform=ax7.transAxes, fontsize=12)
        ax7.axis('off')

    # 3.8 方向准确率热图
    ax8 = plt.subplot(3, 3, 8)
    try:
        # 创建混淆矩阵（简化版：方向正确/错误）
        true_up = (y_true > 0).sum()
        true_down = (y_true <= 0).sum()
        pred_up = (y_pred > 0).sum()
        pred_down = (y_pred <= 0).sum()

        # 计算方向混淆矩阵
        true_up_pred_up = ((y_true > 0) & (y_pred > 0)).sum()
        true_up_pred_down = ((y_true > 0) & (y_pred <= 0)).sum()
        true_down_pred_up = ((y_true <= 0) & (y_pred > 0)).sum()
        true_down_pred_down = ((y_true <= 0) & (y_pred <= 0)).sum()

        confusion_matrix = np.array([[true_up_pred_up, true_up_pred_down],
                                     [true_down_pred_up, true_down_pred_down]])

        # 绘制热图
        im = ax8.imshow(confusion_matrix, cmap='YlOrRd', interpolation='nearest')

        # 添加文本
        for i in range(2):
            for j in range(2):
                text = ax8.text(j, i, f'{confusion_matrix[i, j]}\n({confusion_matrix[i, j] / len(y_true) * 100:.1f}%)',
                                ha="center", va="center", color="black", fontsize=10)

        ax8.set_xticks([0, 1])
        ax8.set_yticks([0, 1])
        ax8.set_xticklabels(['预测上涨', '预测下跌'])
        ax8.set_yticklabels(['实际上涨', '实际下跌'])
        ax8.set_title(f'方向准确率: {direction_accuracy:.1f}%')

        # 添加颜色条
        plt.colorbar(im, ax=ax8, fraction=0.046, pad=0.04)
    except Exception as e:
        print(f"警告: 绘制方向准确率热图时发生错误: {e}")
        ax8.text(0.5, 0.5, '绘图失败', horizontalalignment='center',
                 verticalalignment='center', transform=ax8.transAxes)
        ax8.set_title('方向准确率热图 (绘图失败)')

    # 3.9 性能指标汇总表
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('tight')
    ax9.axis('off')

    try:
        # 准备表格数据
        metrics_data = [
            ['指标', '值', '说明'],
            ['MSE', f'{mse:.6f}', '均方误差'],
            ['RMSE', f'{rmse:.6f}', '均方根误差'],
            ['MAE', f'{mae:.6f}', '平均绝对误差'],
            ['R²', f'{r2:.4f}', '决定系数'],
            ['Pearson相关系数', f'{pearson_corr:.4f}', f'p值: {pearson_p:.6f}'],
            ['Spearman相关系数', f'{spearman_corr:.4f}', f'p值: {spearman_p:.6f}'],
            ['方向准确率', f'{direction_accuracy:.1f}%', '预测方向正确比例'],
            ['单调性得分', f'{monotonic_percent:.1f}%', '分组收益单调递增比例'],
            ['样本数量', f'{len(y_true):,}', '总预测样本数']
        ]

        # 创建表格
        table = ax9.table(cellText=metrics_data,
                          cellLoc='center',
                          loc='center',
                          colWidths=[0.25, 0.25, 0.5])

        # 设置表格样式
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.8)

        # 设置表头颜色
        for i in range(len(metrics_data[0])):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')

        # 设置交替行颜色
        for i in range(1, len(metrics_data)):
            if i % 2 == 0:
                for j in range(len(metrics_data[0])):
                    table[(i, j)].set_facecolor('#f0f0f0')

        ax9.set_title('模型性能指标汇总', fontsize=12, fontweight='bold', y=1.05)
    except Exception as e:
        print(f"警告: 创建性能指标表格时发生错误: {e}")
        ax9.text(0.5, 0.5, '创建表格失败', horizontalalignment='center',
                 verticalalignment='center', transform=ax9.transAxes, fontsize=12)

    # 4. 设置主标题
    date_range_str = ""
    if start_date or end_date:
        date_range_str = f"\n时间范围: {start_date or '开始'} 至 {end_date or '结束'}"

    fig.suptitle(
        f'模型性能评估报告{date_range_str}\n样本数: {len(y_true):,} | R²: {r2:.4f} | 方向准确率: {direction_accuracy:.1f}%',
        fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()

    # 5. 保存图表
    try:
        date_range_str = f"{start_date or 'full'}_{end_date or 'range'}"
        filename = f'dat\\model_performance_matplotlib_{date_range_str}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"模型性能图表已保存为 {filename}")
    except Exception as e:
        print(f"警告: 保存图表时发生错误: {e}")

    # 6. 打印详细性能报告
    print(f"\n{'=' * 70}")
    print("模型性能详细报告:")
    print(f"{'=' * 70}")
    print(f"均方误差 (MSE): {mse:.6f}")
    print(f"均方根误差 (RMSE): {rmse:.6f}")
    print(f"平均绝对误差 (MAE): {mae:.6f}")
    print(f"决定系数 (R²): {r2:.4f}")
    print(f"Pearson相关系数: {pearson_corr:.4f} (p值: {pearson_p:.6f})")
    print(f"Spearman相关系数: {spearman_corr:.4f} (p值: {spearman_p:.6f})")
    print(f"方向准确率: {direction_accuracy:.1f}%")

    if 'residuals' in locals():
        print(f"残差均值: {residuals.mean():.6f}")
        print(f"残差标准差: {residuals.std():.6f}")

    print(f"单调性得分: {monotonic_percent:.1f}%")
    print(f"样本数量: {len(y_true):,}")

    # 分组收益详情
    print(f"\n分组收益详情 (按预测值排序，{len(group_returns)}组):")
    for i, ret in enumerate(group_returns):
        print(f"  第{i + 1}组: {ret:.3%}")

    # 7. 显示图表
    plt.show()

    # 8. 返回计算的相关指标
    performance_metrics = {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'pearson_corr': pearson_corr,
        'pearson_p': pearson_p,
        'spearman_corr': spearman_corr,
        'spearman_p': spearman_p,
        'direction_accuracy': direction_accuracy,
        'monotonic_percent': monotonic_percent,
        'group_returns': group_returns,
        'n_samples': len(y_true)
    }

    if 'residuals' in locals():
        performance_metrics['residual_mean'] = residuals.mean()
        performance_metrics['residual_std'] = residuals.std()

    return performance_metrics


# 简化的版本，更专注于核心功能
def plot_model_performance_simple(pred_label):
    """
    简化的模型性能评估函数

    参数:
    pred_label: DataFrame，包含'label'(实际收益)和预测值列
    """

    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 1. 准备数据
    if isinstance(pred_label.index, pd.MultiIndex):
        # MultiIndex格式
        pred_columns = [col for col in pred_label.columns if col != 'label']

        if len(pred_columns) == 0:
            print("错误: 找不到预测值列")
            return None

        pred_col = pred_columns[0]

        # 删除NaN
        data_clean = pred_label.dropna(subset=['label', pred_col])

        if len(data_clean) == 0:
            print("错误: 删除NaN后没有数据")
            return None

        y_true = data_clean['label'].values
        y_pred = data_clean[pred_col].values

    else:
        # 普通DataFrame格式
        if 'label' not in pred_label.columns:
            print("错误: 找不到'label'列")
            return None

        pred_columns = [col for col in pred_label.columns if col != 'label']
        if len(pred_columns) == 0:
            print("错误: 找不到预测值列")
            return None

        pred_col = pred_columns[0]

        # 删除NaN
        data_clean = pred_label.dropna(subset=['label', pred_col])

        if len(data_clean) == 0:
            print("错误: 删除NaN后没有数据")
            return None

        y_true = data_clean['label'].values
        y_pred = data_clean[pred_col].values

    # 检查数据
    if len(y_true) == 0 or len(y_pred) == 0:
        print("错误: 有效数据为空")
        return None

    print(f"有效样本数: {len(y_true)}")

    # 2. 计算基本指标
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import scipy.stats as stats

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)

    try:
        r2 = r2_score(y_true, y_pred)
    except:
        r2 = 0.0

    try:
        pearson_corr, _ = stats.pearsonr(y_true, y_pred)
    except:
        pearson_corr = 0.0

    # 方向准确率
    try:
        direction_correct = ((y_true > 0) & (y_pred > 0)).sum() + ((y_true < 0) & (y_pred < 0)).sum()
        direction_accuracy = direction_correct / len(y_true) * 100
    except:
        direction_accuracy = 0.0

    # 3. 创建简化的图表
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 3.1 预测值 vs 实际值散点图
    ax1 = axes[0, 0]
    ax1.scatter(y_pred, y_true, alpha=0.3, s=10, c='blue', edgecolors='none')

    # 添加对角线
    min_val = min(y_pred.min(), y_true.min())
    max_val = max(y_pred.max(), y_true.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, linewidth=2)

    ax1.set_xlabel('预测值')
    ax1.set_ylabel('实际值')
    ax1.set_title(f'预测值 vs 实际值\nR²={r2:.4f}, Corr={pearson_corr:.4f}')
    ax1.grid(True, alpha=0.3)

    # 3.2 残差分布
    ax2 = axes[0, 1]
    residuals = y_true - y_pred
    ax2.hist(residuals, bins=50, alpha=0.7, color='purple', edgecolor='black')
    ax2.axvline(x=0, color='red', linestyle='--', linewidth=1.5)
    ax2.set_xlabel('残差 (实际值 - 预测值)')
    ax2.set_ylabel('频数')
    ax2.set_title(f'残差分布\nMSE={mse:.6f}, MAE={mae:.6f}')
    ax2.grid(True, alpha=0.3)

    # 3.3 分组收益
    ax3 = axes[1, 0]

    # 分组
    n_groups = 5
    sorted_indices = np.argsort(y_pred)
    group_size = len(y_pred) // n_groups

    if group_size == 0:
        n_groups = min(3, len(y_pred))
        group_size = len(y_pred) // n_groups if n_groups > 0 else 1

    group_returns = []

    for i in range(n_groups):
        start_idx = i * group_size
        end_idx = (i + 1) * group_size if i < n_groups - 1 else len(y_pred)
        group_indices = sorted_indices[start_idx:end_idx]

        if len(group_indices) > 0:
            group_returns.append(y_true[group_indices].mean())
        else:
            group_returns.append(0)

    x_pos = np.arange(len(group_returns))
    bars = ax3.bar(x_pos, group_returns, alpha=0.7, color='steelblue', edgecolor='black')

    # 添加数值标签
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2., height + 0.0001,
                 f'{height:.3%}' if height != 0 else '0%',
                 ha='center', va='bottom', fontsize=9)

    ax3.set_xlabel('分组 (按预测值排序)')
    ax3.set_ylabel('平均实际收益')
    ax3.set_title(f'分组收益 ({n_groups}组)\n方向准确率: {direction_accuracy:.1f}%')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f'G{i + 1}' for i in range(len(group_returns))])
    ax3.grid(True, alpha=0.3, axis='y')

    # 3.4 指标汇总
    ax4 = axes[1, 1]
    ax4.axis('tight')
    ax4.axis('off')

    # 准备表格数据
    metrics_data = [
        ['指标', '值'],
        ['样本数', f'{len(y_true):,}'],
        ['MSE', f'{mse:.6f}'],
        ['RMSE', f'{rmse:.6f}'],
        ['MAE', f'{mae:.6f}'],
        ['R²', f'{r2:.4f}'],
        ['Pearson相关系数', f'{pearson_corr:.4f}'],
        ['方向准确率', f'{direction_accuracy:.1f}%']
    ]

    # 创建表格
    table = ax4.table(cellText=metrics_data,
                      cellLoc='center',
                      loc='center',
                      colWidths=[0.4, 0.6])

    # 设置表格样式
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.5)

    # 设置表头颜色
    for i in range(len(metrics_data[0])):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # 设置交替行颜色
    for i in range(1, len(metrics_data)):
        if i % 2 == 0:
            for j in range(len(metrics_data[0])):
                table[(i, j)].set_facecolor('#f0f0f0')

    ax4.set_title('模型性能指标汇总', fontsize=12, fontweight='bold', y=1.05)

    plt.suptitle(f'模型性能评估 - 样本数: {len(y_true):,}', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    # 保存图表
    try:
        plt.savefig('dat\\model_performance_simple.png', dpi=300, bbox_inches='tight')
        print("图表已保存为 model_performance_simple.png")
    except:
        pass

    plt.show()

    # 打印报告
    print(f"\n{'=' * 60}")
    print("模型性能报告:")
    print(f"{'=' * 60}")
    print(f"样本数: {len(y_true):,}")
    print(f"MSE: {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"R²: {r2:.4f}")
    print(f"Pearson相关系数: {pearson_corr:.4f}")
    print(f"方向准确率: {direction_accuracy:.1f}%")

    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'pearson_corr': pearson_corr,
        'direction_accuracy': direction_accuracy,
        'n_samples': len(y_true)
    }

# 辅助函数：专门处理Qlib的MultiIndex格式数据
def plot_qlib_model_performance(pred_label, pred_col_name='score', start_date=None, end_date=None):
    """
    专门处理Qlib格式的模型性能评估

    参数:
    pred_label: Qlib格式的DataFrame，MultiIndex为(datetime, instrument)
    pred_col_name: 预测值的列名，默认为'score'
    start_date: 开始日期
    end_date: 结束日期
    """

    # 检查pred_label格式
    if not isinstance(pred_label.index, pd.MultiIndex):
        print("警告: pred_label不是MultiIndex格式，尝试使用通用函数")
        return plot_model_performance_with_matplotlib(pred_label, start_date, end_date)

    # 确保有label列
    if 'label' not in pred_label.columns:
        print("错误: pred_label没有'label'列")
        return None

    # 确保有预测值列
    if pred_col_name not in pred_label.columns:
        # 尝试找到预测值列
        pred_cols = [col for col in pred_label.columns if col != 'label']
        if len(pred_cols) == 0:
            print("错误: 找不到预测值列")
            return None
        pred_col_name = pred_cols[0]
        print(f"使用预测值列: {pred_col_name}")

    # 重命名预测值列为标准名称以便处理
    data_renamed = pred_label.rename(columns={pred_col_name: 'pred'})

    # 提取datetime索引用于时间筛选
    datetime_idx = data_renamed.index.get_level_values('datetime')

    if not isinstance(datetime_idx[0], pd.Timestamp):
        datetime_idx = pd.to_datetime(datetime_idx)

    # 按时间筛选
    mask = pd.Series(True, index=data_renamed.index)

    if start_date:
        start_dt = pd.to_datetime(start_date)
        mask = mask & (datetime_idx >= start_dt)

    if end_date:
        end_dt = pd.to_datetime(end_date)
        mask = mask & (datetime_idx <= end_dt)

    filtered_data = data_renamed[mask]

    if len(filtered_data) == 0:
        print(f"警告: 在时间范围 {start_date} 到 {end_date} 内没有数据")
        return None

    # 准备用于绘制的数据
    y_true = filtered_data['label'].values
    y_pred = filtered_data['pred'].values

    # 打印数据信息
    dates = filtered_data.index.get_level_values('datetime').unique()
    instruments = filtered_data.index.get_level_values('instrument').unique()

    print(f"模型性能评估 - Qlib格式数据:")
    print(f"时间范围: {dates.min()} 到 {dates.max()}")
    print(f"交易日数: {len(dates)}")
    print(f"股票数量: {len(instruments)}")
    print(f"总样本数: {len(filtered_data)}")
    print(f"预测值列: {pred_col_name}")

    # 调用主绘图函数（将数据转换为普通DataFrame格式）
    plot_df = pd.DataFrame({
        'label': y_true,
        'pred': y_pred
    })

    return plot_model_performance_with_matplotlib(plot_df, start_date, end_date)

'''
# 使用示例
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    # 示例1：使用通用函数
    # 生成示例数据
    np.random.seed(42)
    n_samples = 1000
    y_true_sample = np.random.randn(n_samples) * 0.02  # 实际收益
    y_pred_sample = y_true_sample + np.random.randn(n_samples) * 0.01  # 预测收益（加入噪声）

    sample_data = pd.DataFrame({
        'label': y_true_sample,
        'pred': y_pred_sample
    })

    print("示例1: 通用数据模型性能评估")
    metrics = plot_model_performance_with_matplotlib(sample_data)

    # 示例2：模拟Qlib格式数据
    print("\n" + "=" * 70)
    print("示例2: Qlib格式数据模型性能评估")

    # 创建模拟的Qlib格式数据
    dates = pd.date_range('2020-01-01', periods=20, freq='D')
    instruments = [f'SH600{i:03d}' for i in range(1, 51)]

    # 创建MultiIndex
    idx = pd.MultiIndex.from_product([dates, instruments], names=['datetime', 'instrument'])

    # 创建数据
    np.random.seed(42)
    n_total = len(dates) * len(instruments)
    labels = np.random.randn(n_total) * 0.02
    predictions = labels + np.random.randn(n_total) * 0.01

    qlib_data = pd.DataFrame({
        'label': labels,
        'score': predictions
    }, index=idx)

    # 使用专门处理Qlib格式的函数
    qlib_metrics = plot_qlib_model_performance(
        qlib_data,
        pred_col_name='score',
        start_date='2020-01-05',
        end_date='2020-01-15'
    )
'''


'''def plot_backtest_with_matplotlib(report_df):
    """使用matplotlib绘制回测图表"""
    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    # 1. 累计收益曲线
    ax1 = axes[0]
    if 'return' in report_df.columns and 'bench' in report_df.columns:
        cumulative_returns = (1 + report_df['return']).cumprod()
        cumulative_bench = (1 + report_df['bench']).cumprod()

        ax1.plot(cumulative_returns.index, cumulative_returns.values,
                 label='策略收益', linewidth=2)
        ax1.plot(cumulative_bench.index, cumulative_bench.values,
                 label='基准收益', linewidth=2, linestyle='--')
        ax1.set_title('累计收益对比')
        ax1.set_ylabel('累计收益')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

    # 2. 每日收益
    ax2 = axes[1]
    if 'return' in report_df.columns:
        ax2.bar(report_df.index, report_df['return'], alpha=0.5, width=0.8)
        ax2.axhline(y=0, color='black', linewidth=0.5)
        ax2.set_title('每日收益率')
        ax2.set_ylabel('收益率')
        ax2.grid(True, alpha=0.3)

    # 3. 回撤曲线
    ax3 = axes[2]
    if 'return' in report_df.columns:
        cumulative = (1 + report_df['return']).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max

        ax3.fill_between(drawdown.index, drawdown.values, 0,
                         where=drawdown.values < 0, color='red', alpha=0.3)
        ax3.plot(drawdown.index, drawdown.values, color='darkred', linewidth=1)
        ax3.set_title('回撤曲线')
        ax3.set_xlabel('日期')
        ax3.set_ylabel('回撤')
        ax3.grid(True, alpha=0.3)

        # 标记最大回撤
        max_dd = drawdown.min()
        max_dd_date = drawdown.idxmin()
        ax3.axvline(x=max_dd_date, color='blue', linestyle=':', alpha=0.5)
        ax3.text(max_dd_date, max_dd, f'最大回撤: {max_dd:.2%}',
                 fontsize=9, verticalalignment='top')

    plt.tight_layout()

    # 保存图表
    plt.savefig('backtest_matplotlib.png', dpi=300, bbox_inches='tight')
    print("Matplotlib图表已保存为 backtest_matplotlib.png")

    # 显示图表
    plt.show()
'''


def plot_strategy_turnover_and_alpha_analysis(report_df, positions_df=None, start_date=None, end_date=None,
                                              cost_rate=0.0015, cost_type='both'):
    """
    绘制策略换手率和Alpha分析图表，准确反映交易频率与成本影响

    参数:
    report_df: 回测报告DataFrame，索引为日期
    positions_df: 持仓数据DataFrame（可选），用于计算换手率
    start_date: 开始日期，格式为'YYYY-MM-DD'
    end_date: 结束日期，格式为'YYYY-MM-DD'
    cost_rate: 单边交易成本率，默认0.15%
    cost_type: 成本类型，'both'（双边成本），'one_way'（单边成本）
    """

    # 1. 筛选指定时间范围的数据
    if start_date is not None or end_date is not None:
        if not isinstance(report_df.index, pd.DatetimeIndex):
            report_df.index = pd.to_datetime(report_df.index)

        mask = pd.Series(True, index=report_df.index)

        if start_date:
            start_dt = pd.to_datetime(start_date)
            mask = mask & (report_df.index >= start_dt)

        if end_date:
            end_dt = pd.to_datetime(end_date)
            mask = mask & (report_df.index <= end_dt)

        filtered_report = report_df[mask].copy()

        if len(filtered_report) == 0:
            print(f"警告：在时间范围 {start_date} 到 {end_date} 内没有数据")
            return
    else:
        filtered_report = report_df.copy()

    print(f"分析数据时间范围: {filtered_report.index.min()} 到 {filtered_report.index.max()}")
    print(f"分析数据行数: {len(filtered_report)}")

    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 2. 计算换手率（策略交易频率）
    # 方法1：如果已有换手率数据
    if 'turnover' in filtered_report.columns:
        turnover_series = filtered_report['turnover']
        print("使用报告中的换手率数据")

    # 方法2：通过持仓数据计算换手率
    elif positions_df is not None:
        print("通过持仓数据计算换手率...")
        turnover_series = calculate_turnover_from_positions(positions_df, filtered_report)

    # 方法3：如果没有换手率数据，使用Qlib的默认方式估算
    else:
        print("警告：没有换手率数据，使用收益波动率估算")
        # 使用收益波动率作为交易频率的代理变量（简单估算）
        turnover_series = filtered_report['return'].rolling(window=5).std() * 10  # 缩放因子

    # 3. 计算Alpha和考虑成本的Alpha
    if 'return' in filtered_report.columns and 'bench' in filtered_report.columns:
        # 原始Alpha（策略超额收益）
        filtered_report['alpha'] = filtered_report['return'] - filtered_report['bench']

        # 累计Alpha
        cumulative_alpha = (1 + filtered_report['alpha']).cumprod()

        # Alpha回撤
        running_max_alpha = cumulative_alpha.expanding().max()
        alpha_drawdown = (cumulative_alpha - running_max_alpha) / running_max_alpha

        # 计算考虑交易成本的Alpha
        # 换手率 = 交易金额 / 平均市值，成本 = 换手率 × 成本率
        if cost_type == 'both':
            # 双边成本：买入和卖出都产生成本
            total_cost_rate = turnover_series * cost_rate * 2
        else:
            # 单边成本
            total_cost_rate = turnover_series * cost_rate

        # 考虑成本后的Alpha = 原始Alpha - 交易成本
        filtered_report['alpha_with_cost'] = filtered_report['alpha'] - total_cost_rate

        # 累计考虑成本的Alpha
        cumulative_alpha_with_cost = (1 + filtered_report['alpha_with_cost']).cumprod()

        # 成本导致的Alpha衰减
        alpha_cost_decay = (cumulative_alpha - cumulative_alpha_with_cost) / cumulative_alpha

    else:
        print("错误：缺少收益或基准数据")
        return None

    # 4. 创建图表
    fig = plt.figure(figsize=(16, 14))

    # 4.1 累计Alpha对比（原始 vs 考虑成本）
    ax1 = plt.subplot(4, 3, 1)
    ax1.plot(cumulative_alpha.index, cumulative_alpha.values,
             label=f'原始Alpha', linewidth=2, color='blue')
    ax1.plot(cumulative_alpha_with_cost.index, cumulative_alpha_with_cost.values,
             label=f'考虑成本Alpha (成本率: {cost_rate:.3%})', linewidth=2, color='red', linestyle='--')
    ax1.axhline(y=1, color='black', linestyle=':', linewidth=1, alpha=0.5)

    # 计算并显示关键Alpha指标
    total_alpha = cumulative_alpha.iloc[-1] - 1 if len(cumulative_alpha) > 0 else 0
    total_alpha_cost = cumulative_alpha_with_cost.iloc[-1] - 1 if len(cumulative_alpha_with_cost) > 0 else 0
    alpha_decay_pct = (total_alpha - total_alpha_cost) / abs(total_alpha) * 100 if total_alpha != 0 else 0

    ax1.set_title(
        f'累计Alpha对比\n原始Alpha: {total_alpha:.2%} | 考虑成本: {total_alpha_cost:.2%} | 衰减: {alpha_decay_pct:.1f}%')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('累计Alpha')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    # 4.2 策略换手率（交易频率）分析
    ax2 = plt.subplot(4, 3, 2)
    ax2.plot(turnover_series.index, turnover_series.values,
             color='purple', linewidth=1.5, alpha=0.8, label='日度换手率')

    # 计算移动平均换手率
    turnover_ma = turnover_series.rolling(window=20).mean()
    ax2.plot(turnover_ma.index, turnover_ma.values,
             color='orange', linewidth=2, label='20日移动平均')

    ax2.fill_between(turnover_series.index, 0, turnover_series.values,
                     alpha=0.2, color='purple')

    # 显示换手率统计
    avg_turnover = turnover_series.mean()
    median_turnover = turnover_series.median()
    ax2.axhline(y=avg_turnover, color='red', linestyle='--',
                label=f'均值: {avg_turnover:.2%}')

    ax2.set_title(f'策略换手率分析\n均值: {avg_turnover:.2%} | 中位数: {median_turnover:.2%}')
    ax2.set_xlabel('日期')
    ax2.set_ylabel('换手率')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

    # 4.3 换手率分布与成本影响
    ax3 = plt.subplot(4, 3, 3)

    # 换手率分布直方图
    n, bins, patches = ax3.hist(turnover_series, bins=30, alpha=0.7,
                                color='purple', edgecolor='black', density=True)

    # 添加正态分布曲线
    from scipy.stats import norm
    mu, std = turnover_series.mean(), turnover_series.std()
    x = np.linspace(turnover_series.min(), turnover_series.max(), 100)
    p = norm.pdf(x, mu, std)
    ax3.plot(x, p, 'k', linewidth=2, label='正态分布拟合')

    ax3.axvline(x=mu, color='red', linestyle='--', linewidth=2,
                label=f'均值: {mu:.2%}')
    ax3.axvline(x=median_turnover, color='blue', linestyle=':', linewidth=2,
                label=f'中位数: {median_turnover:.2%}')

    ax3.set_title('换手率分布')
    ax3.set_xlabel('换手率')
    ax3.set_ylabel('密度')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4.4 Alpha回撤分析
    ax4 = plt.subplot(4, 3, 4)
    ax4.fill_between(alpha_drawdown.index, alpha_drawdown.values, 0,
                     where=alpha_drawdown.values < 0, color='red', alpha=0.3, label='Alpha回撤')
    ax4.plot(alpha_drawdown.index, alpha_drawdown.values,
             color='darkred', linewidth=1.5, alpha=0.8)

    # 标记最大Alpha回撤
    if len(alpha_drawdown) > 0:
        max_alpha_dd = alpha_drawdown.min()
        max_alpha_dd_date = alpha_drawdown.idxmin()
        ax4.axvline(x=max_alpha_dd_date, color='blue', linestyle=':', alpha=0.7, linewidth=1.5)
        ax4.text(max_alpha_dd_date, max_alpha_dd * 0.9,
                 f'最大Alpha回撤: {max_alpha_dd:.2%}\n{max_alpha_dd_date.strftime("%Y-%m-%d")}',
                 fontsize=8, verticalalignment='top', horizontalalignment='center',
                 bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

    ax4.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    ax4.set_title('Alpha回撤曲线')
    ax4.set_xlabel('日期')
    ax4.set_ylabel('Alpha回撤')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)

    # 4.5 换手率与Alpha相关性分析
    ax5 = plt.subplot(4, 3, 5)

    # 计算换手率与Alpha的相关性
    if len(turnover_series) == len(filtered_report['alpha']):
        # 散点图
        scatter = ax5.scatter(turnover_series.values, filtered_report['alpha'].values,
                              alpha=0.5, s=20, c='green', edgecolors='none')

        # 计算相关性
        corr = np.corrcoef(turnover_series.values, filtered_report['alpha'].values)[0, 1]

        # 添加回归线
        if not np.isnan(corr) and len(turnover_series) > 2:
            z = np.polyfit(turnover_series.values, filtered_report['alpha'].values, 1)
            p = np.poly1d(z)
            ax5.plot(np.sort(turnover_series.values), p(np.sort(turnover_series.values)),
                     "r-", alpha=0.8, linewidth=2, label=f'回归线 (r={corr:.3f})')

        ax5.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        ax5.axvline(x=turnover_series.mean(), color='blue', linestyle='--', linewidth=1, alpha=0.5)

        ax5.set_title(f'换手率与Alpha相关性\n相关系数: {corr:.3f}')
        ax5.set_xlabel('换手率')
        ax5.set_ylabel('Alpha')
        ax5.legend()
        ax5.grid(True, alpha=0.3)

    # 4.6 成本对Alpha的累积影响
    ax6 = plt.subplot(4, 3, 6)

    # 计算累计成本
    cumulative_cost = (total_cost_rate / (1 + filtered_report['alpha'])).cumsum()

    ax6.plot(alpha_cost_decay.index, alpha_cost_decay.values * 100,
             color='darkorange', linewidth=2, label='Alpha衰减百分比')
    ax6.fill_between(alpha_cost_decay.index, 0, alpha_cost_decay.values * 100,
                     alpha=0.3, color='orange')

    total_decay = alpha_cost_decay.iloc[-1] * 100 if len(alpha_cost_decay) > 0 else 0
    ax6.set_title(f'交易成本对Alpha的累积影响\n总衰减: {total_decay:.2f}%')
    ax6.set_xlabel('日期')
    ax6.set_ylabel('Alpha衰减 (%)')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    plt.setp(ax6.xaxis.get_majorticklabels(), rotation=45)

    # 4.7 换手率与收益波动率关系
    ax7 = plt.subplot(4, 3, 7)

    if 'return' in filtered_report.columns:
        # 计算滚动波动率
        rolling_vol = filtered_report['return'].rolling(window=20).std() * np.sqrt(252)

        ax7.scatter(turnover_series.values, rolling_series.values if 'rolling_series' in locals() else
        filtered_report['return'].rolling(window=20).std().values,
                    alpha=0.5, s=20, c='blue', edgecolors='none')

        ax7.set_title('换手率与收益波动率关系')
        ax7.set_xlabel('换手率')
        ax7.set_ylabel('收益波动率 (20日滚动)')
        ax7.grid(True, alpha=0.3)

    # 4.8 月度换手率统计
    ax8 = plt.subplot(4, 3, 8)

    # 按月度统计换手率
    if isinstance(turnover_series.index, pd.DatetimeIndex):
        #monthly_turnover = turnover_series.resample('M').mean()
        monthly_turnover = turnover_series.resample('ME').mean()

        x_pos = np.arange(len(monthly_turnover))
        bars = ax8.bar(x_pos, monthly_turnover.values, alpha=0.7, color='teal', edgecolor='black')

        # 添加数值标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            if not np.isnan(height):
                ax8.text(bar.get_x() + bar.get_width() / 2., height + 0.001,
                         f'{height:.2%}', ha='center', va='bottom', fontsize=8, rotation=90)

        ax8.set_title('月度平均换手率')
        ax8.set_xlabel('月份')
        ax8.set_ylabel('换手率')
        ax8.set_xticks(x_pos)
        ax8.set_xticklabels([d.strftime('%Y-%m') for d in monthly_turnover.index], rotation=90)
        ax8.grid(True, alpha=0.3, axis='y')

    # 4.9 不同换手率区间的Alpha表现
    ax9 = plt.subplot(4, 3, 9)

    # 按换手率分位数分组
    n_groups = 5
    turnover_quantiles = pd.qcut(turnover_series, n_groups, labels=False, duplicates='drop')

    group_alphas = []
    group_labels = []

    for q in range(n_groups):
        mask = (turnover_quantiles == q)
        if mask.sum() > 0:
            group_alpha = filtered_report.loc[mask, 'alpha'].mean()
            group_alphas.append(group_alpha)
            turnover_range = turnover_series[mask]
            group_labels.append(f'Q{q + 1}\n({turnover_range.min():.2%}-{turnover_range.max():.2%})')

    if group_alphas:
        x_pos = np.arange(len(group_alphas))
        bars = ax9.bar(x_pos, group_alphas, alpha=0.7, color='steelblue', edgecolor='black')

        # 添加数值标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax9.text(bar.get_x() + bar.get_width() / 2., height + (0.0001 if height >= 0 else -0.0005),
                     f'{height:.4%}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=9)

        ax9.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        ax9.set_title('不同换手率区间的Alpha表现')
        ax9.set_xlabel('换手率分位数 (低→高)')
        ax9.set_ylabel('平均Alpha')
        ax9.set_xticks(x_pos)
        ax9.set_xticklabels(group_labels)
        ax9.grid(True, alpha=0.3, axis='y')

    # 4.10 交易成本敏感性分析
    ax10 = plt.subplot(4, 3, 10)

    # 测试不同成本率下的Alpha衰减
    cost_rates = np.linspace(0.0005, 0.005, 10)  # 0.05% 到 0.5%
    alpha_decays = []

    for rate in cost_rates:
        if cost_type == 'both':
            total_cost = turnover_series * rate * 2
        else:
            total_cost = turnover_series * rate

        alpha_with_cost = filtered_report['alpha'] - total_cost
        cumulative_alpha_cost = (1 + alpha_with_cost).cumprod()
        total_alpha_cost = cumulative_alpha_cost.iloc[-1] - 1 if len(cumulative_alpha_cost) > 0 else 0
        decay_pct = (total_alpha - total_alpha_cost) / abs(total_alpha) * 100 if total_alpha != 0 else 0
        alpha_decays.append(decay_pct)

    ax10.plot(cost_rates * 10000, alpha_decays, 'b-o', linewidth=2, markersize=6)
    ax10.axvline(x=cost_rate * 10000, color='red', linestyle='--',
                 label=f'当前成本率: {cost_rate * 10000:.1f} bp')
    ax10.set_title('交易成本敏感性分析')
    ax10.set_xlabel('交易成本率 (基点)')
    ax10.set_ylabel('Alpha衰减 (%)')
    ax10.legend()
    ax10.grid(True, alpha=0.3)

    # 4.11 换手率与夏普比率关系
    ax11 = plt.subplot(4, 3, 11)

    # 计算不同换手率下的夏普比率
    turnover_bins = np.percentile(turnover_series.dropna(), [0, 25, 50, 75, 100])
    sharpe_ratios = []

    for i in range(len(turnover_bins) - 1):
        mask = (turnover_series >= turnover_bins[i]) & (turnover_series <= turnover_bins[i + 1])
        if mask.sum() > 10:  # 至少10个样本
            returns = filtered_report.loc[mask, 'return']
            if len(returns) > 1 and returns.std() > 0:
                sharpe = (returns.mean() * 252) / (returns.std() * np.sqrt(252))
                sharpe_ratios.append(sharpe)
            else:
                sharpe_ratios.append(0)
        else:
            sharpe_ratios.append(0)

    if sharpe_ratios:
        x_pos = np.arange(len(sharpe_ratios))
        bars = ax11.bar(x_pos, sharpe_ratios, alpha=0.7, color='green', edgecolor='black')

        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax11.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                      f'{height:.2f}', ha='center', va='bottom', fontsize=9)

        ax11.set_title('不同换手率区间的夏普比率')
        ax11.set_xlabel('换手率区间')
        ax11.set_ylabel('夏普比率')
        ax11.set_xticks(x_pos)
        ax11.set_xticklabels(['极低', '低', '中', '高'])
        ax11.grid(True, alpha=0.3, axis='y')

    # 4.12 关键指标汇总表
    ax12 = plt.subplot(4, 3, 12)
    ax12.axis('tight')
    ax12.axis('off')

    # 计算关键指标
    metrics_data = [
        ['指标', '值', '说明'],
        ['平均换手率', f'{avg_turnover:.2%}', '策略交易频率'],
        ['换手率波动', f'{turnover_series.std():.2%}', '交易稳定性'],
        ['最高换手率', f'{turnover_series.max():.2%}', '最大交易强度'],
        ['原始Alpha', f'{total_alpha:.2%}', '不考虑成本'],
        ['考虑成本Alpha', f'{total_alpha_cost:.2%}', f'成本率: {cost_rate:.3%}'],
        ['Alpha衰减', f'{alpha_decay_pct:.1f}%', '成本导致的损失'],
        ['Alpha胜率', f'{(filtered_report["alpha"] > 0).mean() * 100:.1f}%', 'Alpha正收益比例'],
        ['Alpha夏普比率', f'{calculate_alpha_sharpe(filtered_report["alpha"]):.2f}', '风险调整后收益'],
        ['最大Alpha回撤', f'{max_alpha_dd:.2%}' if "max_alpha_dd" in locals() else 'N/A', 'Alpha最大亏损'],
        ['换手率-Alpha相关性', f'{corr:.3f}' if "corr" in locals() else 'N/A', '交易频率与超额收益关系'],
        ['年化换手成本', f'{(avg_turnover * cost_rate * (2 if cost_type == "both" else 1) * 252):.2%}',
         '年化交易成本估算']
    ]

    # 创建表格
    table = ax12.table(cellText=metrics_data,
                       cellLoc='center',
                       loc='center',
                       colWidths=[0.25, 0.25, 0.5])

    # 设置表格样式
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)

    # 设置表头颜色
    for i in range(len(metrics_data[0])):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # 设置交替行颜色
    for i in range(1, len(metrics_data)):
        if i % 2 == 0:
            for j in range(len(metrics_data[0])):
                table[(i, j)].set_facecolor('#f0f0f0')

    ax12.set_title('关键指标汇总', fontsize=11, fontweight='bold', y=1.05)

    # 5. 设置主标题
    date_range_str = f"{start_date or filtered_report.index.min().strftime('%Y-%m-%d')} 至 {end_date or filtered_report.index.max().strftime('%Y-%m-%d')}"
    fig.suptitle(
        f'策略换手率与Alpha分析报告\n{date_range_str}\n交易成本率: {cost_rate:.3%} ({cost_type} costs) | 平均换手率: {avg_turnover:.2%}',
        fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()

    # 6. 保存图表
    date_range_str = f"{start_date or 'full'}_{end_date or 'range'}"
    filename = f'dat\\strategy_turnover_alpha_analysis_{date_range_str}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n策略换手率与Alpha分析图表已保存为 {filename}")

    # 7. 显示图表
    plt.show()

    # 8. 返回计算结果
    results = {
        'filtered_report': filtered_report,
        'turnover_series': turnover_series,
        'cumulative_alpha': cumulative_alpha,
        'cumulative_alpha_with_cost': cumulative_alpha_with_cost,
        'alpha_drawdown': alpha_drawdown,
        'avg_turnover': avg_turnover,
        'total_alpha': total_alpha,
        'total_alpha_cost': total_alpha_cost,
        'alpha_decay_pct': alpha_decay_pct
    }

    return results


# 辅助函数：从持仓数据计算换手率
def calculate_turnover_from_positions(positions_df, report_df):
    """
    从持仓数据计算策略换手率

    换手率 = 当日买卖金额绝对值之和 / (期初市值 + 期末市值) / 2

    参数:
    positions_df: 持仓数据，包含日期和持仓市值
    report_df: 回测报告，用于获取总市值

    返回:
    turnover_series: 换手率时间序列
    """

    # 确保索引是datetime
    if not isinstance(positions_df.index, pd.DatetimeIndex):
        positions_df.index = pd.to_datetime(positions_df.index)

    # 按日期计算持仓变化
    turnover_list = []
    dates = []

    # 获取每日持仓市值
    if 'portfolio_value' in report_df.columns:
        portfolio_values = report_df['portfolio_value']
    else:
        # 如果没有组合市值数据，使用持仓数据估算
        portfolio_values = positions_df.sum(axis=1)

    # 按日期排序
    positions_df = positions_df.sort_index()
    portfolio_values = portfolio_values.sort_index()

    for i in range(1, len(positions_df)):
        current_date = positions_df.index[i]
        prev_date = positions_df.index[i - 1]

        # 获取当前和前一日的持仓
        current_pos = positions_df.loc[current_date]
        prev_pos = positions_df.loc[prev_date]

        # 计算持仓变化（绝对值之和）
        position_change = abs(current_pos - prev_pos).sum()

        # 计算平均市值
        if current_date in portfolio_values.index and prev_date in portfolio_values.index:
            avg_portfolio_value = (portfolio_values.loc[current_date] + portfolio_values.loc[prev_date]) / 2
        else:
            avg_portfolio_value = portfolio_values.mean()

        # 计算换手率
        if avg_portfolio_value > 0:
            turnover = position_change / avg_portfolio_value
        else:
            turnover = 0

        turnover_list.append(turnover)
        dates.append(current_date)

    turnover_series = pd.Series(turnover_list, index=dates)

    # 对齐到报告日期
    turnover_aligned = turnover_series.reindex(report_df.index, method='ffill').fillna(0)

    return turnover_aligned


# 辅助函数：计算Alpha夏普比率
def calculate_alpha_sharpe(alpha_series, periods_per_year=252):
    """计算Alpha的夏普比率"""
    if len(alpha_series) < 2:
        return 0

    annualized_return = alpha_series.mean() * periods_per_year
    annualized_vol = alpha_series.std() * np.sqrt(periods_per_year)

    if annualized_vol > 0:
        return annualized_return / annualized_vol
    else:
        return 0


# 简化版本：核心图表
def plot_simple_turnover_alpha_analysis(report_df, cost_rate=0.0015):
    """
    简化的换手率和Alpha分析（4个核心图表）
    """

    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 检查必要数据
    if 'return' not in report_df.columns or 'bench' not in report_df.columns:
        print("错误：缺少收益或基准数据")
        return

    if 'turnover' not in report_df.columns:
        print("警告：缺少换手率数据")
        # 使用收益波动率估算
        turnover_series = report_df['return'].rolling(window=5).std() * 10
    else:
        turnover_series = report_df['turnover']

    # 计算Alpha
    report_df['alpha'] = report_df['return'] - report_df['bench']

    # 计算考虑成本的Alpha
    total_cost_rate = turnover_series * cost_rate * 2  # 双边成本
    report_df['alpha_with_cost'] = report_df['alpha'] - total_cost_rate

    # 累计Alpha
    cumulative_alpha = (1 + report_df['alpha']).cumprod()
    cumulative_alpha_cost = (1 + report_df['alpha_with_cost']).cumprod()

    # Alpha回撤
    running_max_alpha = cumulative_alpha.expanding().max()
    alpha_drawdown = (cumulative_alpha - running_max_alpha) / running_max_alpha

    # 关键指标
    total_alpha = cumulative_alpha.iloc[-1] - 1 if len(cumulative_alpha) > 0 else 0
    total_alpha_cost = cumulative_alpha_cost.iloc[-1] - 1 if len(cumulative_alpha_cost) > 0 else 0
    alpha_decay_pct = (total_alpha - total_alpha_cost) / abs(total_alpha) * 100 if total_alpha != 0 else 0
    avg_turnover = turnover_series.mean()

    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. 累计Alpha对比
    ax1 = axes[0, 0]
    ax1.plot(cumulative_alpha.index, cumulative_alpha.values, 'b-', linewidth=2, label='原始Alpha')
    ax1.plot(cumulative_alpha_cost.index, cumulative_alpha_cost.values, 'r--', linewidth=2, label='考虑成本Alpha')
    ax1.axhline(y=1, color='black', linestyle=':', alpha=0.5)
    ax1.set_title(
        f'累计Alpha对比\n原始: {total_alpha:.2%} | 考虑成本: {total_alpha_cost:.2%} | 衰减: {alpha_decay_pct:.1f}%')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('累计Alpha')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    # 2. 策略换手率
    ax2 = axes[0, 1]
    ax2.plot(turnover_series.index, turnover_series.values, 'purple', linewidth=1.5)
    ax2.fill_between(turnover_series.index, 0, turnover_series.values, alpha=0.2, color='purple')
    ax2.axhline(y=avg_turnover, color='red', linestyle='--', label=f'均值: {avg_turnover:.2%}')
    ax2.set_title(f'策略换手率 (交易频率)\n均值: {avg_turnover:.2%}')
    ax2.set_xlabel('日期')
    ax2.set_ylabel('换手率')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

    # 3. Alpha回撤
    ax3 = axes[1, 0]
    ax3.fill_between(alpha_drawdown.index, alpha_drawdown.values, 0,
                     where=alpha_drawdown.values < 0, color='red', alpha=0.3)
    ax3.plot(alpha_drawdown.index, alpha_drawdown.values, 'darkred', linewidth=1)

    if len(alpha_drawdown) > 0:
        max_dd = alpha_drawdown.min()
        ax3.text(0.05, 0.95, f'最大Alpha回撤: {max_dd:.2%}',
                 transform=ax3.transAxes, fontsize=10,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

    ax3.set_title('Alpha回撤曲线')
    ax3.set_xlabel('日期')
    ax3.set_ylabel('Alpha回撤')
    ax3.grid(True, alpha=0.3)
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)

    # 4. 换手率与Alpha关系
    ax4 = axes[1, 1]
    scatter = ax4.scatter(turnover_series.values, report_df['alpha'].values,
                          alpha=0.5, s=20, c='green', edgecolors='none')

    # 计算相关性
    if len(turnover_series) == len(report_df['alpha']):
        corr = np.corrcoef(turnover_series.values, report_df['alpha'].values)[0, 1]

        # 回归线
        if not np.isnan(corr) and len(turnover_series) > 2:
            z = np.polyfit(turnover_series.values, report_df['alpha'].values, 1)
            p = np.poly1d(z)
            ax4.plot(np.sort(turnover_series.values), p(np.sort(turnover_series.values)),
                     "r-", alpha=0.8, linewidth=2, label=f'回归线 (r={corr:.3f})')

    ax4.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax4.axvline(x=avg_turnover, color='blue', linestyle='--', alpha=0.5)
    ax4.set_title(f'换手率与Alpha关系\n相关系数: {corr:.3f}')
    ax4.set_xlabel('换手率')
    ax4.set_ylabel('Alpha')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.suptitle(f'策略换手率与Alpha分析 | 成本率: {cost_rate:.3%} | 平均换手率: {avg_turnover:.2%}',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    # 保存图表
    plt.savefig('dat\\simple_turnover_alpha_analysis.png', dpi=300, bbox_inches='tight')
    print("简化换手率与Alpha分析图表已保存")

    plt.show()

    # 打印关键指标
    print(f"\n{'=' * 70}")
    print("策略换手率与Alpha关键指标:")
    print(f"{'=' * 70}")
    print(f"平均换手率: {avg_turnover:.2%}")
    print(f"原始Alpha: {total_alpha:.2%}")
    print(f"考虑成本Alpha: {total_alpha_cost:.2%}")
    print(f"Alpha衰减: {alpha_decay_pct:.1f}%")
    print(f"Alpha胜率: {(report_df['alpha'] > 0).mean() * 100:.1f}%")
    print(f"换手率-Alpha相关性: {corr:.3f}")
    print(f"年化交易成本估算: {(avg_turnover * cost_rate * 2 * 252):.2%}")