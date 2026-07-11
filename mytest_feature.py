import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional


def get_feature_importance_with_names(model, dataset=None):
    """
    获取带有真实特征名的特征重要性

    返回:
        importance_df: 包含真实特征名的DataFrame
        feature_mapping: 特征映射字典
    """
    try:
        # 1. 直接获取模型的特征重要性（返回Series）
        importance_gain = model.get_feature_importance(importance_type="gain")
        importance_split = model.get_feature_importance(importance_type="split")

        print(f"特征重要性形状: {importance_gain.shape}")
        print(f"特征重要性索引示例: {list(importance_gain.index[:5])}")

        # 2. 创建基础DataFrame
        importance_df = pd.DataFrame({
            'column_name': importance_gain.index,
            'importance_gain': importance_gain.values,
            'importance_split': importance_split.values
        })

        # 3. 尝试获取特征名称映射
        feature_names = None

        # 方法1: 尝试从模型配置中获取
        try:
            if hasattr(model, 'config'):
                config = model.config()  # 注意：config是方法，需要调用
                print(f"模型配置类型: {type(config)}")

                # 尝试从配置中提取特征名
                if isinstance(config, dict):
                    # 尝试不同的配置路径
                    for key_path in [
                        ['dataset', 'kwargs', 'handler', 'kwargs', 'features'],
                        ['dataset', 'handler', 'kwargs', 'features'],
                        ['features']
                    ]:
                        try:
                            current = config
                            for key in key_path:
                                if isinstance(current, dict) and key in current:
                                    current = current[key]
                                else:
                                    current = None
                                    break
                            if current is not None and isinstance(current, list):
                                feature_names = current
                                print(f"从配置路径 {key_path} 获取到 {len(feature_names)} 个特征")
                                break
                        except:
                            continue
        except Exception as e:
            print(f"从模型配置获取特征名失败: {e}")

        # 方法2: 如果上面失败，使用标准Alpha158特征
        if feature_names is None or len(feature_names) != len(importance_df):
            print("使用标准Alpha158特征列表")
            feature_names = get_alpha158_features()

            # 确保数量匹配
            if len(feature_names) > len(importance_df):
                feature_names = feature_names[:len(importance_df)]
            elif len(feature_names) < len(importance_df):
                # 补充特征名
                while len(feature_names) < len(importance_df):
                    feature_names.append(f'EXTRA_{len(feature_names)}')

        # 4. 创建映射（假设特征顺序与列顺序一致）
        feature_mapping = {}
        for i, (col_name, feature_name) in enumerate(zip(importance_df['column_name'], feature_names)):
            feature_mapping[col_name] = feature_name

        # 5. 应用映射
        importance_df['feature_name'] = importance_df['column_name'].map(feature_mapping)

        # 6. 标准化重要性
        importance_df['importance_gain_norm'] = (
                importance_df['importance_gain'] / importance_df['importance_gain'].sum() * 100
        )
        importance_df['importance_split_norm'] = (
                importance_df['importance_split'] / importance_df['importance_split'].sum() * 100
        )

        # 7. 按重要性排序
        importance_df = importance_df.sort_values('importance_gain_norm', ascending=False).reset_index(drop=True)

        return importance_df, feature_mapping

    except Exception as e:
        print(f"获取特征重要性时出错: {e}")
        import traceback
        traceback.print_exc()

        # 返回空DataFrame作为后备
        return pd.DataFrame(), {}


def get_alpha158_features() -> List[str]:
    """返回完整的Alpha158特征列表"""
    return [
        # 残差动量
        'RESI5', 'RESI10', 'RESI20', 'RESI60',
        # 加权移动平均
        'WVMA5', 'WVMA10', 'WVMA20', 'WVMA60',
        # R平方
        'RSQR5', 'RSQR10', 'RSQR20', 'RSQR60',
        # K线特征
        'KLEN', 'KSFT', 'KMID', 'KUP', 'KLOW',
        # 随机指标
        'RSV5', 'RSV10', 'RSV20', 'RSV60',
        # 最高价间隔
        'IMAX5', 'IMAX10', 'IMAX20', 'IMAX60',
        # 最低价间隔
        'IMIN5', 'IMIN10', 'IMIN20', 'IMIN60',
        # 相关系数
        'CORR5', 'CORR10', 'CORR20', 'CORR60',
        'CORD5', 'CORD10', 'CORD20', 'CORD60',
        # 收益率
        'ROC5', 'ROC10', 'ROC20', 'ROC60',
        # 移动平均
        'MA5', 'MA10', 'MA20', 'MA60',
        # 指数移动平均
        'EMA5', 'EMA10', 'EMA20', 'EMA60',
        # RSI
        'RSI5', 'RSI10', 'RSI20', 'RSI60',
        # 动量
        'MTM5', 'MTM10', 'MTM20', 'MTM60',
        # MACD
        'MACD', 'MACDSignal', 'MACDHist',
        # 标准差
        'STD5', 'STD10', 'STD20', 'STD60',
        # Beta
        'BETA5', 'BETA10', 'BETA20', 'BETA60',
        # 历史波动率
        'HSIGMA5', 'HSIGMA10', 'HSIGMA20', 'HSIGMA60',
        # 成交量波动率
        'VOL5', 'VOL10', 'VOL20', 'VOL60',
        # 布林带
        'BBANDSUpper5', 'BBANDSLower5', 'BBANDSWidth5',
        'BBANDSUpper10', 'BBANDSLower10', 'BBANDSWidth10',
        'BBANDSUpper20', 'BBANDSLower20', 'BBANDSWidth20',
        'BBANDSUpper60', 'BBANDSLower60', 'BBANDSWidth60',
        # 肯特纳通道
        'KELTNERUpper5', 'KELTNERLower5', 'KELTNERWidth5',
        'KELTNERUpper10', 'KELTNERLower10', 'KELTNERWidth10',
        'KELTNERUpper20', 'KELTNERLower20', 'KELTNERWidth20',
        'KELTNERUpper60', 'KELTNERLower60', 'KELTNERWidth60',
        # 成交量加权平均价
        'VWAP5', 'VWAP10', 'VWAP20', 'VWAP60',
        # 资金流
        'AD', 'ADOSC', 'OBV',
        # 成交量
        'VOLUME5', 'VOLUME10', 'VOLUME20', 'VOLUME60',
        # 残差标准差
        'RESI_STD5', 'RESI_STD10', 'RESI_STD20', 'RESI_STD60',
        # CCI
        'CCI5', 'CCI10', 'CCI20', 'CCI60',
        # ATR
        'ATR5', 'ATR10', 'ATR20', 'ATR60',
        # DMI系列
        'DMI', 'DX', 'ADX', 'ADXR',
        # TRIX
        'TRIX', 'TEMA',
        # KAMA
        'KAMA5', 'KAMA10', 'KAMA20', 'KAMA60',
        # 偏度
        'SKEW5', 'SKEW10', 'SKEW20', 'SKEW60',
        # 峰度
        'KURT5', 'KURT10', 'KURT20', 'KURT60',
        # 均线斜率
        'MA5_SLOPE', 'MA10_SLOPE', 'MA20_SLOPE', 'MA60_SLOPE',
        # 均线交叉
        'CROSS_MA5_MA20', 'CROSS_MA10_MA60',
        # 成交量比率
        'SMAVolumeRatio5', 'SMAVolumeRatio10',
        # 价量相关性
        'PriceVolumeCorr5', 'PriceVolumeCorr10',
        # 对数收益率
        'LogReturn5', 'LogReturn10', 'LogReturn20', 'LogReturn60',
        # 已实现波动率
        'RealizedVol5', 'RealizedVol10', 'RealizedVol20', 'RealizedVol60'
    ]


def simple_importance_analysis(model):
    """
    简化的特征重要性分析（无需dataset参数）
    """
    print("=" * 60)
    print("Alpha158因子重要性分析")
    print("=" * 60)

    try:
        # 获取特征重要性
        importance_df, feature_mapping = get_feature_importance_with_names(model)

        if importance_df.empty:
            print("无法获取特征重要性数据")
            return None

        print(f"\n成功获取 {len(importance_df)} 个特征的重要性")

        # 显示最重要的20个特征
        print(f"\n最重要的20个因子:")
        print("-" * 80)
        for i, row in importance_df.head(20).iterrows():
            print(f"{i + 1:2d}. {row['feature_name']:25s} "
                  f"重要性: {row['importance_gain_norm']:6.2f}%")

        # 显示最不重要的10个特征
        print(f"\n最不重要的10个因子:")
        print("-" * 80)
        for i, row in importance_df.tail(10).iterrows():
            print(f"{i + 1:2d}. {row['feature_name']:25s} "
                  f"重要性: {row['importance_gain_norm']:6.4f}%")

        # 统计信息
        print(f"\n统计信息:")
        print(f"总因子数: {len(importance_df)}")

        # 头部集中度分析
        top_5_sum = importance_df.head(5)['importance_gain_norm'].sum()
        top_10_sum = importance_df.head(10)['importance_gain_norm'].sum()
        top_20_sum = importance_df.head(20)['importance_gain_norm'].sum()

        print(f"前5个因子贡献度: {top_5_sum:.2f}%")
        print(f"前10个因子贡献度: {top_10_sum:.2f}%")
        print(f"前20个因子贡献度: {top_20_sum:.2f}%")

        # 判断是否存在过拟合风险
        if top_5_sum > 50:
            print("⚠️  警告: 前5个因子贡献超过50%，可能存在过拟合风险")
        elif top_10_sum > 70:
            print("⚠️  警告: 前10个因子贡献超过70%，需要关注因子多样性")
        else:
            print("✅ 因子重要性分布相对均衡")

        # 可视化
        visualize_simple_importance(importance_df)

        # 保存结果
        save_results(importance_df)

        return importance_df

    except Exception as e:
        print(f"分析过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def visualize_simple_importance(importance_df, top_n=20):
    """
    可视化特征重要性
    """
    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. 前top_n个因子的重要性
    top_features = importance_df.head(top_n)
    y_pos = np.arange(len(top_features))

    bars = axes[0, 0].barh(y_pos, top_features['importance_gain_norm'].values)
    axes[0, 0].set_yticks(y_pos)
    axes[0, 0].set_yticklabels(top_features['feature_name'].values, fontsize=9)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel('特征重要性 (%)')
    axes[0, 0].set_title(f'Top {top_n} 特征重要性排名')
    axes[0, 0].grid(axis='x', alpha=0.3)

    # 根据重要性值设置颜色
    for i, bar in enumerate(bars):
        importance = top_features.iloc[i]['importance_gain_norm']
        if importance > 15:
            bar.set_color('red')
        elif importance > 10:
            bar.set_color('orange')
        elif importance > 5:
            bar.set_color('yellow')

    # 2. 重要性分布直方图
    axes[0, 1].hist(importance_df['importance_gain_norm'], bins=30,
                    edgecolor='black', alpha=0.7, color='skyblue')
    axes[0, 1].set_xlabel('特征重要性 (%)')
    axes[0, 1].set_ylabel('因子数量')
    axes[0, 1].set_title('特征重要性分布')
    axes[0, 1].axvline(importance_df['importance_gain_norm'].mean(),
                       color='red', linestyle='--', label=f'均值: {importance_df["importance_gain_norm"].mean():.2f}%')
    axes[0, 1].axvline(importance_df['importance_gain_norm'].median(),
                       color='green', linestyle='--',
                       label=f'中位数: {importance_df["importance_gain_norm"].median():.2f}%')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # 3. 累积重要性曲线
    cumulative_importance = importance_df['importance_gain_norm'].cumsum()
    axes[1, 0].plot(range(1, len(cumulative_importance) + 1),
                    cumulative_importance.values, linewidth=2, color='blue')
    axes[1, 0].axhline(y=80, color='red', linestyle='--', alpha=0.7, label='80% 阈值')
    axes[1, 0].axhline(y=90, color='orange', linestyle='--', alpha=0.7, label='90% 阈值')
    axes[1, 0].axhline(y=95, color='green', linestyle='--', alpha=0.7, label='95% 阈值')

    # 标记关键点
    n_80 = (cumulative_importance >= 80).idxmax() + 1 if (cumulative_importance >= 80).any() else len(
        cumulative_importance)
    n_90 = (cumulative_importance >= 90).idxmax() + 1 if (cumulative_importance >= 90).any() else len(
        cumulative_importance)
    n_95 = (cumulative_importance >= 95).idxmax() + 1 if (cumulative_importance >= 95).any() else len(
        cumulative_importance)

    axes[1, 0].plot(n_80, 80, 'ro', markersize=8)
    axes[1, 0].plot(n_90, 90, 'yo', markersize=8)
    axes[1, 0].plot(n_95, 95, 'go', markersize=8)

    axes[1, 0].set_xlabel('因子数量 (按重要性排序)')
    axes[1, 0].set_ylabel('累积重要性 (%)')
    axes[1, 0].set_title('累积重要性曲线')
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend()

    # 添加文本标注
    axes[1, 0].text(n_80, 70, f'{n_80}个因子\n达到80%', fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    axes[1, 0].text(n_90, 85, f'{n_90}个因子\n达到90%', fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    axes[1, 0].text(n_95, 92, f'{n_95}个因子\n达到95%', fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    # 4. 因子类型分析
    factor_types = categorize_factors(importance_df)

    if factor_types:
        categories = list(factor_types.keys())
        importances = list(factor_types.values())

        axes[1, 1].bar(categories, importances, alpha=0.7, color=['red', 'orange', 'green', 'blue', 'purple', 'brown'])
        axes[1, 1].set_xlabel('因子类型')
        axes[1, 1].set_ylabel('总重要性 (%)')
        axes[1, 1].set_title('因子类型重要性分布')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(axis='y', alpha=0.3)

        # 在柱子上显示数值
        for i, v in enumerate(importances):
            axes[1, 1].text(i, v + 0.5, f'{v:.1f}%', ha='center', fontsize=9)
    else:
        axes[1, 1].text(0.5, 0.5, '因子类型分析\n将在下一步展示',
                        ha='center', va='center', fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig("dat\\alpha158_feature_importance.png", dpi=300, bbox_inches='tight')
    plt.show()

    return n_80, n_90, n_95


def categorize_factors(importance_df):
    """
    对因子进行分类并计算各类别的总重要性
    """
    # 定义因子类型及其特征
    type_patterns = {
        '动量类': ['ROC', 'MA', 'EMA', 'RSI', 'MTM', 'MACD', 'RESI', 'RSQR', 'WVMA'],
        '波动率': ['STD', 'BETA', 'HSIGMA', 'VOL', 'ATR', 'RealizedVol', 'RESI_STD'],
        '成交量': ['VWAP', 'AD', 'OBV', 'VOLUME', 'SMAVolumeRatio'],
        '趋势类': ['BBANDS', 'KELTNER', 'DMI', 'ADX', 'TRIX', 'TEMA', 'CCI'],
        '价格行为': ['IMAX', 'IMIN', 'KLEN', 'KSFT', 'KMID', 'KUP', 'KLOW', 'RSV'],
        '统计类': ['SKEW', 'KURT', 'CORR', 'CORD'],
    }

    type_importance = {type_name: 0 for type_name in type_patterns.keys()}

    for _, row in importance_df.iterrows():
        feature = row['feature_name']
        importance = row['importance_gain_norm']

        assigned = False
        for type_name, patterns in type_patterns.items():
            if any(pattern in feature for pattern in patterns):
                type_importance[type_name] += importance
                assigned = True
                break

        if not assigned:
            # 如果没有匹配的类型，归类为"其他"
            if '其他' not in type_importance:
                type_importance['其他'] = 0
            type_importance['其他'] += importance

    # 过滤掉重要性为0的类别
    type_importance = {k: v for k, v in type_importance.items() if v > 0}

    # 打印分类结果
    print(f"\n因子类型分析:")
    print("-" * 60)
    for type_name, importance in sorted(type_importance.items(), key=lambda x: x[1], reverse=True):
        print(f"{type_name:10s}: {importance:6.2f}%")

    return type_importance


def save_results(importance_df):
    """保存分析结果"""
    import datetime

    # 创建时间戳
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存CSV
    csv_filename = f'dat\\alpha158_importance_{timestamp}.csv'
    importance_df.to_csv(csv_filename, index=False, encoding='utf-8-sig')

    # 保存简版TXT报告
    txt_filename = f'dat\\alpha158_report_{timestamp}.txt'
    with open(txt_filename, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("Alpha158因子重要性分析报告\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"分析时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"总因子数: {len(importance_df)}\n\n")

        # 头部因子
        f.write("最重要的20个因子:\n")
        f.write("-" * 80 + "\n")
        for i, row in importance_df.head(20).iterrows():
            f.write(f"{i + 1:2d}. {row['feature_name']:25s} 重要性: {row['importance_gain_norm']:6.2f}%\n")

        f.write("\n最不重要的10个因子:\n")
        f.write("-" * 80 + "\n")
        for i, row in importance_df.tail(10).iterrows():
            f.write(f"{i + 1:2d}. {row['feature_name']:25s} 重要性: {row['importance_gain_norm']:6.4f}%\n")

        # 统计信息
        f.write("\n统计信息:\n")
        f.write("-" * 80 + "\n")
        top_5_sum = importance_df.head(5)['importance_gain_norm'].sum()
        top_10_sum = importance_df.head(10)['importance_gain_norm'].sum()
        top_20_sum = importance_df.head(20)['importance_gain_norm'].sum()

        f.write(f"前5个因子贡献度: {top_5_sum:.2f}%\n")
        f.write(f"前10个因子贡献度: {top_10_sum:.2f}%\n")
        f.write(f"前20个因子贡献度: {top_20_sum:.2f}%\n")

        # 因子类型分析
        factor_types = categorize_factors(importance_df)
        f.write("\n因子类型分析:\n")
        f.write("-" * 80 + "\n")
        for type_name, importance in sorted(factor_types.items(), key=lambda x: x[1], reverse=True):
            f.write(f"{type_name:10s}: {importance:6.2f}%\n")

        # 调整建议
        f.write("\n调整建议:\n")
        f.write("-" * 80 + "\n")
        if top_5_sum > 50:
            f.write("1. 前5个因子贡献超过50%，存在过拟合风险。建议:\n")
            f.write("   - 检查这些因子之间的相关性，移除高度相关的因子\n")
            f.write("   - 增加其他类型因子的权重\n")
            f.write("   - 考虑使用正则化技术\n")
        elif top_10_sum > 70:
            f.write("1. 前10个因子贡献超过70%，需要关注因子多样性。建议:\n")
            f.write("   - 增加非动量类因子的权重\n")
            f.write("   - 考虑引入估值、情绪等不同类型的因子\n")

        # 检查尾部因子
        bottom_20_sum = importance_df.tail(20)['importance_gain_norm'].sum()
        if bottom_20_sum < 1:
            f.write(f"\n2. 最不重要的20个因子只贡献了{bottom_20_sum:.2f}%的重要性，可考虑移除这些低效因子。\n")

    print(f"\n分析结果已保存:")
    print(f"  - CSV文件: {csv_filename}")
    print(f"  - 报告文件: {txt_filename}")


# 使用示例
def run_analysis():
    """
    运行特征重要性分析
    """
    print("开始Alpha158因子重要性分析...")

    # 这里假设您已经有一个训练好的model对象
    # 请将下面的代码替换为您的实际model

    # 示例：如何调用（您需要替换model变量）
    # importance_df = simple_importance_analysis(model)

    # 如果没有model，我们可以创建一个示例
    print("注意: 请确保您已传递正确的model对象")
    print("调用方式: importance_df = simple_importance_analysis(your_model)")

    return None


# 直接运行的入口
if __name__ == "__main__":
    print("特征重要性分析模块")
    print("请确保已正确初始化model对象")
    print("然后调用: simple_importance_analysis(model)")