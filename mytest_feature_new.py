import pandas as pd
import numpy as np
import re
from typing import List, Tuple

def get_feature_importance_with_names(model, feature_names_with_label: List[str]):
    """
    使用提供的特征列表（包含标签）获取带有正确名称的特征重要性

    参数:
        model: 训练好的LGBModel对象
        feature_names_with_label: 特征名列表，最后一个元素是'LABEL0'

    返回:
        importance_df: 包含正确特征名的DataFrame，已按重要性排序
        is_dimension_match: 布尔值，表示特征维度是否完全匹配
    """

    print("=" * 60)
    print("特征重要性分析 - 使用索引映射")
    print("=" * 60)

    # 1. 获取模型的特征重要性
    try:
        importance_gain = model.get_feature_importance(importance_type="gain")
        importance_split = model.get_feature_importance(importance_type="split")
    except Exception as e:
        print(f"获取特征重要性失败: {e}")
        # 尝试备用方法
        if hasattr(model, 'model'):
            importance_gain = model.model.feature_importance(importance_type='gain')
            importance_split = model.model.feature_importance(importance_type='split')
        else:
            raise

    print(f"从模型获取到 {len(importance_gain)} 个特征的重要性值")

    # 2. 处理特征名称：移除最后的标签列
    if feature_names_with_label[-1] == 'LABEL0':
        feature_names = feature_names_with_label[:-1]  # 移除LABEL0
        print(f"从特征列表中移除了标签列'LABEL0'")
    else:
        feature_names = feature_names_with_label
        print(f"警告：特征列表最后一个元素不是'LABEL0'，请确认列表格式")

    print(f"特征名列表数量: {len(feature_names)} (应有158个)")

    # 3. 关键检查：维度匹配性
    n_importance = len(importance_gain)
    n_features = len(feature_names)
    is_dimension_match = n_importance == n_features

    print(f"\n维度检查:")
    print(f"  模型特征重要性数量: {n_importance}")
    print(f"  提供的特征数量: {n_features}")

    if is_dimension_match:
        print("  ✅ 特征维度匹配！")
    else:
        print(f"  ⚠️  特征维度不匹配！差异: {abs(n_importance - n_features)}")
        print(f"  这将影响特征映射的准确性")

    # 4. 创建映射字典 - 使用索引提取
    feature_mapping = {}

    for col_name in importance_gain.index:
        # 从"Column_151"中提取数字151
        match = re.search(r'Column_(\d+)', col_name)
        if match:
            col_index = int(match.group(1))
            # 检查索引是否在有效范围内
            if 0 <= col_index < n_features:
                feature_mapping[col_name] = feature_names[col_index]
            else:
                print(f"警告：索引 {col_index} 超出特征列表范围 (0-{n_features - 1})")
                feature_mapping[col_name] = f'INDEX_OUT_OF_RANGE_{col_index}'
        else:
            print(f"警告：无法从列名 '{col_name}' 中提取索引")
            feature_mapping[col_name] = f'UNKNOWN_FORMAT_{col_name}'

    # 5. 验证映射 - 检查前几个映射是否正确
    print(f"\n映射验证 (前10个):")
    print("-" * 50)
    for i, (col_name, _) in enumerate(list(importance_gain.items())[:10]):
        feature_name = feature_mapping.get(col_name, "UNKNOWN")
        print(f"  {col_name:12s} -> {feature_name}")

    # 6. 创建DataFrame
    importance_data = []

    for (col_name, gain_value), (_, split_value) in zip(importance_gain.items(), importance_split.items()):
        feature_name = feature_mapping.get(col_name, col_name)

        importance_data.append({
            'column': col_name,
            'feature': feature_name,
            'importance_gain': gain_value,
            'importance_split': split_value,
            'column_index': int(re.search(r'Column_(\d+)', col_name).group(1)) if re.search(r'Column_(\d+)',
                                                                                            col_name) else -1
        })

    importance_df = pd.DataFrame(importance_data)

    # 7. 计算标准化重要性（百分比）
    total_gain = importance_df['importance_gain'].sum()
    total_split = importance_df['importance_split'].sum()

    if total_gain > 0:
        importance_df['gain_pct'] = importance_df['importance_gain'] / total_gain * 100
    else:
        importance_df['gain_pct'] = 0

    if total_split > 0:
        importance_df['split_pct'] = importance_df['importance_split'] / total_split * 100
    else:
        importance_df['split_pct'] = 0

    # 8. 按增益重要性排序
    importance_df = importance_df.sort_values('importance_gain', ascending=False).reset_index(drop=True)

    # 9. 打印关键信息
    print(f"\n特征重要性概览:")
    print(f"  总增益重要性: {total_gain:.2f}")
    print(f"  总分裂重要性: {total_split:.0f}")

    # 显示最重要的特征
    print(f"\nTop 10 最重要的特征:")
    print("-" * 80)
    for i, row in importance_df.head(10).iterrows():
        print(f"{i + 1:2d}. {row['column']:12s} -> {row['feature']:20s} "
              f"增益: {row['gain_pct']:6.2f}% "
              f"分裂: {row['split_pct']:6.2f}%")

    # 10. 分析零重要性特征
    zero_gain_features = importance_df[importance_df['importance_gain'] == 0]
    if len(zero_gain_features) > 0:
        print(f"\n增益重要性为0的特征 ({len(zero_gain_features)}个，显示前10个):")
        for i, row in zero_gain_features.head(10).iterrows():
            print(f"  {row['column']:12s} -> {row['feature']}")

        if len(zero_gain_features) > 10:
            print(f"  ... 还有 {len(zero_gain_features) - 10} 个")

    return importance_df, is_dimension_match


def analyze_feature_importance_detailed(importance_df, top_n=20):
    """
    对特征重要性进行详细分析

    参数:
        importance_df: get_feature_importance_with_names返回的DataFrame
        top_n: 要详细分析的前N个特征
    """

    print("\n" + "=" * 60)
    print("详细特征重要性分析")
    print("=" * 60)

    # 1. 头部集中度分析
    top_features = importance_df.head(top_n)
    top_gain_pct = top_features['gain_pct'].sum()
    top_split_pct = top_features['split_pct'].sum()

    print(f"\n1. 头部集中度分析 (前{top_n}个特征):")
    print(f"   贡献总增益重要性的: {top_gain_pct:.1f}%")
    print(f"   贡献总分裂重要性的: {top_split_pct:.1f}%")

    # 2. 因子类型分析
    factor_categories = categorize_features_by_type(importance_df)

    print(f"\n2. 因子类型分布:")
    for category, info in factor_categories.items():
        print(f"   {category:10s}: {info['count']:3d}个因子, "
              f"贡献 {info['gain_pct']:5.1f}%增益重要性")

    # 3. 绘制可视化图表
    visualize_feature_importance(importance_df, top_n)

    # 4. 生成调整建议
    recommendations = generate_factor_recommendations(importance_df, factor_categories)

    return {
        'importance_df': importance_df,
        'top_features': top_features,
        'factor_categories': factor_categories,
        'recommendations': recommendations
    }


def categorize_features_by_type(importance_df):
    """
    将特征按类型分类
    """
    # 定义因子类型模式
    type_patterns = {
        '价格动量': ['ROC', 'MA', 'EMA', 'MTM', 'RESI', 'RSQR', 'WVMA'],
        '波动率': ['STD', 'BETA', 'VSTD', 'ATR', 'HSIGMA'],
        '成交量': ['VMA', 'VSUMP', 'VSUMN', 'VSUMD', 'VOLUME', 'OBV', 'AD'],
        '价格形态': ['KMID', 'KLEN', 'KUP', 'KLOW', 'KSFT', 'MAX', 'MIN'],
        '统计指标': ['RSI', 'RSV', 'RANK', 'CORR', 'CORD', 'SKEW', 'KURT'],
        '分位数': ['QTLU', 'QTLD', 'CNTP', 'CNTN', 'CNTD'],
        '其他': []  # 未匹配的归为此类
    }

    category_stats = {}

    # 初始化统计
    for category in type_patterns.keys():
        category_stats[category] = {
            'count': 0,
            'gain_sum': 0,
            'gain_pct': 0,
            'features': []
        }

    # 分类每个特征
    for _, row in importance_df.iterrows():
        feature = row['feature']
        gain_pct = row['gain_pct']

        assigned = False
        for category, patterns in type_patterns.items():
            if category == '其他':
                continue

            for pattern in patterns:
                if pattern in feature:
                    category_stats[category]['count'] += 1
                    category_stats[category]['gain_sum'] += gain_pct
                    category_stats[category]['features'].append(feature)
                    assigned = True
                    break

            if assigned:
                break

        if not assigned:
            category_stats['其他']['count'] += 1
            category_stats['其他']['gain_sum'] += gain_pct
            category_stats['其他']['features'].append(feature)

    # 计算百分比
    for category in category_stats:
        if category_stats[category]['count'] > 0:
            avg_gain = category_stats[category]['gain_sum'] / category_stats[category]['count']
            category_stats[category]['avg_gain'] = avg_gain
            category_stats[category]['gain_pct'] = category_stats[category]['gain_sum']

    return category_stats


def visualize_feature_importance(importance_df, top_n=20):
    """
    可视化特征重要性
    """
    import matplotlib.pyplot as plt

    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Top N 特征重要性条形图
    top_features = importance_df.head(top_n)
    y_pos = np.arange(len(top_features))

    axes[0, 0].barh(y_pos, top_features['gain_pct'].values)
    axes[0, 0].set_yticks(y_pos)
    axes[0, 0].set_yticklabels(top_features['feature'].values)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel('增益重要性 (%)')
    axes[0, 0].set_title(f'Top {top_n} 特征重要性排名')
    axes[0, 0].grid(axis='x', alpha=0.3)

    # 2. 重要性分布直方图
    axes[0, 1].hist(importance_df['gain_pct'], bins=30, edgecolor='black', alpha=0.7)
    axes[0, 1].set_xlabel('增益重要性 (%)')
    axes[0, 1].set_ylabel('特征数量')
    axes[0, 1].set_title('特征重要性分布')
    axes[0, 1].axvline(importance_df['gain_pct'].mean(), color='red',
                       linestyle='--', label=f'均值: {importance_df["gain_pct"].mean():.2f}%')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # 3. 累积重要性曲线
    cumulative_pct = importance_df['gain_pct'].cumsum()
    axes[1, 0].plot(range(1, len(cumulative_pct) + 1), cumulative_pct.values,
                    linewidth=2, color='blue')
    axes[1, 0].axhline(y=80, color='red', linestyle='--', alpha=0.7, label='80%')
    axes[1, 0].axhline(y=90, color='orange', linestyle='--', alpha=0.7, label='90%')
    axes[1, 0].axhline(y=95, color='green', linestyle='--', alpha=0.7, label='95%')
    axes[1, 0].set_xlabel('特征数量 (按重要性排序)')
    axes[1, 0].set_ylabel('累积重要性 (%)')
    axes[1, 0].set_title('累积重要性曲线')
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].legend()

    # 标记关键点
    thresholds = [80, 90, 95]
    colors = ['red', 'orange', 'green']
    for threshold, color in zip(thresholds, colors):
        if (cumulative_pct >= threshold).any():
            n_features = (cumulative_pct >= threshold).idxmax() + 1
            axes[1, 0].plot(n_features, threshold, 'o', color=color, markersize=8)
            axes[1, 0].text(n_features, threshold - 5, f'{n_features}个',
                            ha='center', fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    # 4. 因子类型分布
    factor_categories = categorize_features_by_type(importance_df)
    categories = []
    gain_values = []

    for category, stats in factor_categories.items():
        if stats['count'] > 0:  # 只显示有特征的类别
            categories.append(category)
            gain_values.append(stats['gain_sum'])

    if categories:
        axes[1, 1].bar(categories, gain_values, alpha=0.7)
        axes[1, 1].set_xlabel('因子类型')
        axes[1, 1].set_ylabel('总重要性 (%)')
        axes[1, 1].set_title('因子类型重要性分布')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(axis='y', alpha=0.3)

        # 添加数值标签
        for i, v in enumerate(gain_values):
            axes[1, 1].text(i, v + max(gain_values) * 0.01, f'{v:.1f}%',
                            ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig('dat\\feature_importance_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 打印累积重要性信息
    print(f"\n3. 累积重要性分析:")
    for threshold in [80, 90, 95, 99]:
        if (cumulative_pct >= threshold).any():
            n_needed = (cumulative_pct >= threshold).idxmax() + 1
            print(f"   达到{threshold}%重要性需要: {n_needed}个特征")
        else:
            print(f"   无法达到{threshold}%重要性 (最高: {cumulative_pct.max():.1f}%)")


def generate_factor_recommendations(importance_df, factor_categories):
    """
    基于分析结果生成因子调整建议
    """
    recommendations = []

    # 1. 检查头部集中度
    top_5_gain = importance_df.head(5)['gain_pct'].sum()

    if top_5_gain > 50:
        top_features = importance_df.head(5)['feature'].tolist()
        recommendations.append({
            'type': '高集中度风险',
            '严重程度': '高',
            '描述': f'前5个特征贡献了{top_5_gain:.1f}%的重要性',
            '建议': [
                '检查这些特征之间的相关性，移除高度相关的冗余特征',
                '考虑对头部特征进行正则化处理',
                '增加其他类型特征的权重'
            ]
        })

    # 2. 检查大量零重要性特征
    zero_gain_count = (importance_df['importance_gain'] == 0).sum()
    zero_gain_pct = zero_gain_count / len(importance_df) * 100

    if zero_gain_pct > 30:
        recommendations.append({
            'type': '低效特征过多',
            '严重程度': '中',
            '描述': f'{zero_gain_count}个特征({zero_gain_pct:.1f}%)的增益重要性为0',
            '建议': [
                '考虑移除这些无效特征，简化模型',
                '检查特征预处理方法，尝试不同的特征工程',
                '调整模型参数（如feature_fraction）以鼓励使用更多特征'
            ]
        })

    # 3. 检查因子类型平衡性
    main_categories = [cat for cat, stats in factor_categories.items()
                       if stats['gain_sum'] > 10 and cat != '其他']  # 贡献超过10%的类别

    if len(main_categories) < 2:
        recommendations.append({
            'type': '因子类型单一',
            '严重程度': '中',
            '描述': f'模型主要依赖{main_categories[0] if main_categories else "未知"}类因子',
            '建议': [
                '引入其他类型的有效因子',
                '尝试特征组合，创建跨类型的复合因子',
                '对当前主要因子类型进行更深入的稳定性测试'
            ]
        })

    # 打印建议
    if recommendations:
        print(f"\n4. 因子调整建议:")
        for i, rec in enumerate(recommendations, 1):
            print(f"\n   建议{i}: [{rec['严重程度']}风险] {rec['type']}")
            print(f"     描述: {rec['描述']}")
            print(f"     具体建议:")
            for suggestion in rec['建议']:
                print(f"       • {suggestion}")
    else:
        print(f"\n4. 因子配置相对均衡，无重大调整建议。")

    return recommendations


# 使用示例
def run_complete_analysis(model, feature_names_with_label):
    """
    运行完整的特征重要性分析流程
    """
    print("开始完整的特征重要性分析...")

    # 1. 获取带有正确名称的特征重要性
    importance_df, is_match = get_feature_importance_with_names(model, feature_names_with_label)

    if importance_df.empty:
        print("无法获取特征重要性数据")
        return None

    if not is_match:
        print("警告：特征维度不匹配，分析结果可能不准确")
        print("建议检查特征处理流程，确保训练数据与特征列表一致")

    # 2. 进行详细分析
    analysis_results = analyze_feature_importance_detailed(importance_df, top_n=20)

    # 3. 保存结果
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f'dat\\feature_importance_{timestamp}.csv'
    importance_df.to_csv(csv_filename, index=False, encoding='utf-8-sig')

    print(f"\n" + "=" * 60)
    print(f"分析完成！")
    print(f"结果已保存到: {csv_filename}")
    print(f"最重要的特征: {importance_df.iloc[0]['feature']} ({importance_df.iloc[0]['gain_pct']:.1f}%)")
    print("=" * 60)

    return analysis_results

# 在您的代码中这样调用：
# feature_names_with_label = h.get_cols()  # 您提供的159个元素的列表
# analysis_results = run_complete_analysis(model, feature_names_with_label)