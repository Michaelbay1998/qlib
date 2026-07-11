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


def categorize_features_by_type_extended(importance_df, feature_list=None):
    """
    将特征按更全面的类型分类

    参数:
        importance_df: 特征重要性DataFrame，包含'feature'和'gain_pct'列
        feature_list: 完整的特征列表，用于验证分类完整性

    返回:
        category_stats: 包含每个类别统计信息的字典
    """
    # 更全面的因子类型模式
    type_patterns = {
        '价格动量类': ['ROC', 'MA', 'EMA', 'MTM', 'RESI', 'WVMA'],
        '动量强度类': ['RSI', 'RSV', 'MACD', 'TRIX', 'KAMA', 'CCI', 'DMI', 'ADX', 'DX', 'ADXR'],
        '波动率类': ['STD', 'BETA', 'HSIGMA', 'VSTD', 'ATR', 'BBANDS', 'KELTNER', 'RealizedVol'],
        '成交量类': ['VMA', 'VSUMP', 'VSUMN', 'VSUMD', 'VOLUME', 'OBV', 'AD', 'ADOSC', 'VWAP'],
        '价格形态类': ['KMID', 'KLEN', 'KUP', 'KLOW', 'KSFT', 'OPEN', 'HIGH', 'LOW'],
        '统计回归类': ['RSQR', 'SKEW', 'KURT', 'CORR', 'CORD'],
        '分位数类': ['QTLU', 'QTLD', 'RANK', 'CNTP', 'CNTN', 'CNTD'],
        '极值位置类': ['MAX', 'MIN', 'IMAX', 'IMIN', 'IMXD'],
        '收益总和类': ['SUMP', 'SUMN', 'SUMD'],
        '其他技术指标': ['CCI', 'ATR', 'DMI', 'TRIX', 'KAMA'],
        '基础价格类': ['OPEN0', 'HIGH0', 'LOW0', 'VWAP0'],
        '残差动量类': ['RESI'],
        '其他': []  # 未匹配的归为此类
    }

    # 为了更精确的匹配，创建模式到类别的映射
    pattern_to_category = {}
    for category, patterns in type_patterns.items():
        for pattern in patterns:
            pattern_to_category[pattern] = category

    # 特殊处理：一些因子可能需要更精确的匹配
    exact_matches = {
        'KMID': '价格形态类',
        'KLEN': '价格形态类',
        'KUP': '价格形态类',
        'KLOW': '价格形态类',
        'KSFT': '价格形态类',
        'OPEN0': '基础价格类',
        'HIGH0': '基础价格类',
        'LOW0': '基础价格类',
        'VWAP0': '基础价格类',
        'LABEL0': '标签类'
    }

    category_stats = {}

    # 初始化统计
    for category in set(list(type_patterns.keys()) + ['标签类', '其他']):
        category_stats[category] = {
            'count': 0,
            'gain_sum': 0,
            'gain_pct': 0,
            'avg_gain': 0,
            'features': [],
            'top_features': []
        }

    # 分类每个特征
    classified_features = set()

    for _, row in importance_df.iterrows():
        feature = row['feature']
        gain_pct = row.get('gain_pct', 0)

        # 先检查精确匹配
        if feature in exact_matches:
            category = exact_matches[feature]
            classified_features.add(feature)
        else:
            # 使用模式匹配
            assigned = False
            for pattern, category in pattern_to_category.items():
                if pattern in feature:
                    assigned = True
                    classified_features.add(feature)
                    break

            if not assigned:
                category = '其他'
                classified_features.add(feature)

        # 更新统计
        category_stats[category]['count'] += 1
        category_stats[category]['gain_sum'] += gain_pct
        category_stats[category]['features'].append(feature)

        # 记录该类别中最重要的3个特征
        if len(category_stats[category]['top_features']) < 3:
            category_stats[category]['top_features'].append((feature, gain_pct))
        else:
            # 如果当前特征更重要，替换掉最不重要的
            min_gain = min([f[1] for f in category_stats[category]['top_features']])
            if gain_pct > min_gain:
                # 找到最不重要的特征并替换
                for i, (f, g) in enumerate(category_stats[category]['top_features']):
                    if g == min_gain:
                        category_stats[category]['top_features'][i] = (feature, gain_pct)
                        break

    # 计算平均重要性和百分比
    for category in category_stats:
        if category_stats[category]['count'] > 0:
            category_stats[category]['avg_gain'] = category_stats[category]['gain_sum'] / category_stats[category]['count']
            # gain_pct已经在循环中累加，所以直接使用
            category_stats[category]['gain_pct'] = category_stats[category]['gain_sum']

            # 对top_features按重要性排序
            category_stats[category]['top_features'].sort(key=lambda x: x[1], reverse=True)

    # 如果有提供完整的特征列表，检查分类完整性
    if feature_list is not None:
        # 移除标签列
        if 'LABEL0' in feature_list:
            feature_list_without_label = [f for f in feature_list if f != 'LABEL0']
        else:
            feature_list_without_label = feature_list

        all_features = set(feature_list_without_label)
        classified = set([f for f in all_features if f in classified_features])
        unclassified = all_features - classified

        if unclassified:
            print(f"\n分类完整性检查:")
            print(f"  总特征数: {len(all_features)}")
            print(f"  已分类: {len(classified)}")
            print(f"  未分类: {len(unclassified)}")

            # 将未分类的特征加入到'其他'类别
            for feature in unclassified:
                category_stats['其他']['count'] += 1
                category_stats['其他']['features'].append(feature)
                # 对于未在importance_df中的特征，重要性设为0
                category_stats['其他']['gain_sum'] += 0

    return category_stats


def print_category_analysis(category_stats, top_n_categories=10):
    """
    打印详细的分类分析结果
    """
    print("\n" + "=" * 80)
    print("特征分类详细分析")
    print("=" * 80)

    # 创建DataFrame用于排序和显示
    categories = []
    counts = []
    gain_sums = []
    avg_gains = []
    top_features_list = []

    for category, stats in category_stats.items():
        if stats['count'] > 0:  # 只显示有特征的类别
            categories.append(category)
            counts.append(stats['count'])
            gain_sums.append(stats['gain_sum'])
            avg_gains.append(stats['avg_gain'])

            # 格式化top features
            top_features_str = ", ".join([f"{f}({g:.1f}%)" for f, g in stats['top_features'][:3]])
            top_features_list.append(top_features_str)

    # 创建DataFrame并按总重要性排序
    cat_df = pd.DataFrame({
        '类别': categories,
        '特征数量': counts,
        '总重要性(%)': [round(g, 2) for g in gain_sums],
        '平均重要性(%)': [round(avg, 2) for avg in avg_gains],
        '最重要特征': top_features_list
    })

    cat_df = cat_df.sort_values('总重要性(%)', ascending=False).reset_index(drop=True)

    # 打印表格
    print(f"\n{'序号':<4} {'类别':<15} {'特征数量':<10} {'总重要性(%)':<15} {'平均重要性(%)':<15} {'最重要特征'}")
    print("-" * 100)

    for i, row in cat_df.iterrows():
        if i < top_n_categories:
            print(
                f"{i + 1:<4} {row['类别']:<15} {row['特征数量']:<10} {row['总重要性(%)']:<15} {row['平均重要性(%)']:<15} {row['最重要特征']}")

    # 统计摘要
    print(f"\n分类统计摘要:")
    print(f"  总类别数: {len(categories)}")
    print(f"  总特征数: {sum(counts)}")

    # 计算头部集中度
    if len(cat_df) > 0:
        top_3_gain = cat_df.head(3)['总重要性(%)'].sum()
        top_5_gain = cat_df.head(5)['总重要性(%)'].sum()

        print(f"  前3类别贡献度: {top_3_gain:.1f}%")
        print(f"  前5类别贡献度: {top_5_gain:.1f}%")

        # 分析类别平衡性
        if top_3_gain > 70:
            print("  ⚠️  警告: 模型过度依赖前3类特征，可能存在过拟合风险")
        elif top_5_gain > 85:
            print("  ⚠️  警告: 模型过度依赖前5类特征，建议增加特征多样性")
        else:
            print("  ✅ 特征类别分布相对均衡")

    return cat_df


def visualize_category_analysis(category_stats, top_n=10):
    """
    可视化特征分类分析结果
    """
    import matplotlib.pyplot as plt
    # 解决中文显示问题
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 准备数据
    categories = []
    gain_values = []
    counts = []

    # 按总重要性排序
    sorted_categories = sorted(
        [(cat, stats['gain_sum']) for cat, stats in category_stats.items() if stats['count'] > 0],
        key=lambda x: x[1],
        reverse=True
    )

    # 只取前top_n个类别
    for cat, gain_sum in sorted_categories[:top_n]:
        categories.append(cat)
        gain_values.append(gain_sum)
        counts.append(category_stats[cat]['count'])

    if not categories:
        print("没有可可视化的类别数据")
        return

    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. 各类别总重要性条形图
    colors = plt.cm.Set3(np.linspace(0, 1, len(categories)))
    bars1 = axes[0, 0].barh(range(len(categories)), gain_values, color=colors)
    axes[0, 0].set_yticks(range(len(categories)))
    axes[0, 0].set_yticklabels(categories)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel('总重要性 (%)')
    axes[0, 0].set_title(f'Top {len(categories)} 类别总重要性排名')
    axes[0, 0].grid(axis='x', alpha=0.3)

    # 在条形上添加数值
    for i, (bar, value) in enumerate(zip(bars1, gain_values)):
        width = bar.get_width()
        axes[0, 0].text(width + max(gain_values) * 0.01, bar.get_y() + bar.get_height() / 2,
                        f'{value:.1f}%', ha='left', va='center', fontsize=9)

    # 2. 各类别特征数量条形图
    bars2 = axes[0, 1].bar(range(len(categories)), counts, alpha=0.7, color=colors)
    axes[0, 1].set_xticks(range(len(categories)))
    axes[0, 1].set_xticklabels(categories, rotation=45, ha='right')
    axes[0, 1].set_ylabel('特征数量')
    axes[0, 1].set_title('各类别特征数量分布')
    axes[0, 1].grid(axis='y', alpha=0.3)

    # 在柱子上显示数量
    for i, (bar, count) in enumerate(zip(bars2, counts)):
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2, height + 0.5,
                        str(count), ha='center', va='bottom', fontsize=9)

    # 3. 各类别平均重要性
    avg_gains = [category_stats[cat]['avg_gain'] for cat in categories]
    bars3 = axes[1, 0].bar(range(len(categories)), avg_gains, alpha=0.7, color=colors)
    axes[1, 0].set_xticks(range(len(categories)))
    axes[1, 0].set_xticklabels(categories, rotation=45, ha='right')
    axes[1, 0].set_ylabel('平均重要性 (%)')
    axes[1, 0].set_title('各类别特征平均重要性')
    axes[1, 0].grid(axis='y', alpha=0.3)

    # 在柱子上显示平均值
    for i, (bar, avg) in enumerate(zip(bars3, avg_gains)):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, height + max(avg_gains) * 0.01,
                        f'{avg:.2f}%', ha='center', va='bottom', fontsize=9)

    # 4. 类别重要性饼图（只显示贡献度>2%的类别）
    significant_categories = []
    significant_gains = []
    other_gain = 0

    for cat, gain_sum in sorted_categories:
        if gain_sum >= 2:  # 只显示贡献度>=2%的类别
            significant_categories.append(cat)
            significant_gains.append(gain_sum)
        else:
            other_gain += gain_sum

    if other_gain > 0:
        significant_categories.append('其他')
        significant_gains.append(other_gain)

    # 创建颜色
    pie_colors = plt.cm.Set3(np.linspace(0, 1, len(significant_categories)))

    wedges, texts, autotexts = axes[1, 1].pie(
        significant_gains,
        labels=significant_categories,
        colors=pie_colors,
        autopct='%1.1f%%',
        startangle=90,
        textprops={'fontsize': 9}
    )

    axes[1, 1].set_title('特征类别重要性分布')

    # 调整饼图标签位置
    for text in texts:
        text.set_fontsize(9)

    plt.tight_layout()
    plt.savefig('feature_category_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


# 集成到完整分析流程中的示例
def complete_feature_analysis_with_categories(model, feature_names_with_label):
    """
    完整的特征分析流程，包含详细的分类分析
    """
    # 1. 获取特征重要性（使用之前修正的函数）
    importance_df, is_match = get_feature_importance_with_names(model, feature_names_with_label)

    if importance_df.empty:
        print("无法获取特征重要性数据")
        return None

    # 2. 进行详细的分类分析
    feature_list = feature_names_with_label
    category_stats = categorize_features_by_type_extended(importance_df, feature_list)

    # 3. 打印分类分析结果
    cat_df = print_category_analysis(category_stats)

    # 4. 可视化分类分析
    visualize_category_analysis(category_stats)

    # 5. 生成基于类别的调整建议
    generate_category_based_recommendations(category_stats, cat_df)

    return {
        'importance_df': importance_df,
        'category_stats': category_stats,
        'category_df': cat_df
    }


def generate_category_based_recommendations(category_stats, cat_df):
    """
    基于分类结果生成调整建议
    """
    print("\n" + "=" * 80)
    print("基于特征类别的调整建议")
    print("=" * 80)

    recommendations = []

    # 1. 检查类别集中度
    top_3_categories = cat_df.head(3)
    top_3_gain = top_3_categories['总重要性(%)'].sum()

    if top_3_gain > 70:
        categories = top_3_categories['类别'].tolist()
        recommendations.append({
            '问题': '类别过度集中',
            '描述': f'前3个类别({", ".join(categories)})贡献了{top_3_gain:.1f}%的重要性',
            '风险': '高',
            '建议': [
                f'考虑增加其他类别特征的权重，特别是{cat_df.iloc[3:6]["类别"].tolist()}等类别',
                '检查头部类别内特征的相关性，移除冗余特征',
                '尝试对头部类别特征进行正则化处理'
            ]
        })

    # 2. 检查低贡献类别
    low_contrib_categories = cat_df[cat_df['总重要性(%)'] < 1]
    if len(low_contrib_categories) > 5:
        low_cats = low_contrib_categories['类别'].tolist()[:5]
        recommendations.append({
            '问题': '多个低效类别',
            '描述': f'{len(low_contrib_categories)}个类别贡献度低于1%',
            '风险': '中',
            '建议': [
                f'考虑优化或替换{", ".join(low_cats)}等类别的特征',
                '检查这些类别特征的预处理方法，可能需要不同的特征工程',
                '如果某些类别持续低效，可以考虑完全移除'
            ]
        })

    # 3. 检查特征数量与重要性的关系
    high_avg_gain_categories = cat_df[cat_df['平均重要性(%)'] > cat_df['平均重要性(%)'].median() * 3]
    if len(high_avg_gain_categories) > 0:
        high_cats = high_avg_gain_categories['类别'].tolist()
        recommendations.append({
            '问题': '部分类别特征效率过高',
            '描述': f'{", ".join(high_cats)}类别的平均重要性远高于其他类别',
            '风险': '中',
            '建议': [
                '检查这些高权重特征是否在不同时间段都有效（防止过拟合）',
                '考虑对这些高权重特征进行组合，创建复合特征',
                '增加这些类别内特征的多样性，避免依赖单一模式'
            ]
        })

    # 4. 检查"其他"类别
    if '其他' in category_stats and category_stats['其他']['count'] > 10:
        recommendations.append({
            '问题': '大量未分类特征',
            '描述': f'有{category_stats["其他"]["count"]}个特征无法分类到已知类别',
            '风险': '低',
            '建议': [
                '分析这些未分类特征，尝试理解其含义',
                '如果某些未分类特征很重要，考虑扩展分类体系',
                '对于完全不理解的未分类特征，谨慎使用'
            ]
        })

    # 打印建议
    if recommendations:
        for i, rec in enumerate(recommendations, 1):
            print(f"\n{i}. [{rec['风险']}风险] {rec['问题']}")
            print(f"   描述: {rec['描述']}")
            print(f"   建议:")
            for suggestion in rec['建议']:
                print(f"     • {suggestion}")
    else:
        print("\n当前特征类别分布较为合理，无重大调整建议。")

    return recommendations