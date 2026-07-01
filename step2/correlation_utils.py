#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相关性分析公共工具模块

提供皮尔逊相关分析的公共函数，供风力发电和光伏发电分析脚本调用
"""
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 设置中文字体和样式（避免中文乱码）
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")


def analyze_correlation(df, target_col, dataset_name, threshold=0.1, output_dir="../data/step2", showFig=True):
    """
    分析特征与目标变量的皮尔逊相关系数

    Parameters:
    -----------
    df : DataFrame
        输入数据集
    target_col : str
        目标变量列名
    dataset_name : str
        数据集名称（用于文件命名）
    threshold : float
        相关性阈值，绝对值大于此值的特征将被保留

    Returns:
    --------
    corr_df : DataFrame
        包含特征和相关系数的DataFrame，按绝对相关度排序
    selected_features : list
        筛选后的特征列表
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"Analyzing {dataset_name}")
    print(f"{'=' * 60}")

    # 排除目标变量和时间戳，得到候选自变量列表
    feature_cols = [col for col in df.columns if col not in [target_col, 'timestamp']]

    # 计算相关系数：对每列与目标做corr（自动忽略非数值/缺失）
    correlations = {}
    for col in feature_cols:
        corr = df[col].corr(df[target_col])
        correlations[col] = corr

    # 转换为DataFrame并按绝对相关度排序（越高越靠前）
    corr_df = pd.DataFrame({
        'Feature': list(correlations.keys()),
        'Correlation': list(correlations.values())
    }).sort_values('Correlation', key=abs, ascending=False)

    # 文本输出：便于快速审阅
    print(f"\nCorrelation with target variable '{target_col}':")
    print(corr_df.to_string(index=False))

    # 基于阈值筛选高相关特征（绝对值>=threshold）
    selected_features = corr_df[abs(corr_df['Correlation']) >= threshold]['Feature'].tolist()
    print(f"\nSelected features (|correlation| >= {threshold}): {len(selected_features)}")
    print(f"Features: {selected_features}")

    # ===================== 全局字体设置：新罗马 5号字 =====================
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['axes.unicode_minus'] = False
    FONT_SIZE = 12  # 8号字体

    # ===================== 单独作图：相关性条形图 =====================
    fig1, ax1 = plt.subplots(figsize=(10, 8))
    colors = ['red' if x < 0 else 'blue' for x in corr_df['Correlation']]
    bars = ax1.barh(range(len(corr_df)), corr_df['Correlation'], color=colors, alpha=0.7)

    ax1.set_yticks(range(len(corr_df)))
    ax1.set_yticklabels(corr_df['Feature'], fontsize=FONT_SIZE)
    # ax1.set_xlabel('Pearson Correlation Coefficient', fontsize=FONT_SIZE)

    # 参考线：0与阈值（正负）
    ax1.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax1.axvline(x=threshold, color='green', linestyle='--', linewidth=1)
    ax1.axvline(x=-threshold, color='green', linestyle='--', linewidth=1)

    ax1.grid(axis='x', alpha=0.3)
    ax1.tick_params(axis='x', labelsize=FONT_SIZE)
    ax1.legend().remove()  # 去掉图例

    # 标注数值
    for i, (idx, row) in enumerate(corr_df.iterrows()):
        ax1.text(row['Correlation'], i, f'{row["Correlation"]:.2f}',
                 va='center', ha='left' if row['Correlation'] > 0 else 'right', fontsize=FONT_SIZE)

    plt.tight_layout()
    bar_file = os.path.join(output_dir, f'{dataset_name}_correlation_bar.png')
    plt.savefig(bar_file, dpi=300, bbox_inches='tight')
    print(f"Bar plot saved: {bar_file}")
    if showFig:
        plt.show()
    else:
        plt.close()

    # ===================== 单独作图：相关性热力图 =====================
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    if len(selected_features) > 0:
        selected_data = df[selected_features + [target_col]]
        corr_matrix = selected_data.corr()

        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, vmin=-1, vmax=1, square=True,
                    cbar_kws={"shrink": 0.8}, ax=ax2,
                    annot_kws={'size': FONT_SIZE})

        # 热力图文字统一字号
        ax2.tick_params(axis='x', labelsize=FONT_SIZE)
        ax2.tick_params(axis='y', labelsize=FONT_SIZE)
    else:
        ax2.text(0.5, 0.5, 'No features selected\nwith given threshold',
                 ha='center', va='center', fontsize=FONT_SIZE, transform=ax2.transAxes)

    plt.tight_layout()
    heatmap_file = os.path.join(output_dir, f'{dataset_name}_correlation_heatmap.png')
    plt.savefig(heatmap_file, dpi=300, bbox_inches='tight')
    print(f"Heatmap saved: {heatmap_file}")
    if showFig:
        plt.show()
    else:
        plt.close()

    return corr_df, selected_features


def create_filtered_dataset(df, selected_features, target_col, output_file):
    """
    创建筛选后的数据集

    Parameters:
    -----------
    df : DataFrame
        原始数据集
    selected_features : list
        选中的特征列表
    target_col : str
        目标变量列名
    output_file : str
        输出文件名

    Returns:
    --------
    df_filtered : DataFrame
        筛选后的数据集
    """
    # 最终列：timestamp + 高相关特征 + 目标变量
    final_cols = ['timestamp'] + selected_features + [target_col]
    df_filtered = df[final_cols].copy()

    # 保存数据集（后续相似日与建模直接复用）
    df_filtered.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"Filtered dataset saved: {output_file}")
    print(f"  - Shape: {df_filtered.shape}")
    print(f"  - Columns: {list(df_filtered.columns)}")

    return df_filtered
