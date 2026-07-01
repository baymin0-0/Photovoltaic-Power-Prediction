#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对光伏发电数据集进行皮尔逊相关分析
筛选高相关性特征并生成新数据集

处理流程：
1) 读取光伏发电数据集；
2) 对特征与目标变量做Pearson相关；
3) 依据阈值筛选高相关特征并画图（条形图+热力图）；
4) 生成仅含高相关特征+目标的"筛选后数据集"；
5) 输出结果CSV与可视化，作为后续相似日与建模的输入依据。
"""
import os
import pandas as pd
from correlation_utils import analyze_correlation, create_filtered_dataset


def main(dataset_path, threshold, output_dir):
    """主函数：光伏发电数据集相关性分析流程"""
    os.makedirs(output_dir, exist_ok=True)

    # 确定数据分辨率（从文件名中提取）
    if '15min' in dataset_path:
        resolution = '15min'
        dataset_name = 'SolarPower_15min'
    else:
        resolution = '5min'
        dataset_name = 'SolarPower_5min'

    print("=" * 60)
    print(f"Solar Power Dataset ({resolution}) - Pearson Correlation Analysis and Feature Selection")
    print("=" * 60)

    # 读取数据集（由split_dataset.py 生成）
    print("\nLoading solar power dataset...")
    df_solar = pd.read_csv(dataset_path)

    print(f"Solar power dataset: {df_solar.shape}")

    # 分析光伏发电数据集（目标：SolarPower[kW]）
    target_solar = 'SOLARPOWER[KW]'
    corr_solar, selected_solar = analyze_correlation(
        df_solar, target_solar, dataset_name, threshold=threshold, output_dir=output_dir
    )

    # 创建筛选后的数据集（作为相似日选择与建模输入）
    print("\n" + "=" * 60)
    print("Creating filtered dataset...")
    print("=" * 60)

    # 光伏发电筛选数据集
    if len(selected_solar) > 0:
        filtered_filename = f'SOLETE_SolarPower_{resolution}_Filtered.csv'
        df_solar_filtered = create_filtered_dataset(
            df_solar, selected_solar, target_solar,
            os.path.join(output_dir, filtered_filename)
        )
    else:
        print("Warning: No features selected for solar power dataset!")

    # 保存相关性分析结果（便于追踪与复现）
    results_filename = f'SolarPower_{resolution}_correlation_results.csv' if resolution == '15min' else 'SolarPower_correlation_results.csv'
    corr_solar.to_csv(os.path.join(output_dir, results_filename), index=False, encoding='utf-8-sig')

    print("\n" + "=" * 60)
    print("Analysis Summary")
    print("=" * 60)
    print(f"\nSolar Power Dataset ({resolution}):")
    print(f"  - Original features: {len(df_solar.columns) - 2}")  # 排除timestamp和目标变量
    print(f"  - Selected features: {len(selected_solar)}")
    print(f"  - Correlation threshold: {threshold}")

    print("\n[SUCCESS] Solar power correlation analysis completed!")
    print("\nGenerated files:")
    analysis_image = f'SolarPower_{resolution}_correlation_analysis.png' if resolution == '15min' else 'SolarPower_correlation_analysis.png'
    print(f"  - {analysis_image}")
    print(f"  - {results_filename}")
    print(f"  - {filtered_filename}")


if __name__ == "__main__":
    try:
        # 设置相关性阈值（可酌情提高以压缩特征维度）绝对值大于 threshold 的特征将被保留
        # 获取脚本所在目录的绝对路径
        import os
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)

        main(
            dataset_path=os.path.join(project_root, "data", "step1", "SOLETE_SolarPower_15min_windows.csv"),
            threshold=0.15,
            output_dir=os.path.join(project_root, "data", "step2", "SolarPower")
        )
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback

        traceback.print_exc()
