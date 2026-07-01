#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将SOLETE数据集分离为风力发电机和光伏系统两个独立数据集

处理流程：
1) 读入原始 5min 扩展数据集；
2) 选择公共基础气象字段 + 各自业务相关字段；
3) 生成风电子集(重命名P_Gaia为WindPower)与光伏子集(重命名P_Solar为SolarPower)；
4) 输出两个CSV，并打印基本统计与预览，便于后续校验。
"""
import os
import traceback
import pandas as pd


def split_dataset(origin_dataset_path, save_dir, base_fields, wind_fields, solar_fields):
    """分离数据集为风力发电机和光伏系统两个数据集"""
    os.makedirs(save_dir, exist_ok=True)
    print("Reading original dataset...")
    # 读取完整数据集（含气象、辐照、功率等 21 列）
    df = pd.read_csv(origin_dataset_path)

    # 打印数据规模与时间范围，确认输入正确
    print(f"Original dataset shape: {df.shape}")
    print(f"Time range: {df['timestamp'].min()} to {df['timestamp'].max()}")

    # 创建风力发电机数据集
    print("\nCreating wind power dataset...")
    wind_columns = base_fields + wind_fields
    # 确保所有列都存在（不同版本数据字段可能差异，做一次安全过滤）
    wind_columns = [col for col in wind_columns if col in df.columns]
    df_wind = df[wind_columns].copy()

    # 重命名目标变量为更清晰的名称（Downstream 更易识别）
    df_wind = df_wind.rename(columns={'P_Gaia[kW]': 'WindPower[kW]'})

    # 保存风力发电机数据集（UTF-8 BOM，兼容Excel）
    wind_output_file = os.path.join(save_dir, 'SOLETE_WindPower_15min.csv')
    df_wind.to_csv(wind_output_file, index=False, encoding='utf-8-sig')
    print(f"[OK] Wind power dataset saved: {wind_output_file}")
    print(f"  - Shape: {df_wind.shape}")
    print(f"  - Columns: {len(df_wind.columns)}")
    print(f"  - Column names: {list(df_wind.columns)}")

    # 创建光伏系统数据集
    print("\nCreating solar power dataset...")
    solar_columns = base_fields + solar_fields
    # 确保所有列都存在（安全过滤）
    solar_columns = [col for col in solar_columns if col in df.columns]
    df_solar = df[solar_columns].copy()

    # 重命名目标变量为更清晰的名称
    df_solar = df_solar.rename(columns={'P_Solar[kW]': 'SolarPower[kW]'})

    # 保存光伏系统数据集
    solar_output_file = os.path.join(save_dir, 'SOLETE_SolarPower_15min.csv')
    df_solar.to_csv(solar_output_file, index=False, encoding='utf-8-sig')
    print(f"[OK] Solar power dataset saved: {solar_output_file}")
    print(f"  - Shape: {df_solar.shape}")
    print(f"  - Columns: {len(df_solar.columns)}")
    print(f"  - Column names: {list(df_solar.columns)}")

    # 统计信息（便于快速质量检查）
    print("\n" + "=" * 60)
    print("Dataset splitting completed!")
    print("=" * 60)
    print(f"\nOriginal dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Wind power dataset: {df_wind.shape[0]} rows, {df_wind.shape[1]} columns")
    print(f"Solar power dataset: {df_solar.shape[0]} rows, {df_solar.shape[1]} columns")

    # 缺失值检查（头部窗口的滚动统计通常为NaN属正常现象）
    print("\nMissing values statistics:")
    print(f"Wind power dataset - Total missing values: {df_wind.isnull().sum().sum()}")
    print(f"Solar power dataset - Total missing values: {df_solar.isnull().sum().sum()}")

    # 前几行预览（便于人工校验字段与数值）
    print("\nWind power dataset preview (first 5 rows):")
    print(df_wind.head())
    print("\nSolar power dataset preview (first 5 rows):")
    print(df_solar.head())

    return df_wind, df_solar


if __name__ == "__main__":
    try:
        df_wind, df_solar = split_dataset(origin_dataset_path="../data/step0/SOLETE_Pombo_5min_Expanded_15min.csv", save_dir="../data/step1", base_fields=[
            # 定义字段分类
            # 基础字段（两个数据集都包含，便于对齐与一般性分析）
            'timestamp',
            'TEMPERATURE[degC]',
            'HUMIDITY[%]',
            'WIND_SPEED[m1s]',
            'WIND_DIR[deg]',
            'Pressure[mbar]'
        ], wind_fields=[
            # 风力发电机相关字段（包含1小时窗口统计特征）
            'P_Gaia[kW]',  # 目标变量（风电有功）
            'MeanWindSpeedPrevH',
            'StdWindSpeedPrevH'
        ], solar_fields=[
            # 光伏系统相关字段（包含辐照、太阳位置与组件温度等）
            'GHI[kW1m2]',
            'POA Irr[kW1m2]',
            'P_Solar[kW]',  # 目标变量（光伏有功）
            'Azimuth[deg]',
            'Elevation[deg]',
            'TempModule',
            'TempCell',
            'TempModule_RP',
            'MeanPrevH',
            'StdPrevH'
        ])
        print("\n[SUCCESS] Dataset splitting completed successfully!")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        traceback.print_exc()
