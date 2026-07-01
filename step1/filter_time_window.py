#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对split_dataset.py分离的数据集进行时间窗口筛选

处理流程：
1) 读取风力发电机和光伏系统数据集；
2) 可选：筛选指定年月的日期范围数据；
3) 筛选每天指定时间范围内的数据（如8:00-20:00）；
4) 输出筛选后的数据集到data/step1目录下。

使用示例：
- 只筛选时间范围：filter_time_window(input_file, output_file, "8:00-20:00")
- 筛选月份+时间范围：filter_time_window(input_file, output_file, "8:00-20:00", "2019-08")
- 筛选日期范围+时间范围：filter_time_window(input_file, output_file, "8:00-20:00", "2019-08-01,2019-08-15")
"""
import os
import traceback
import pandas as pd


def filter_time_window(input_file, output_file, time_range="5:00-20:00", year_month_range=None):
    """对单个数据集进行时间窗口筛选

    Args:
        input_file (str): 输入文件路径
        output_file (str): 输出文件路径
        time_range (str): 时间范围字符串，格式为"HH:MM-HH:MM"，如"8:00-20:00"
        year_month_range (str, optional): 年月范围，格式为"YYYY-MM"或"YYYY-MM-01,YYYY-MM-DD"
                                         如"2019-08"表示2019年8月整月，或"2019-08-01,2019-08-15"表示指定日期范围
    """
    # 解析时间范围字符串
    try:
        start_time_str, end_time_str = time_range.split('-')
        start_hour, start_minute = map(int, start_time_str.split(':'))
        end_hour, end_minute = map(int, end_time_str.split(':'))
    except (ValueError, IndexError):
        raise ValueError(f"Invalid time_range format: {time_range}. Expected format: 'HH:MM-HH:MM'")

    # 解析年月范围参数
    date_filter_start = None
    date_filter_end = None
    if year_month_range is not None:
        try:
            if ',' in year_month_range:
                # 处理日期范围格式，如"2019-08-01,2019-08-31"
                start_date_str, end_date_str = year_month_range.split(',')
                date_filter_start = pd.to_datetime(start_date_str.strip())
                date_filter_end = pd.to_datetime(end_date_str.strip()) + pd.Timedelta(days=1)  # 包含结束日期
            else:
                # 处理月份格式，如"2019-08"
                year, month = map(int, year_month_range.split('-'))
                import calendar
                _, last_day = calendar.monthrange(year, month)
                date_filter_start = pd.Timestamp(f'{year}-{month:02d}-01')
                date_filter_end = pd.Timestamp(f'{year}-{month:02d}-{last_day}') + pd.Timedelta(days=1)
        except (ValueError, IndexError):
            raise ValueError(f"Invalid year_month_range format: {year_month_range}. Expected format: 'YYYY-MM' or 'YYYY-MM-DD,YYYY-MM-DD'")

    print(f"Processing file: {os.path.basename(input_file)}")
    print(f"Time window: {time_range}")
    if year_month_range:
        print(f"Year-Month range: {year_month_range}")

    if not os.path.exists(input_file):
        print(f"[ERROR] Input file not found: {input_file}")
        return None

    # 读取数据集
    df = pd.read_csv(input_file)
    print(f"Original shape: {df.shape}")

    # 将timestamp转换为datetime对象
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # 先应用日期范围筛选（如果指定了的话）
    if date_filter_start is not None and date_filter_end is not None:
        df = df[(df['timestamp'] >= date_filter_start) & (df['timestamp'] < date_filter_end)].copy()
        print(f"Date filtered shape: {df.shape}")

    # 将时间格式化为字符串进行筛选
    filter_start = f"{start_hour:02d}:{start_minute:02d}:00"
    filter_end = f"{end_hour:02d}:{end_minute:02d}:00"

    # 使用字符串between方法筛选时间范围内的数据
    time_strings = df['timestamp'].dt.strftime('%H:%M:%S')
    df_filtered = df[time_strings.between(filter_start, filter_end)].copy()

    # 保存筛选后的数据集
    df_filtered.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"[OK] Filtered dataset saved: {output_file}")
    print(f"  - Filtered shape: {df_filtered.shape}")
    print(f"  - Retained ratio: {df_filtered.shape[0] / df.shape[0] * 100:.1f}%")
    print(f"  - Time range: {df_filtered['timestamp'].min()} to {df_filtered['timestamp'].max()}")

    return df_filtered


if __name__ == "__main__":
    try:
        # 配置参数
        input_dir = os.path.join(os.path.dirname(__file__), "../data/step1")  # 输入目录
        output_dir = os.path.join(os.path.dirname(__file__), "../data/step1")  # 输出目录

        # time_range = "5:00-20:00"  # 时点时间范围
        # 可选：指定年月范围，如"2019-08"表示2019年8月整月，或"2019-08-01,2019-08-15"表示日期范围
        # year_month_range = "2019-08"  # 筛选2019年8月的数据
        # year_month_range = "2018-06-01,2019-06-30"  # 不指定年月范围，处理所有数据

        # 处理风力发电机数据集
        # wind_input_file = os.path.join(input_dir, 'SOLETE_WindPower_15min.csv')
        # wind_output_file = os.path.join(output_dir, 'SOLETE_WindPower_15min_windows.csv')
        # print("=" * 60)
        # print("Filtering wind power dataset...")
        # df_wind_filtered = filter_time_window(wind_input_file, wind_output_file, time_range="00:00-23:45", year_month_range="2018-06-01,2019-06-30")

        # 处理光伏系统数据集
        solar_input_file = os.path.join(input_dir, 'SOLETE_SolarPower_15min.csv')
        solar_output_file = os.path.join(output_dir, 'SOLETE_SolarPower_15min_windows.csv')
        print("\n" + "=" * 60)
        print("Filtering solar power dataset...")
        df_solar_filtered = filter_time_window(solar_input_file, solar_output_file, time_range="5:00-20:00", year_month_range="2018-06-01,2019-06-30")

        print("\n" + "=" * 60)
        print("[SUCCESS] Time window filtering completed successfully!")
        print(f"Filtered datasets saved to: {output_dir}")

    except Exception as e:
        print(f"\n[ERROR] {e}")
        traceback.print_exc()
