# -*- coding: utf-8 -*-
# @Time    : 21/12/2025 下午3:46
# @Author  : Jenkins
# @File    : convertformat.py
# @Software: PyCharm
import h5py
import numpy as np
import pandas as pd


def print_h5_structure(h5_path):
    """打印 HDF5 文件的完整结构和内容信息"""
    with h5py.File(h5_path, 'r') as f:
        print(f"HDF5 文件结构: {h5_path}")
        print("=" * 50)

        # 递归打印所有组和数据集
        def print_attrs(name, obj):
            # 获取对象类型（组或数据集）
            obj_type = "Group" if isinstance(obj, h5py.Group) else "Dataset"

            # 打印路径和类型
            print(f"{name}  ({obj_type})")

            # 打印数据集的额外信息（形状、数据类型）
            if obj_type == "Dataset":
                print(f"  Shape: {obj.shape}")
                print(f"  Dtype: {obj.dtype}")

                # 对于小数据集，打印前几个元素
                if 0 < obj.size <= 100:
                    print(f"  First few elements: {obj[:5]}..." if obj.size > 5 else f"  Data: {obj[:]}")

            # 打印属性（如果有）
            if obj.attrs:
                print("  Attributes:")
                for key, val in obj.attrs.items():
                    print(f"    {key}: {val}")
            print("-" * 30)

        # 递归遍历并打印
        f.visititems(print_attrs)


def convert_h5_to_csv(h5_file_path, csv_file_path, group_name='DATA'):
    """
    将 .h5 格式的 HDF5 文件转换为 CSV 文件

    参数:
    h5_file_path (str): 输入 HDF5 文件的路径
    csv_file_path (str): 输出 CSV 文件的路径
    """
    try:
        print(f"正在读取 HDF5 文件: {h5_file_path}")

        # 打开 HDF5 文件
        with h5py.File(h5_file_path, 'r') as h5_file:
            # 获取数据
            data_group = h5_file[group_name]

            # 获取列名 (axis0 或 block0_items)
            columns_dataset = data_group['block0_items']
            columns = [item.decode('utf-8') for item in columns_dataset[:]]

            # 获取数据值
            values_dataset = data_group['block0_values']
            data_values = values_dataset[:]

            # 获取时间索引
            time_dataset = data_group['axis1']

            # 读取时间戳为数组
            time_values = time_dataset[:]

            # 打印时间戳样本，帮助确定时间单位
            print(f"时间戳数据类型: {time_values.dtype}")
            print(f"时间戳范围: {time_values.min()} 到 {time_values.max()}")
            print(f"前10个时间戳: {time_values[:10]}")

            # 尝试使用 pandas.to_datetime 处理时间戳
            # 先将时间戳转换为 float64 以避免整数溢出
            time_values_float = time_values.astype(np.float64)

            # 自动检测时间单位
            max_value = np.max(time_values_float)

            if max_value > 1e18:
                print("使用纳秒作为时间单位")
                time_unit = 'ns'
            elif max_value > 1e15:
                print("使用微秒作为时间单位")
                time_unit = 'us'
            elif max_value > 1e12:
                print("使用毫秒作为时间单位")
                time_unit = 'ms'
            elif max_value > 1e9:
                print("使用秒作为时间单位")
                time_unit = 's'
            else:
                # 对于较小的值，假设是从某个基准时间开始的分钟数
                print("使用分钟作为时间单位，从 2000-01-01 开始")
                base_time = pd.Timestamp('2000-01-01')
                time_index = [base_time + pd.Timedelta(minutes=t) for t in time_values_float]
                time_unit = None  # 不使用 pandas.to_datetime

            # 如果确定了时间单位，使用 pandas.to_datetime
            if time_unit:
                # 尝试转换时间戳
                try:
                    time_index = pd.to_datetime(time_values_float, unit=time_unit)
                except Exception as e:
                    print(f"使用 pandas.to_datetime 转换失败: {e}")
                    print("回退到手动计算时间")
                    # 回退到手动计算，假设从 1970-01-01 开始
                    base_time = pd.Timestamp('1970-01-01')
                    if time_unit == 'ns':
                        time_index = [base_time + pd.Timedelta(nanoseconds=t) for t in time_values_float]
                    elif time_unit == 'us':
                        time_index = [base_time + pd.Timedelta(microseconds=t) for t in time_values_float]
                    elif time_unit == 'ms':
                        time_index = [base_time + pd.Timedelta(milliseconds=t) for t in time_values_float]
                    elif time_unit == 's':
                        time_index = [base_time + pd.Timedelta(seconds=t) for t in time_values_float]
                    else:
                        raise ValueError("无法处理的时间单位")

            # 创建 DataFrame
            df = pd.DataFrame(data=data_values, index=time_index, columns=columns)

            # 保存为 CSV
            print(f"正在保存 CSV 文件: {csv_file_path}")
            df.to_csv(csv_file_path, index_label='timestamp')

            print(f"转换完成! CSV 文件大小: {len(df)} 行, {len(df.columns)} 列")

    except Exception as e:
        print(f"转换过程中发生错误: {e}")
        return False

    return True