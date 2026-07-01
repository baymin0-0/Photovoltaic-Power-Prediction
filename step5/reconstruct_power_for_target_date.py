#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
====================================================
目标日期功率信号重构脚本 (Target Date Power Reconstruction)
====================================================

此脚本用于自动遍历指定数据集和分解方法目录，找到所有日期文件夹，
然后从完整的时间序列数据集中筛选对应日期的数据进行功率信号重构。

主要功能:
- 自动遍历目录查找所有可用的日期文件夹
- 从包含完整时间序列的IMF特征文件中筛选特定日期数据
- 根据找到的日期进行数据筛选和重构
- 合并筛选后的IMF分量重构该日期的功率信号
- 生成重构功率的时序图和数据文件

使用示例:
python reconstruct_power_for_target_date.py --dataset_names SolarPower --methods ceemdan

作者: Time Series Analysis Team
日期: 2024
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import argparse
import warnings
import re

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置Seaborn风格
sns.set_style("whitegrid")
sns.set_palette("husl")


class TargetDatePowerReconstructor:
    """
    目标日期功率重构器

    负责从分解的IMF分量和残差重构指定日期的功率信号
    """

    def __init__(self, base_path: str, dataset_name: str, method: str, target_date: str):
        """
        初始化重构器

        参数:
        - base_path: 基础数据路径
        - dataset_name: 数据集名称
        - method: 分解方法
        - target_date: 目标日期字符串
        """
        self.base_path = base_path
        self.dataset_name = dataset_name
        self.method = method
        self.target_date = target_date

        # 构建数据路径
        self.data_path = os.path.join(
            base_path, dataset_name, method, target_date
        )

        # 构建输出路径(与读取路径保持一致)
        self.output_path = os.path.join(
            base_path, dataset_name, method, target_date
        )

        # 确保输出目录存在
        os.makedirs(self.output_path, exist_ok=True)

        # 数据存储
        self.imf_data = {}  # IMF分量数据
        self.residual_data = None  # 残差数据
        self.reconstructed_power = None  # 重构的功率

    def load_component_data(self) -> bool:
        """
        加载目标日期的所有IMF分量和残差数据，并根据target_date筛选数据

        返回:
        - bool: 加载是否成功
        """
        try:
            print(f"正在加载 {self.dataset_name} {self.method} {self.target_date} 的分量数据...")

            # 获取所有CSV文件
            if not os.path.exists(self.data_path):
                print(f"错误: 数据路径不存在 {self.data_path}")
                return False

            csv_files = [f for f in os.listdir(self.data_path)
                         if f.endswith('.csv') and 'features' in f]

            if not csv_files:
                print(f"错误: 在 {self.data_path} 中未找到特征文件")
                return False

            print(f"找到 {len(csv_files)} 个分量文件: {csv_files}")

            # 加载每个分量文件
            for csv_file in csv_files:
                file_path = os.path.join(self.data_path, csv_file)

                try:
                    df = pd.read_csv(file_path)

                    # 提取分量名称
                    if 'IMF' in csv_file:
                        component_name = csv_file.split('_')[0]  # IMF1, IMF2, etc.
                        component_col = component_name
                    elif 'RES' in csv_file:
                        component_name = 'RES'
                        component_col = 'RES'
                    else:
                        continue

                    # 检查必要列是否存在
                    if 'timestamp' not in df.columns:
                        print(f"警告: {csv_file} 缺少timestamp列")
                        continue

                    if component_col not in df.columns:
                        print(f"警告: {csv_file} 缺少{component_col}列")
                        continue

                    # 转换时间戳并筛选目标日期的数据
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                    target_date_filter = df['timestamp'].dt.date == pd.to_datetime(self.target_date).date()
                    filtered_df = df[target_date_filter]

                    if filtered_df.empty:
                        print(f"警告: {csv_file} 中未找到日期 {self.target_date} 的数据")
                        continue

                    # 提取筛选后的时间戳和分量值
                    timestamps = filtered_df['timestamp'].values
                    component_values = filtered_df[component_col].values

                    print(f"筛选 {self.target_date} 数据: {csv_file} -> {len(component_values)} 个数据点")

                    # 存储筛选后的数据
                    if component_name.startswith('IMF'):
                        self.imf_data[component_name] = {
                            'timestamps': timestamps,
                            'values': component_values,
                            'dataframe': filtered_df
                        }
                        print(f"加载 {component_name}: {len(component_values)} 个数据点 (筛选后)")
                    elif component_name == 'RES':
                        self.residual_data = {
                            'timestamps': timestamps,
                            'values': component_values,
                            'dataframe': filtered_df
                        }
                        print(f"加载残差 (RES): {len(component_values)} 个数据点 (筛选后)")

                except Exception as e:
                    print(f"加载 {csv_file} 时出错: {e}")
                    continue

            # 验证数据完整性
            if not self.imf_data:
                print("错误: 未找到任何IMF分量数据")
                return False

            if self.residual_data is None:
                print("警告: 未找到残差数据")

            # 验证所有分量的数据长度是否一致
            lengths = [len(data['values']) for data in self.imf_data.values()]
            if self.residual_data:
                lengths.append(len(self.residual_data['values']))

            if len(set(lengths)) > 1:
                print(f"警告: 不同分量的数据长度不一致: {lengths}")
                # 找到最短的长度，进行截断
                min_length = min(lengths)
                print(f"将所有分量截断为最短长度: {min_length}")

                for component_name in self.imf_data:
                    self.imf_data[component_name]['values'] = self.imf_data[component_name]['values'][:min_length]
                    self.imf_data[component_name]['timestamps'] = self.imf_data[component_name]['timestamps'][:min_length]

                if self.residual_data:
                    self.residual_data['values'] = self.residual_data['values'][:min_length]
                    self.residual_data['timestamps'] = self.residual_data['timestamps'][:min_length]

            print(f"成功加载 {len(self.imf_data)} 个IMF分量和 {'1' if self.residual_data else '0'} 个残差分量")
            print(f"每个分量包含 {min_length if 'min_length' in locals() else lengths[0]} 个数据点")
            return True

        except Exception as e:
            print(f"加载分量数据时出错: {e}")
            return False

    def reconstruct_power_signal(self) -> bool:
        """
        重构目标日期的功率信号

        返回:
        - bool: 重构是否成功
        """
        try:
            if not self.imf_data:
                print("错误: 没有IMF分量数据用于重构")
                return False

            print(f"正在重构 {self.target_date} 的功率信号...")

            # 获取第一个IMF分量的长度作为基准
            first_imf = list(self.imf_data.keys())[0]
            base_length = len(self.imf_data[first_imf]['values'])
            base_timestamps = self.imf_data[first_imf]['timestamps']

            # 初始化重构功率
            reconstructed = np.zeros(base_length)

            # 累加所有IMF分量
            for imf_name, imf_data in self.imf_data.items():
                if len(imf_data['values']) != base_length:
                    print(f"警告: {imf_name} 的长度 ({len(imf_data['values'])}) 与基准长度 ({base_length}) 不匹配")
                    continue

                reconstructed += imf_data['values']
                print(f"添加 {imf_name}: 均值={imf_data['values'].mean():.4f}, 方差={imf_data['values'].var():.4f}")

            # 添加残差（如果存在）
            if self.residual_data is not None:
                if len(self.residual_data['values']) != base_length:
                    print(f"警告: 残差的长度 ({len(self.residual_data['values'])}) 与基准长度 ({base_length}) 不匹配")
                else:
                    reconstructed += self.residual_data['values']
                    print(
                        f"添加残差: 均值={self.residual_data['values'].mean():.4f}, 方差={self.residual_data['values'].var():.4f}")

            # 存储重构结果
            self.reconstructed_power = {
                'timestamps': base_timestamps,
                'values': reconstructed
            }

            print(f"{self.target_date} 功率信号重构完成: {len(reconstructed)} 个数据点")
            print(f"重构信号统计: 均值={reconstructed.mean():.4f}, 方差={reconstructed.var():.4f}")
            print(f"重构信号范围: [{reconstructed.min():.4f}, {reconstructed.max():.4f}]")

            return True

        except Exception as e:
            print(f"重构功率信号时出错: {e}")
            return False

    def create_visualization(self) -> bool:
        """
        创建重构功率信号的可视化图表

        返回:
        - bool: 可视化是否成功
        """
        try:
            if not self.reconstructed_power:
                print("错误: 没有重构功率数据用于可视化")
                return False

            print("正在创建可视化图表...")

            # 创建图表
            fig, ax = plt.subplots(figsize=(15, 6), dpi=150)

            # 设置时间轴（转换为相对时间以便显示）
            time_hours = np.arange(len(self.reconstructed_power['timestamps'])) / 4  # 15分钟间隔转换为小时

            # 绘制重构功率信号
            ax.plot(time_hours, self.reconstructed_power['values'],
                    linewidth=2, color='darkgreen', alpha=0.9,
                    label='Reconstructed Power')

            ax.set_title(f'Reconstructed Power Signal - {self.dataset_name} {self.method} {self.target_date}',
                         fontsize=14, fontweight='bold')
            ax.set_xlabel('Time (hours)')
            ax.set_ylabel('Power (kW)')
            ax.grid(True, alpha=0.3)
            ax.legend()

            # 添加统计信息
            mean_val = self.reconstructed_power['values'].mean()
            std_val = self.reconstructed_power['values'].std()
            min_val = self.reconstructed_power['values'].min()
            max_val = self.reconstructed_power['values'].max()
            ax.text(0.02, 0.98,
                    '.2f',
                    transform=ax.transAxes,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

            # 调整布局
            plt.tight_layout()

            # 保存图表
            output_file = os.path.join(
                self.output_path,
                f'PURE_{self.target_date}_power_reconstruction.png'
            )
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"可视化图表已保存到: {output_file}")

            # 关闭图表以释放内存
            plt.close()

            return True

        except Exception as e:
            print(f"创建可视化时出错: {e}")
            return False

    def save_reconstructed_data(self) -> bool:
        """
        保存重构的功率数据到CSV文件

        返回:
        - bool: 保存是否成功
        """
        try:
            if not self.reconstructed_power:
                print("错误: 没有重构数据可保存")
                return False

            # 保存重构数据到CSV
            output_csv = os.path.join(
                self.output_path,
                f'PURE_{self.target_date}_reconstructed_power.csv'
            )

            # 创建输出DataFrame
            result_df = pd.DataFrame({
                'timestamp': self.reconstructed_power['timestamps'],
                'reconstructed_power': self.reconstructed_power['values']
            })

            result_df.to_csv(output_csv, index=False)
            print(f"重构数据已保存到: {output_csv}")

            return True

        except Exception as e:
            print(f"保存重构数据时出错: {e}")
            return False

    def run_reconstruction(self) -> bool:
        """
        执行完整的重构流程

        返回:
        - bool: 重构是否成功
        """
        print("=" * 60)
        print(f"开始目标日期功率信号重构: {self.dataset_name} {self.method} {self.target_date}")
        print(f"数据路径: {self.data_path}")
        print(f"输出路径: {self.output_path}")
        print("=" * 60)

        # 1. 加载分量数据
        if not self.load_component_data():
            return False

        # 2. 重构功率信号
        if not self.reconstruct_power_signal():
            return False

        # 3. 保存重构数据
        if not self.save_reconstructed_data():
            return False

        # 4. 创建可视化
        if not self.create_visualization():
            return False

        print("=" * 60)
        print(f"{self.target_date} 功率信号重构完成！")
        print("=" * 60)

        return True


def process_single_date(base_path: str, dataset_name: str, method: str, target_date: str) -> bool:
    """
    处理单个日期的重构

    参数:
    - base_path: 基础路径
    - dataset_name: 数据集名称
    - method: 分解方法
    - target_date: 目标日期

    返回:
    - bool: 处理是否成功
    """
    try:
        # 检查数据路径是否存在
        data_path = os.path.join(base_path, dataset_name, method, target_date)
        if not os.path.exists(data_path):
            print(f"跳过: 数据路径不存在 {data_path}")
            return False

        # 检查是否有至少一个IMF特征文件
        csv_files = [f for f in os.listdir(data_path) if f.endswith('.csv') and 'features' in f and 'IMF' in f]
        if not csv_files:
            print(f"跳过: 在 {data_path} 中未找到IMF特征文件")
            return False

        print(f"\n处理: {dataset_name} -> {method} -> {target_date}")

        # 创建重构器并执行
        reconstructor = TargetDatePowerReconstructor(base_path, dataset_name, method, target_date)

        if reconstructor.run_reconstruction():
            return True
        else:
            return False

    except Exception as e:
        print(f"处理 {dataset_name} {method} {target_date} 时出错: {e}")
        return False


def find_date_folders(base_path: str, dataset_names: List[str], methods: List[str]) -> List[Tuple[str, str, str]]:
    """
    查找所有需要处理的日期文件夹

    参数:
    - base_path: 基础路径
    - dataset_names: 数据集名称列表
    - methods: 分解方法列表

    返回:
    - List[Tuple[str, str, str]]: (dataset_name, method, date) 元组列表
    """
    date_folders = []

    for dataset_name in dataset_names:
        for method in methods:
            method_path = os.path.join(base_path, dataset_name, method)

            if not os.path.exists(method_path):
                print(f"警告: 方法路径不存在 {method_path}")
                continue

            # 获取所有日期文件夹
            try:
                items = os.listdir(method_path)
                for item in items:
                    item_path = os.path.join(method_path, item)

                    # 检查是否是日期格式的文件夹 (YYYY-MM-DD)
                    if os.path.isdir(item_path) and re.match(r'\d{4}-\d{2}-\d{2}', item):
                        date_folders.append((dataset_name, method, item))

            except Exception as e:
                print(f"读取方法路径时出错 {method_path}: {e}")
                continue

    return date_folders


def main():
    """
    主函数 - 自动遍历目录并根据找到的日期文件夹进行数据筛选重构
    """
    parser = argparse.ArgumentParser(description='目标日期功率信号重构 - 自动遍历目录并筛选日期数据')
    parser.add_argument('--base_path', type=str, default='../data/step5',
                        help='基础数据路径')
    parser.add_argument('--dataset_names', type=str, nargs='+',
                        default=['SolarPower', 'WindPower'],
                        help='数据集名称列表')
    parser.add_argument('--methods', type=str, nargs='+',
                        default=['ceemdan', 'vmd', 'optimize_vmd_ceemdan'],
                        help='分解方法列表')

    args = parser.parse_args()

    print("=" * 80)
    print("目标日期功率信号重构开始")
    print(f"基础路径: {args.base_path}")
    print(f"数据集: {args.dataset_names}")
    print(f"方法: {args.methods}")
    print("=" * 80)

    # 检查基础路径是否存在
    if not os.path.exists(args.base_path):
        print(f"错误: 基础路径不存在 '{args.base_path}'")
        return

    # 查找所有需要处理的日期文件夹
    date_folders = find_date_folders(args.base_path, args.dataset_names, args.methods)

    if not date_folders:
        print("错误: 未找到任何有效的日期文件夹")
        return

    print(f"\n找到 {len(date_folders)} 个日期文件夹待处理:")
    for dataset, method, date in date_folders:
        print(f"  - {dataset}/{method}/{date} (将从数据中筛选 {date} 的数据)")

    # 处理每个日期文件夹
    total_processed = 0
    total_success = 0

    for dataset_name, method, target_date in date_folders:
        if process_single_date(args.base_path, dataset_name, method, target_date):
            total_success += 1
        total_processed += 1

    print(f"\n{'=' * 80}")
    print(f"批量处理完成: {total_success}/{total_processed} 成功")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
