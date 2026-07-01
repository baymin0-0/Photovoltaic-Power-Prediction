#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
====================================================
IMF分量功率信号重构脚本 (IMF Components Power Reconstruction)
====================================================

此脚本用于合并build_imf_feature_matrix.py分解的IMF分量和残差，
重构原始功率信号，并生成相应的可视化图表。

主要功能:
- 读取所有IMF分量和残差数据文件
- 合并分量重构功率信号
- 生成分量、残差和重构功率的时序图
- 输出结果到指定路径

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

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置Seaborn风格
sns.set_style("whitegrid")
sns.set_palette("husl")


class IMFPowerReconstructor:
    """
    IMF分量功率重构器

    负责从分解的IMF分量和残差重构原始功率信号
    """

    def __init__(self, base_path: str, dataset_name: str, method: str, date: str):
        """
        初始化重构器

        参数:
        - base_path: 基础路径
        - dataset_name: 数据集名称
        - method: 分解方法
        - date: 日期字符串
        """
        self.base_path = base_path
        self.dataset_name = dataset_name
        self.method = method
        self.date = date

        # 构建数据路径
        self.data_path = os.path.join(
            base_path, dataset_name, method, date
        )

        # 构建输出路径
        self.output_path = os.path.join(
            base_path, dataset_name, method, date
        )

        # 确保输出目录存在
        os.makedirs(self.output_path, exist_ok=True)

        # 数据存储
        self.imf_data = {}  # IMF分量数据
        self.residual_data = None  # 残差数据
        self.reconstructed_power = None  # 重构的功率

    def load_component_data(self) -> bool:
        """
        加载所有IMF分量和残差数据

        返回:
        - bool: 加载是否成功
        """
        try:
            print(f"正在加载 {self.dataset_name} {self.method} {self.date} 的分量数据...")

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

                    # 提取时间戳和分量值
                    timestamps = pd.to_datetime(df['timestamp'])
                    component_values = df[component_col].values

                    # 存储数据
                    if component_name.startswith('IMF'):
                        self.imf_data[component_name] = {
                            'timestamps': timestamps,
                            'values': component_values,
                            'dataframe': df
                        }
                        print(f"加载 {component_name}: {len(component_values)} 个数据点")
                    elif component_name == 'RES':
                        self.residual_data = {
                            'timestamps': timestamps,
                            'values': component_values,
                            'dataframe': df
                        }
                        print(f"加载残差 (RES): {len(component_values)} 个数据点")

                except Exception as e:
                    print(f"加载 {csv_file} 时出错: {e}")
                    continue

            # 验证数据完整性
            if not self.imf_data:
                print("错误: 未找到任何IMF分量数据")
                return False

            if self.residual_data is None:
                print("警告: 未找到残差数据")

            print(f"成功加载 {len(self.imf_data)} 个IMF分量和 {'1' if self.residual_data else '0'} 个残差分量")
            return True

        except Exception as e:
            print(f"加载分量数据时出错: {e}")
            return False

    def reconstruct_power_signal(self) -> bool:
        """
        重构功率信号

        返回:
        - bool: 重构是否成功
        """
        try:
            if not self.imf_data:
                print("错误: 没有IMF分量数据用于重构")
                return False

            print("正在重构功率信号...")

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

            print(f"功率信号重构完成: {len(reconstructed)} 个数据点")
            print(f"重构信号统计: 均值={reconstructed.mean():.4f}, 方差={reconstructed.var():.4f}")
            print(f"重构信号范围: [{reconstructed.min():.4f}, {reconstructed.max():.4f}]")

            return True

        except Exception as e:
            print(f"重构功率信号时出错: {e}")
            return False

    def create_visualization(self) -> bool:
        """
        创建可视化图表

        返回:
        - bool: 可视化是否成功
        """
        try:
            if not self.imf_data and not self.residual_data:
                print("错误: 没有数据用于可视化")
                return False

            print("正在创建可视化图表...")

            # 创建大图
            n_components = len(self.imf_data) + (1 if self.residual_data else 0)
            n_rows = n_components + (1 if self.reconstructed_power else 0)

            fig, axes = plt.subplots(n_rows, 1, figsize=(15, 4 * n_rows), dpi=150)
            if n_rows == 1:
                axes = [axes]

            # 设置时间轴（转换为相对时间以便显示）
            base_time = self.imf_data[list(self.imf_data.keys())[0]]['timestamps']
            time_hours = np.arange(len(base_time)) / 4  # 15分钟间隔转换为小时

            plot_idx = 0

            # 绘制IMF分量
            for imf_name in sorted(self.imf_data.keys()):
                imf_data = self.imf_data[imf_name]

                axes[plot_idx].plot(time_hours, imf_data['values'],
                                    linewidth=1.5, alpha=0.8,
                                    label=f'{imf_name} Component')
                axes[plot_idx].set_title(f'{imf_name} Component - {self.dataset_name} {self.method} {self.date}',
                                         fontsize=12, fontweight='bold')
                axes[plot_idx].set_xlabel('Time (hours)')
                axes[plot_idx].set_ylabel('Amplitude')
                axes[plot_idx].grid(True, alpha=0.3)
                axes[plot_idx].legend()

                # 添加统计信息
                mean_val = imf_data['values'].mean()
                std_val = imf_data['values'].std()
                axes[plot_idx].text(0.02, 0.98,
                                    '.2f',
                                    transform=axes[plot_idx].transAxes,
                                    verticalalignment='top',
                                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

                plot_idx += 1

            # 绘制残差
            if self.residual_data:
                axes[plot_idx].plot(time_hours, self.residual_data['values'],
                                    linewidth=1.5, color='red', alpha=0.8,
                                    label='Residual Component')
                axes[plot_idx].set_title(f'Residual Component - {self.dataset_name} {self.method} {self.date}',
                                         fontsize=12, fontweight='bold')
                axes[plot_idx].set_xlabel('Time (hours)')
                axes[plot_idx].set_ylabel('Amplitude')
                axes[plot_idx].grid(True, alpha=0.3)
                axes[plot_idx].legend()

                # 添加统计信息
                mean_val = self.residual_data['values'].mean()
                std_val = self.residual_data['values'].std()
                axes[plot_idx].text(0.02, 0.98,
                                    '.2f',
                                    transform=axes[plot_idx].transAxes,
                                    verticalalignment='top',
                                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

                plot_idx += 1

            # 绘制重构功率信号
            if self.reconstructed_power:
                axes[plot_idx].plot(time_hours, self.reconstructed_power['values'],
                                    linewidth=2, color='darkgreen', alpha=0.9,
                                    label='Reconstructed Power')
                axes[plot_idx].set_title(f'Reconstructed Power Signal - {self.dataset_name} {self.method} {self.date}',
                                         fontsize=12, fontweight='bold')
                axes[plot_idx].set_xlabel('Time (hours)')
                axes[plot_idx].set_ylabel('Power (kW)')
                axes[plot_idx].grid(True, alpha=0.3)
                axes[plot_idx].legend()

                # 添加统计信息
                mean_val = self.reconstructed_power['values'].mean()
                std_val = self.reconstructed_power['values'].std()
                min_val = self.reconstructed_power['values'].min()
                max_val = self.reconstructed_power['values'].max()
                axes[plot_idx].text(0.02, 0.98,
                                    '.2f',
                                    transform=axes[plot_idx].transAxes,
                                    verticalalignment='top',
                                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

            # 调整布局
            plt.tight_layout()

            # 保存图表
            output_file = os.path.join(
                self.output_path,
                f'{self.dataset_name}_{self.method}_{self.date}_imf_reconstruction.png'
            )
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"可视化图表已保存到: {output_file}")

            # 关闭图表以释放内存
            plt.close()

            # 保存重构数据到CSV
            if self.reconstructed_power:
                output_csv = os.path.join(
                    self.output_path,
                    f'{self.dataset_name}_{self.method}_{self.date}_reconstructed_power.csv'
                )

                # 创建输出DataFrame
                result_df = pd.DataFrame({
                    'timestamp': self.reconstructed_power['timestamps'],
                    'reconstructed_power': self.reconstructed_power['values']
                })

                # 添加各分量数据
                for imf_name, imf_data in self.imf_data.items():
                    result_df[imf_name] = imf_data['values']

                if self.residual_data:
                    result_df['RES'] = self.residual_data['values']

                result_df.to_csv(output_csv, index=False)
                print(f"重构数据已保存到: {output_csv}")

            return True

        except Exception as e:
            print(f"创建可视化时出错: {e}")
            return False

    def run_reconstruction(self) -> bool:
        """
        执行完整的重构流程

        返回:
        - bool: 重构是否成功
        """
        print("=" * 60)
        print(f"开始功率信号重构: {self.dataset_name} {self.method} {self.date}")
        print("=" * 60)

        # 1. 加载分量数据
        if not self.load_component_data():
            return False

        # 2. 重构功率信号
        if not self.reconstruct_power_signal():
            return False

        # 3. 创建可视化
        if not self.create_visualization():
            return False

        print("=" * 60)
        print("功率信号重构完成！")
        print("=" * 60)

        return True


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='IMF分量功率信号重构')
    parser.add_argument('--base_path', type=str, default='../data/step5',
                        help='基础数据路径')
    # ['SolarPower'] ['WindPower']
    parser.add_argument('--dataset_names', type=str, nargs='+',
                        default=['SolarPower', 'WindPower'],
                        help='数据集名称列表')
    parser.add_argument('--methods', type=str, nargs='+',
                        default=['VMD', 'CEEMDAN', 'OPTIMIZE_VMD_CEEMDAN'],
                        help='分解方法列表')
    # 光伏最后7天 ['2019-06-24', '2019-06-25', '2019-06-26', '2019-06-27', '2019-06-28', '2019-06-29', '2019-06-30']
    # 风力最后7天 ['2019-08-25', '2019-08-26', '2019-08-27', '2019-08-28', '2019-08-29', '2019-08-30', '2019-08-31']
    parser.add_argument('--dates', type=str, nargs='+',
                        default=['2019-06-24', '2019-06-25', '2019-06-26', '2019-06-27', '2019-06-28', '2019-06-29', '2019-06-30'],
                        help='日期列表')

    args = parser.parse_args()

    total_processed = 0
    total_success = 0

    # 遍历所有组合
    for dataset_name in args.dataset_names:
        for m in args.methods:
            method = m.lower()
            for date in args.dates:
                print(f"\n处理: {dataset_name} -> {method} -> {date}")

                # 创建重构器并执行
                reconstructor = IMFPowerReconstructor(
                    args.base_path, dataset_name, method, date
                )

                if reconstructor.run_reconstruction():
                    total_success += 1

                total_processed += 1

    print(f"\n{'=' * 60}")
    print(f"批量处理完成: {total_success}/{total_processed} 成功")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
