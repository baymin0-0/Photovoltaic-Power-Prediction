# -*- coding: utf-8 -*-
"""
使用示例：独立的数据扩展模块

演示如何使用 solete_data_expander.py 来扩展SOLETE数据集
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from solete_data_importer import import_PV_WT_data
from solete_data_expander import expand_solete_dataset
from convert_h5_csv_format import convert_h5_to_csv
from solete_data_filter import preprocess_timeseries


def plot_resampled_signals(data, output_dir, file_name_prefix, max_cols_per_plot=6):
    """
    将重采样后数据集中的每列信号进行作图显示

    Parameters:
    - data: 重采样后的DataFrame
    - output_dir: 输出目录
    - file_name_prefix: 文件名前缀
    - max_cols_per_plot: 每个图表最多显示的列数
    """
    print("\n开始绘制重采样后数据集的信号图...")

    # 获取数值列（排除时间戳列）
    timestamp_cols = ['timestamp', 'time', 'date', 'datetime']
    numeric_cols = []
    for col in data.columns:
        if col.lower() not in [t.lower() for t in timestamp_cols] and pd.api.types.is_numeric_dtype(data[col]):
            numeric_cols.append(col)

    if not numeric_cols:
        print("警告: 未找到数值列进行绘图")
        return

    print(f"发现 {len(numeric_cols)} 个数值列需要绘制")

    # 设置matplotlib参数
    plt.rcParams['figure.figsize'] = (15, 10)
    plt.rcParams['font.size'] = 10

    # 分批绘制，每批最多max_cols_per_plot个列
    num_plots = (len(numeric_cols) + max_cols_per_plot - 1) // max_cols_per_plot

    for plot_idx in range(num_plots):
        start_col = plot_idx * max_cols_per_plot
        end_col = min((plot_idx + 1) * max_cols_per_plot, len(numeric_cols))
        cols_to_plot = numeric_cols[start_col:end_col]

        # 创建子图
        n_cols = len(cols_to_plot)
        n_rows = (n_cols + 2) // 3  # 每行最多3个子图

        fig, axes = plt.subplots(n_rows, min(3, n_cols), figsize=(15, 4*n_rows))
        if n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        elif n_cols <= 3:
            axes = axes.reshape(1, -1) if n_rows == 1 else axes
        else:
            axes = axes.flatten()

        # 绘制每个列
        for i, col in enumerate(cols_to_plot):
            ax = axes[i] if n_cols > 1 else axes
            ax.plot(data.index if hasattr(data, 'index') and isinstance(data.index, pd.DatetimeIndex) else range(len(data)),
                   data[col], linewidth=1.5, alpha=0.8)
            ax.set_title(f'{col}', fontsize=12, fontweight='bold')
            ax.set_xlabel('时间点' if not hasattr(data, 'index') or not isinstance(data.index, pd.DatetimeIndex) else '时间')
            ax.set_ylabel(col, fontsize=10)
            ax.grid(True, alpha=0.3)

            # 添加统计信息
            mean_val = data[col].mean()
            std_val = data[col].std()
            ax.axhline(y=mean_val, color='red', linestyle='--', alpha=0.7, label=f'均值: {mean_val:.2f}')
            ax.legend(fontsize=8)

        # 隐藏多余的子图
        for i in range(len(cols_to_plot), len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()

        # 保存图表
        plot_filename = f"{file_name_prefix}_signals_plot_{plot_idx+1}.png"
        plot_path = os.path.join(output_dir, plot_filename)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"信号图 {plot_idx+1}/{num_plots} 已保存到: {plot_filename}")

        plt.show()  # 显示图表
        plt.close()

    print(f"共生成了 {num_plots} 个信号图表")


def missing_check(dataset):
    missing_counts = dataset.isnull().sum()
    missing_cols = missing_counts[missing_counts > 0]
    if len(missing_cols) > 0:
        print("\n缺失值统计：")
        print("-" * 60)
        for col in missing_cols.index:
            missing_num = missing_counts[col]
            missing_pct = (missing_num / len(dataset)) * 100
            print(f"  {col}: {missing_num} 个缺失值 ({missing_pct:.2f}%)")
        print("-" * 60)
        return False
    else:
        return True


def main(solete_path, output_dir, output_file_name, resampled_interval='15min'):
    """使用步骤"""

    # 1. 导入PV和WT配置信息
    pv_info, wt_info = import_PV_WT_data()

    # 2. 加载原始SOLETE数据
    data = pd.read_hdf(solete_path)

    # 3. 配置控制变量
    control_var = {
        'IntrinsicFeature': 'P_Solar[kW]',  # 目标特征
        'PossibleFeatures': [
            # 原始特征
            'TEMPERATURE[degC]', 'HUMIDITY[%]', 'WIND_SPEED[m1s]',
            'WIND_DIR[deg]', 'GHI[kW1m2]', 'POA Irr[kW1m2]',
            'P_Gaia[kW]', 'P_Solar[kW]', 'Pressure[mbar]',
            # 扩展特征（会自动添加）
            'Pac', 'Pdc', 'TempModule', 'TempCell',
            # 可选特征
            'TempModule_RP',  # 高级热力学模型（计算较慢）
            'HoursOfDay',  # 时间特征
            'MeanPrevH', 'StdPrevH',  # 统计特征
            'MeanWindSpeedPrevH', 'StdWindSpeedPrevH',  # 风速统计特征
        ],
        'H': 12,  # 滚动窗口大小（5分钟数据，12步=1小时）
        'OriginalFeatures': list(data.columns),  # 原始特征列表（用于日志）
    }

    # 4. 执行数据扩展
    expand_solete_dataset(data, pv_info, wt_info, control_var)

    # 5. 查看扩展后的数据
    print("\n扩展后的数据列：")
    print(data.columns.tolist())
    print(f"\n数据形状: {data.shape}")

    # 检查缺失值
    if missing_check(dataset=data):
        print("\n✓ 扩展后所有列均无缺失值")
    else:
        print("\n⚠ 扩展后存在缺失值")

    # 6. 保存扩展后的数据（可选）
    data.to_hdf(os.path.join(output_dir, f'{output_file_name}.h5'), key='data', mode='w')
    print(f"\n已保存扩展数据到: {output_file_name}.h5")

    # 执行转换
    if convert_h5_to_csv(os.path.join(output_dir, f'{output_file_name}.h5'),
                         os.path.join(output_dir, f'{output_file_name}.csv'), group_name='data'):
        print(f"{output_file_name}.csv转换成功!")
    else:
        print(f"{output_file_name}.csv转换失败!")

    # 7. 数据重采样过滤（将原5min的分辨率重采样为15min）并保存
    print("\n步骤7: 数据重采样过滤（5min -> 15min）")
    csv_file_path = os.path.join(output_dir, f'{output_file_name}.csv')
    resampled_csv_path = os.path.join(output_dir, f'{output_file_name}_15min.csv')

    # 检查CSV文件是否存在
    if not os.path.exists(csv_file_path):
        print(f"错误: CSV文件不存在 {csv_file_path}")
        return data

    # 执行重采样（5min -> 15min，使用平均值聚合）
    try:
        resampled_data = preprocess_timeseries(
            input_path=csv_file_path,
            output_path=resampled_csv_path,
            timestamp_col='timestamp',  # 假设时间戳列名为timestamp
            interval=resampled_interval,  # 重采样到(默认15分钟)
            merge_rule='mean',  # 使用平均值聚合
            convert_to_numeric=True,
            drop_non_numeric=True,
            fill_missing=False,  # 不进行缺失值填充
            logger=None
        )
        print(f"重采样完成！15min数据已保存到: {resampled_csv_path}")
        print(f"重采样后数据形状: {resampled_data.shape}")

        # 检查缺失值
        if missing_check(dataset=resampled_data):
            print("\n✓ 重采样后所有列均无缺失值")
        else:
            print("\n⚠ 重采样后存在缺失值")

    except Exception as e:
        print(f"重采样过程中出现错误: {e}")
        return data

    # 8. 将最终重采样后的数据集中的每列信号进行作图显示
    print("\n步骤8: 绘制重采样后数据集的信号图")
    try:
        plot_resampled_signals(
            data=resampled_data,
            output_dir=output_dir,
            file_name_prefix=f"{output_file_name}_15min",
            max_cols_per_plot=6  # 每个图表最多显示6列
        )
        print("信号图绘制完成！")
    except Exception as e:
        print(f"绘图过程中出现错误: {e}")

    return data


if __name__ == "__main__":
    # 获取脚本所在目录的绝对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    main(
        solete_path=os.path.join(project_root, "data", "step0", "SOLETE_Pombo_5min.h5"),
        output_dir=os.path.join(project_root, "data", "step0"),
        output_file_name="SOLETE_Pombo_5min_Expanded"
    )
