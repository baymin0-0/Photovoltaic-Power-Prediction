# -*- coding: utf-8 -*-
"""
IMF分解结果可视化模块

对IMF分解结果进行可视化，包括：
- 绘制各个IMF分量和残差
- 绘制分量还原功率（所有IMF+RES的和）
- 对比原始功率和还原功率
"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr
from decompose_utils import (
    setup_logger,
    ensure_dir,
    get_target_col
)


def ensure_chinese_font():
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['axes.unicode_minus'] = False


def load_imf_data(imf_file: str) -> pd.DataFrame:
    """加载IMF分解结果CSV文件
    
    参数:
    - imf_file: IMF分解结果CSV文件路径
    
    返回:
    - 包含IMF分量和残差的DataFrame
    """
    if not os.path.exists(imf_file):
        raise FileNotFoundError(f"未找到IMF文件: {imf_file}")
    df = pd.read_csv(imf_file)
    return df


def _sort_imf_columns(imf_cols: list) -> list:
    """对IMF列进行智能排序，支持多种命名格式

    参数:
    - imf_cols: IMF列名列表

    返回:
    - 排序后的IMF列名列表
    """
    def sort_key(col: str) -> tuple:
        """排序键：优先级从高到低
        1. IMF1, IMF2, IMF3, ... (按数字从小到大)
        2. 其他IMF开头的列
        """

        # 处理频率命名的IMF
        # 处理 IMF1, IMF2, ... 格式
        try:
            cleaned = col.replace('IMF', '').replace('_', '')
            if cleaned:  # 确保不是空字符串
                parts = cleaned.split()
                if parts:  # 确保split后有元素
                    num = int(parts[0])
                    return (3, num)  # 数字格式排在后面
            return (4, col)  # 不是有效数字格式
        except (ValueError, AttributeError, IndexError):
            return (4, col)  # 其他格式排在最后

    return sorted(imf_cols, key=sort_key)


def reconstruct_imfs_power(imf_df: pd.DataFrame) -> np.ndarray:
    """从IMF分量重构功率

    参数:
    - imf_df: 包含IMF分量的DataFrame

    返回:
    - 重构的功率数组
    """
    # 获取所有IMF列（支持多种格式：IMF1/IMF2/...）
    imf_cols = [col for col in imf_df.columns if col.startswith('IMF')]
    # 计算所有IMF的和
    imf_sum = imf_df[imf_cols].sum(axis=1).values
    # 不再加上残差
    # if 'RES' in imf_df.columns:
    #     reconstructed = imf_sum + imf_df['RES'].values
    reconstructed = imf_sum
    return reconstructed


def plot_imf_components(imf_df: pd.DataFrame, date_str: str, method: str,
                        output_path: str, figsize: tuple = (10, 5)):
    """绘制各个IMF分量和残差

    参数:
    - imf_df: 包含IMF分量和残差的DataFrame
    - date_str: 日期字符串
    - method: 分解方法名称
    - output_path: 输出图片路径
    - figsize: 图片大小
    """
    ensure_chinese_font()
    FONT_SIZE = 7.5  # 5号字体
    # 获取所有IMF列和残差列（支持多种命名格式）
    imf_cols = _sort_imf_columns([col for col in imf_df.columns if col.startswith('IMF')])
    res_col = 'RES' if 'RES' in imf_df.columns else None

    n_components = len(imf_cols) + (1 if res_col else 0)
    n_rows = (n_components + 1) // 2  # 自动计算行数（2列布局）

    # ====================== 核心修改：自动调高子图高度 ======================
    # 每行高度设为 3.0（可自由调整），宽度保持 10
    row_height = 1.0
    fig_height = n_rows * row_height
    fig, axes = plt.subplots(n_rows, 2, figsize=(10, fig_height))
    # ======================================================================

    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()

    # 绘制各个IMF分量
    for idx, col in enumerate(imf_cols):
        ax = axes[idx]
        ax.plot(imf_df[col].values, linewidth=1.5)
        # ax.set_title(f'{col}', fontsize=12, fontweight='bold')
        ax.set_xlabel('time point', fontsize=FONT_SIZE)
        ax.set_ylabel('amplitude (kW)', fontsize=FONT_SIZE)
        ax.grid(True, alpha=0.3)

    # 绘制残差
    if res_col:
        ax = axes[len(imf_cols)]
        ax.plot(imf_df[res_col].values, linewidth=1.5, color='red')
        # ax.set_title(f'{res_col} (残差)', fontsize=12, fontweight='bold')
        ax.set_xlabel('time point', fontsize=FONT_SIZE)
        ax.set_ylabel('amplitude (kW)', fontsize=FONT_SIZE)
        ax.grid(True, alpha=0.3)

    # 隐藏多余的子图
    for idx in range(len(imf_cols) + (1 if res_col else 0), len(axes)):
        axes[idx].axis('off')

    # plt.suptitle(f'{method.upper()} decompose - IMF Component and Residual ({date_str})',
    #              fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_reconstruction_comparison(imf_df: pd.DataFrame, original_power: np.ndarray,
                                   date_str: str, method: str, output_path: str,
                                   figsize: tuple = (10, 5)):
    """绘制重构功率对比图

    参数:
    - imf_df: 包含IMF分量的DataFrame
    - original_power: 原始功率数组
    - date_str: 日期字符串
    - method: 分解方法名称
    - output_path: 输出图片路径
    - figsize: 图片大小
    """
    ensure_chinese_font()
    FONT_SIZE = 7.5  # 5号字体

    # 重构功率
    reconstructed = reconstruct_imfs_power(imf_df)

    fig, axes = plt.subplots(2, 1, figsize=figsize)

    # 子图1：重构功率对比
    ax1 = axes[0]
    if original_power is not None:
        min_len = min(len(original_power), len(reconstructed))
        ax1.plot(original_power[:min_len], label='Original power', linewidth=2, alpha=0.7)
        ax1.plot(reconstructed[:min_len], label='Component Reconstructed Power', linewidth=2, alpha=0.7, linestyle='--')
        ax1.legend(fontsize=11)
        # ax1.set_title(f'{method.upper()} 分解 - 原始功率 vs 分量重构功率 ({date_str})',
        #              fontsize=12, fontweight='bold')
    else:
        ax1.plot(reconstructed, label='Component Reconstructed Power', linewidth=2, color='blue')
        ax1.legend(fontsize=11)
        # ax1.set_title(f'{method.upper()} 分解 - 分量重构功率 ({date_str})',
        #              fontsize=12, fontweight='bold')
    ax1.set_xlabel('time point', fontsize=FONT_SIZE)
    ax1.set_ylabel('power (kW)', fontsize=FONT_SIZE)
    ax1.grid(True, alpha=0.3)

    # 子图2：误差分析和性能指标
    if original_power is not None:
        ax2 = axes[1]
        min_len = min(len(original_power), len(reconstructed))
        orig = original_power[:min_len]
        recon = reconstructed[:min_len]
        error = orig - recon

        ax2.plot(error, label='error', linewidth=1.5, color='red', alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax2.legend(fontsize=11)
        ax2.set_xlabel('time point', fontsize=FONT_SIZE)
        ax2.set_ylabel('error (kW)', fontsize=FONT_SIZE)
        ax2.grid(True, alpha=0.3)

        # 计算性能指标
        mae = mean_absolute_error(orig, recon)
        mse = mean_squared_error(orig, recon)
        rmse = np.sqrt(mse)

        # 计算NRMSE（归一化RMSE）
        orig_std = np.std(orig)
        nrmse = rmse / orig_std if orig_std > 0 else 0.0

        # 计算相关系数
        try:
            corr, _ = pearsonr(orig, recon)
        except:
            corr = np.corrcoef(orig, recon)[0, 1]

        # 计算R²
        r2 = r2_score(orig, recon)

        # 在子图中显示指标
        metrics_text = f'MAE: {mae:.2f} kW\nMSE: {mse:.2f} kW^2\nRMSE: {rmse:.2f} kW\nNRMSE: {nrmse:.4f}\nCorr: {corr:.4f}\nR^2: {r2:.4f}'
        ax2.text(0.02, 0.98, metrics_text, transform=ax2.transAxes,
                verticalalignment='top', horizontalalignment='left',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                fontsize=FONT_SIZE, fontweight='bold')

        # ax2.set_title(f'分量重构误差分析', fontsize=12, fontweight='bold')
    else:
        axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_imf_summary(imf_df: pd.DataFrame, date_str: str, method: str,
                     output_path: str, figsize: tuple = (10, 5)):
    """绘制IMF分量汇总图（所有分量叠加显示）
    统一样式：Times New Roman / 5号字体 / 无标题 / 无图例
    """
    ensure_chinese_font()
    FONT_SIZE = 7.5  # 5号字体

    # 获取所有IMF列和残差列
    imf_cols = _sort_imf_columns([col for col in imf_df.columns if col.startswith('IMF')])
    res_col = 'RES' if 'RES' in imf_df.columns else None

    n_components = len(imf_cols) + (1 if res_col else 0)

    # ====================== 核心修改：自动调高每个子图高度 ======================
    # 每个子图高度设为 1.8（可自己改大/改小），宽度保持 10 不变
    subplot_height = 0.8
    fig_height = n_components * subplot_height
    fig, axes = plt.subplots(n_components, 1, figsize=(10, fig_height), sharex=True)
    # ==========================================================================

    # 绘制各个IMF分量和残差
    for idx, col in enumerate(imf_cols):
        axes[idx].plot(imf_df[col].values, linewidth=1.5)
        axes[idx].set_ylabel(f'{col}', fontsize=FONT_SIZE)
        axes[idx].tick_params(axis='both', labelsize=FONT_SIZE)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].set_xlim(0, len(imf_df))

    if res_col:
        axes[len(imf_cols)].plot(imf_df[res_col].values, linewidth=1.5, color='red')
        axes[len(imf_cols)].set_ylabel(f'{res_col}', fontsize=FONT_SIZE)
        axes[len(imf_cols)].tick_params(axis='both', labelsize=FONT_SIZE)
        axes[len(imf_cols)].grid(True, alpha=0.3)
        axes[len(imf_cols)].set_xlim(0, len(imf_df))

    # 绘制重构功率
    # reconstructed = reconstruct_imfs_power(imf_df)
    # axes[-1].plot(reconstructed, linewidth=2, color='blue')
    # axes[-1].set_ylabel('Reconstructed (kW)', fontsize=FONT_SIZE)
    # axes[-1].set_xlabel('Time Point', fontsize=FONT_SIZE)
    # axes[-1].tick_params(axis='both', labelsize=FONT_SIZE)
    # axes[-1].grid(True, alpha=0.3)
    # axes[-1].legend().remove()  # 去掉图例

    # 去掉总标题
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def visualize_imf_decomposition(
    decomposed_dir: str,
    similar_day_dir: str = None,
    dataset_name: str = None,
    methods: list = None,
    dates: list = None,
    output_dir: str = None,
    log_file: str = None
) -> None:
    """可视化IMF分解结果
    
    参数:
    - decomposed_dir: IMF分解结果目录（包含 {method}/{date}/ 子目录）
    - similar_day_dir: 相似日数据集目录（用于获取原始功率，可选）
    - dataset_name: 数据集名称（'WindPower' 或 'SolarPower'），用于识别目标列
    - methods: 要可视化的分解方法列表（如 ['emd', 'eemd', 'ceemdan', 'vmd']），None表示所有方法
    - dates: 要可视化的日期列表（如 ['2019-08-25']），None表示所有日期
    - output_dir: 可视化结果输出目录
    - log_file: 日志文件路径（可选）
    """
    print("=" * 60)
    print("IMF Decomposition Visualization")
    print("=" * 60)
    
    # 设置日志
    if log_file is None:
        log_path = os.path.join(output_dir, 'logs')
        ensure_dir(log_path)
        log_file = os.path.join(log_path, 'imf_visualization.log')
    logger = setup_logger(level='INFO', log_file=log_file)
    logger.info(f"日志已保存到: {log_file}")
    
    # 确定要处理的方法
    if methods is None:
        methods = ['emd', 'eemd', 'ceemdan', 'vmd']

    if output_dir is None:
        output_dir = decomposed_dir
    else:
        ensure_dir(output_dir)
    ensure_chinese_font()
    
    # 扫描所有方法目录
    for method in methods:
        method_dir = os.path.join(decomposed_dir, method)
        if not os.path.exists(method_dir):
            logger.warning(f"方法目录不存在: {method_dir}")
            continue
        
        # 扫描所有日期目录
        date_dirs = [d for d in os.listdir(method_dir) 
                    if os.path.isdir(os.path.join(method_dir, d))]
        
        if dates is not None:
            date_dirs = [d for d in date_dirs if d in dates]
        
        for date_str in date_dirs:
            date_dir = os.path.join(method_dir, date_str)
            imf_files = glob.glob(os.path.join(date_dir, f'{method}_IMFs_*.csv'))
            
            if not imf_files:
                logger.warning(f"未找到IMF文件: {date_dir}")
                continue
            
            imf_file = imf_files[0]  # 通常只有一个文件
            logger.info(f"处理: {method}/{date_str}")
            
            try:
                # 加载IMF数据
                imf_df = load_imf_data(imf_file)
                
                # 加载原始功率（如果提供相似日目录）
                original_power = None
                if similar_day_dir and dataset_name:
                    similar_day_pattern = os.path.join(similar_day_dir, f'{dataset_name}_similar_days_{date_str}.csv')
                    similar_day_files = glob.glob(similar_day_pattern)
                    if similar_day_files:
                        similar_day_file = similar_day_files[0]
                        df_orig = pd.read_csv(similar_day_file)
                        target_col = get_target_col(df_orig, dataset_name)
                        if target_col:
                            x = df_orig[target_col].to_numpy(dtype=float)
                            mask = np.isfinite(x)
                            original_power = np.where(mask, x, 0.0)
                            logger.info(f"已加载原始功率数据: {len(original_power)} 个点")
                
                # 创建输出目录
                vis_output_dir = os.path.join(output_dir, method, date_str)
                ensure_dir(vis_output_dir)
                
                # 绘制IMF分量图
                components_path = os.path.join(vis_output_dir, f'{method}_components_{date_str}.png')
                plot_imf_components(imf_df, date_str, method, components_path)
                logger.info(f"已保存IMF分量图: {components_path}")
                
                # 绘制重构对比图
                reconstruction_path = os.path.join(vis_output_dir, f'{method}_reconstruction_{date_str}.png')
                plot_reconstruction_comparison(imf_df, original_power, date_str, method, reconstruction_path)
                logger.info(f"已保存重构对比图: {reconstruction_path}")
                
                # 绘制汇总图
                summary_path = os.path.join(vis_output_dir, f'{method}_summary_{date_str}.png')
                plot_imf_summary(imf_df, date_str, method, summary_path)
                logger.info(f"已保存汇总图: {summary_path}")
                
            except Exception as e:
                logger.error(f"处理 {method}/{date_str} 失败: {e}")
                import traceback
                traceback.print_exc()
    
    logger.info('IMF分解结果可视化完成')
    print("\n[SUCCESS] IMF decomposition visualization completed!")


if __name__ == '__main__':
    try:
        # visualize_imf_decomposition(
        #     decomposed_dir="../data/step4/SolarPower",
        #     similar_day_dir="../data/step3/SolarPower",
        #     dataset_name="SolarPower",
        #     methods=['VMD', 'CEEMDAN', 'OPTIMIZE_VMD_CEEMDAN'],  # 值为 None 时所有方法
        #     dates=None,  # 所有日期
        #     output_dir="../data/step4/SolarPower",  # 可视化结果输出目录(与对应.csv文件存放同一位置)
        # )
        visualize_imf_decomposition(
            decomposed_dir="../data/step4/WindPower",
            similar_day_dir="../data/step3/WindPower",
            dataset_name="WindPower",
            methods=['VMD', 'CEEMDAN', 'OPTIMIZE_VMD_CEEMDAN'],  # 值为 None 时所有方法
            dates=None,  # 所有日期
            output_dir="../data/step4/WindPower",  # 可视化结果输出目录(与对应.csv文件存放同一位置)
        )
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
