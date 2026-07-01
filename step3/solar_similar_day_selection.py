# -*- coding: utf-8 -*-
"""
光伏发电数据集相似日选择模块

基于综合距离相似法（GRA-DTW-欧式-夹角余弦-Spearman-马氏加权组合）为光伏发电数据集选择相似日
"""
import os
import pandas as pd
from similar_day_utils import (
    setup_logger,
    analyze_dataset,
    load_top_features_from_correlation
)


def main(
        dataset_path: str,
        correlation_csv: str,
        output_dir: str,
        n_similar: int = 30,
        n_target_days: int = 8,
        feature_threshold: float = 0.5,
        weights: list = None,
        rho: float = 0.5,
        downsample_to: int = 500,
        window_ratio: float = 0.1,
        cov_matrix=None,
) -> None:
    """
    主函数：光伏发电数据集相似日选择流程

    参数:
    - dataset_path: 输入数据集路径（筛选后的光伏发电数据集）
    - correlation_csv: 相关性分析结果CSV文件路径
    - output_dir: 输出目录
    - n_similar: 每个目标日选择的相似日数量
    - n_target_days: 目标日期数量（从数据集末尾选择）
    - feature_threshold: 特征选择阈值（|Correlation| >= threshold）
    - weights: 综合相似度权重 [欧氏, 灰关, 余弦, DTW, Spearman, 马氏]，默认等权
    - rho: 灰色关联度分辨系数
    - downsample_to: DTW序列下采样长度（>0启用）
    - window_ratio: DTW的Sakoe-Chiba带宽比例(0~1]
    - cov_matrix: 马氏距离使用的协方差矩阵（可选）
    """
    print("=" * 60)
    print("Solar Power Dataset - Comprehensive Distance Similar-Day Selection")
    print("=" * 60)

    # 设置日志
    log_path = os.path.join(output_dir, 'logs')
    os.makedirs(log_path, exist_ok=True)
    log_file = os.path.join(log_path, f"solar_similar_day_selection_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.log")
    logger = setup_logger(level='INFO', log_file=log_file)
    logger.info(f"日志已保存到: {log_file}")

    # 读取数据集以获取可用列
    solar_df_cols = pd.read_csv(dataset_path, nrows=1).columns.tolist()
    logger.info(f"Solar 可用列: {len(solar_df_cols)}")

    # 从相关性结果中选取高贡献特征
    solar_features_auto = load_top_features_from_correlation(
        correlation_csv, feature_threshold, solar_df_cols
    )

    # 若读取失败或为空，回退到默认集合
    if not solar_features_auto:
        solar_features_auto = [
            'Pdc', 'Pac', 'POA Irr[kW1m2]', 'MeanPrevH', 'GHI[kW1m2]',
            'TempCell', 'TempModule', 'Elevation[deg]', 'HUMIDITY[%]', 'StdPrevH',
            'TEMPERATURE[degC]', 'WIND_DIR[deg]', 'WIND_SPEED[m1s]', 'Azimuth[deg]'
        ]
        solar_features_auto = [f for f in solar_features_auto if f in solar_df_cols]
        logger.warning(f"Solar 特征回退到默认集合: {solar_features_auto}")

    logger.info(f"Solar 选中特征({len(solar_features_auto)}): {solar_features_auto}")

    # 设置默认权重（6个分量）
    # 权重分配：DTW(0.20) + 灰色关联度(0.20) + 马氏距离(0.20) + Spearman(0.15) + 欧氏(0.15) + 余弦(0.10)
    # 理由：时序度量（DTW、灰色关联度）和协方差结构（马氏距离）对时间序列相似日选择更重要
    if weights is None:
        weights = [0.15, 0.20, 0.10, 0.20, 0.15, 0.20]

    # 执行相似日分析
    solar_summary = analyze_dataset(
        file_path=dataset_path,
        dataset_name='SolarPower',
        target_col='SolarPower[kW]',
        feature_cols=solar_features_auto,
        output_root=output_dir,
        n_similar=n_similar,
        n_target_days=n_target_days,
        weights=weights,
        rho=rho,
        downsample_to=downsample_to,
        window_ratio=window_ratio,
        cov_matrix=cov_matrix,
        logger=logger,
    )

    logger.info(f"Solar 汇总记录: {len(solar_summary)}")
    logger.info("[SUCCESS] Solar power similar-day selection completed.")


if __name__ == '__main__':
    try:
        # 设置参数
        main(
            dataset_path="../data/step2/SolarPower/SOLETE_SolarPower_15min_Filtered.csv",
            correlation_csv="../data/step2/SolarPower/SolarPower_15min_correlation_results.csv",
            output_dir="../data/step3/SolarPower",
            n_similar=30,
            n_target_days=7,
            feature_threshold=0.25,
            weights=[0.15, 0.20, 0.10, 0.20, 0.15, 0.20],  # [欧氏, 灰关, 余弦, DTW, Spearman, 马氏]
            rho=0.5,
            downsample_to=500,
            window_ratio=0.1,
        )
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        import traceback

        traceback.print_exc()
