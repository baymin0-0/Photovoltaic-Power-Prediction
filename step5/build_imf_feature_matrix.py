#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据 step4 中的 IMF 分解结果与原始特征，自动为每个 IMF 子序列和 RES 残差项搭配关键特征，
并输出结构化的特征矩阵到 data/step5/{dataset_name}/{method}/{date_str} 目录。

设计思路：
- 输入目录：data/step4/{dataset_name}/
  - features/{date_str}/features_{date_str}.csv      原始特征（已去除目标列）
  - {method}/{date_str}/{method}_IMFs_{date_str}.csv IMF 分解结果（包含 IMF1, IMF2, ..., RES）
- 输出目录：data/step5/{dataset_name}/{method}/{date_str}/
  - IMF{i}_features_{date_str}.csv   每个 IMF 搭配其最相关的若干个特征形成的特征矩阵
  - RES_features_{date_str}.csv       RES 残差项搭配其最相关的若干个特征形成的特征矩阵

相关性算法：
- 默认使用 Spearman 相关系数（对非线性单调关系更稳健），也支持 Pearson。
- 对每个 IMF_k 和 RES，分别与所有候选特征列计算相关系数，选取绝对相关系数大于等于阈值的特征。
- 如果没有特征满足阈值条件，则使用所有可用特征（确保每个分量都有特征可用）。
- 基于相关性阈值而非固定数量选择特征，可以根据数据特征动态调整特征数量。
- RES 残差项包含长期趋势和极低频分量，对完整重构功率和长期预测有重要价值。
"""
import os
import traceback
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy.stats import spearmanr, pearsonr
import logging


def setup_logger(level: str = 'INFO', log_file: Optional[str] = None, logger_name: str = 'imf_feature_matrix') -> logging.Logger:
    """初始化日志器（控制台+可选文件）。

    参数:
    - level: 日志级别
    - log_file: 日志文件路径，如果为None则只输出到控制台
    - logger_name: 日志器名称，用于区分不同的日志器
    """
    logger = logging.getLogger(logger_name)
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if log_file:
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def ensure_dir(path: str) -> None:
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)


def list_available_dates(base_dir: str, method: str) -> List[str]:
    """列出给定方法下已有 IMF 结果的所有日期字符串。"""
    method_dir = os.path.join(base_dir, method)
    if not os.path.isdir(method_dir):
        return []
    dates = []
    for name in os.listdir(method_dir):
        path = os.path.join(method_dir, name)
        if os.path.isdir(path):
            dates.append(name)
    dates.sort()
    return dates


def load_imf_file(imf_dir: str, method: str, date_str: str) -> pd.DataFrame:
    """加载 IMF 结果 CSV 文件。"""
    filename = f"{method}_IMFs_{date_str}.csv"
    path = os.path.join(imf_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到 IMF 文件: {path}")
    df_imf = pd.read_csv(path)
    return df_imf


def load_feature_file(feature_dir: str, date_str: str) -> pd.DataFrame:
    """加载对应日期的特征 CSV 文件。"""
    filename = f"features_{date_str}.csv"
    path = os.path.join(feature_dir, date_str, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到特征文件: {path}")
    df_feat = pd.read_csv(path)
    return df_feat


def compute_correlations(
        imf_series: np.ndarray,
        feature_df: pd.DataFrame,
        corr_method: str = "spearman",
        exclude_cols: Tuple[str, ...] = ("timestamp",),
) -> Dict[str, float]:
    """计算单个 IMF 与所有特征列之间的相关系数。

    返回: {feature_name: correlation}
    """
    results: Dict[str, float] = {}
    # 对齐长度
    n = len(imf_series)
    if n == 0:
        return results

    for col in feature_df.columns:
        if col in exclude_cols:
            continue
        x = feature_df[col].to_numpy(dtype=float)
        if len(x) != n:
            # 长度不一致时跳过
            continue
        # 处理缺失
        mask = np.isfinite(imf_series) & np.isfinite(x)
        if mask.sum() < 3:
            continue
        x_valid = x[mask]
        y_valid = imf_series[mask]

        try:
            if corr_method.lower() == "pearson":
                corr, _ = pearsonr(y_valid, x_valid)
            else:
                corr, _ = spearmanr(y_valid, x_valid)
            if np.isfinite(corr):
                results[col] = float(corr)
        except Exception:
            # 某些退化情况（常数列等）可能导致异常，直接跳过
            continue
    return results


def select_features_by_threshold(
        corr_map: Dict[str, float],
        correlation_threshold: float = 0.15,
) -> List[Tuple[str, float]]:
    """根据相关性阈值选出相关系数绝对值大于等于阈值的特征。

    如果没有特征满足阈值条件，则返回所有特征（按相关性从高到低排序）。
    """
    # 按绝对相关系数从大到小排序
    items = sorted(corr_map.items(), key=lambda kv: abs(kv[1]), reverse=True)
    # 筛选出绝对相关系数大于等于阈值的特征
    selected_items = [(name, corr) for name, corr in items if abs(corr) >= correlation_threshold]

    # 如果没有满足阈值的特征，返回所有特征
    if not selected_items and items:
        selected_items = items

    return selected_items


def build_feature_matrix_for_imf(
        imf_name: str,
        imf_values: np.ndarray,
        feature_df: pd.DataFrame,
        corr_method: str = "spearman",
        correlation_threshold: float = 0.15,
) -> Tuple[pd.DataFrame, List[Tuple[str, float]]]:
    """为单个 IMF 或 RES 分量构建特征矩阵。

    参数:
    - imf_name: 分量名称（如 'IMF1', 'IMF2', 'RES'）
    - imf_values: 分量数值序列
    - feature_df: 特征数据DataFrame
    - corr_method: 相关性计算方法（'spearman' 或 'pearson'）
    - correlation_threshold: 相关性阈值，选取绝对相关系数大于等于此阈值的特征

    输出 DataFrame 列结构示例：
    - timestamp
    - IMF1 (或 RES)
    - selected_feature_1
    - selected_feature_2
    - ...
    """
    corr_map = compute_correlations(imf_values, feature_df, corr_method=corr_method)
    selected_features = select_features_by_threshold(corr_map, correlation_threshold=correlation_threshold)
    if not selected_features:
        # 如果没有有效特征，至少返回 IMF 自身（不含任何额外特征）
        df_out = pd.DataFrame(
            {
                "timestamp": feature_df.get("timestamp", pd.Series(index=range(len(imf_values)))),
                imf_name: imf_values,
            }
        )
        return df_out, []

    selected_cols = [name for name, _ in selected_features]
    cols = []
    if "timestamp" in feature_df.columns:
        cols.append("timestamp")
    cols.append(imf_name)
    cols.extend(selected_cols)

    df_out = pd.DataFrame(index=range(len(imf_values)))
    if "timestamp" in feature_df.columns:
        df_out["timestamp"] = feature_df["timestamp"].values
    df_out[imf_name] = imf_values
    for col in selected_cols:
        df_out[col] = feature_df[col].values

    return df_out[cols], selected_features


def process_single_date(
        input_dir: str,
        output_dir: str,
        dataset_name: str,
        method: str,
        date_str: str,
        corr_method: str = "spearman",
        correlation_threshold: float = 0.15,
        logger=None,
) -> int:
    """处理单个 (dataset, method, date_str) 的 IMF+RES+特征组合，输出 step5 特征矩阵。

    为每个 IMF 分量和 RES 残差项分别构建特征矩阵，基于相关性阈值选择特征。

    参数:
    - logger: 日志记录器，如果为None则使用print输出

    返回:
    - 成功生成的特征矩阵文件数量
    """
    input_path = os.path.join(input_dir, dataset_name)
    output_path = os.path.join(output_dir, dataset_name, method, date_str)

    imf_dir = os.path.join(input_path, method, date_str)
    feature_dir = os.path.join(input_path, "features")

    if logger:
        logger.info(f"[处理日期] {date_str}")
        logger.info(f"加载 IMF 文件: {os.path.join(imf_dir, f'{method}_IMFs_{date_str}.csv')}")
    else:
        print(f"  [处理日期] {date_str}")
        print(f"    - 加载 IMF 文件: {os.path.join(imf_dir, f'{method}_IMFs_{date_str}.csv')}")
    df_imf = load_imf_file(imf_dir, method, date_str)
    if logger:
        logger.info(f"加载特征文件: {os.path.join(feature_dir, date_str, f'features_{date_str}.csv')}")
    else:
        print(f"    - 加载特征文件: {os.path.join(feature_dir, date_str, f'features_{date_str}.csv')}")
    df_feat = load_feature_file(feature_dir, date_str)

    # 处理所有 IMF 列和 RES 列
    imf_cols = [c for c in df_imf.columns if c.upper().startswith("IMF")]
    res_cols = [c for c in df_imf.columns if c.upper() == "RES"]

    # 合并所有需要处理的列
    all_components = imf_cols + res_cols
    if not all_components:
        raise ValueError(f"{imf_dir} 中未找到 IMF 或 RES 列")

    if logger:
        logger.info(f"找到 {len(imf_cols)} 个 IMF 分量, {len(res_cols)} 个 RES 残差项")
        logger.info(f"特征候选列数: {len(df_feat.columns) - (1 if 'timestamp' in df_feat.columns else 0)}")
    else:
        print(f"    - 找到 {len(imf_cols)} 个 IMF 分量, {len(res_cols)} 个 RES 残差项")
        print(f"    - 特征候选列数: {len(df_feat.columns) - (1 if 'timestamp' in df_feat.columns else 0)}")

    ensure_dir(output_path)

    success_count = 0
    for component_col in all_components:
        component_values = df_imf[component_col].to_numpy(dtype=float)
        matrix_df, selected_feats = build_feature_matrix_for_imf(
            imf_name=component_col,
            imf_values=component_values,
            feature_df=df_feat,
            corr_method=corr_method,
            correlation_threshold=correlation_threshold,
        )
        out_name = f"{component_col}_features_{date_str}.csv"
        out_path = os.path.join(output_path, out_name)
        matrix_df.to_csv(out_path, index=False, encoding="utf-8-sig")

        # 打印特征选择结果
        if selected_feats:
            selected_feat_names = [name for name, _ in selected_feats]
            selected_feat_corrs = [f"{corr:.4f}" for _, corr in selected_feats]
            # 检查是否使用了所有特征（当没有满足阈值的特征时）
            all_features_count = len([col for col in df_feat.columns if col not in ("timestamp",)])
            if len(selected_feat_names) == all_features_count:
                msg = f"[{component_col}] 阈值筛选无效(零个或全部特征时)，统一默认使用所有 {len(selected_feat_names)} 个特征: {', '.join(selected_feat_names)}"
            else:
                msg = f"[{component_col}] 已选择 {len(selected_feat_names)} 个相关特征 (阈值>={correlation_threshold}): {', '.join(selected_feat_names)}"
            if logger:
                logger.info(msg)
                logger.info(f"相关系数: {', '.join(selected_feat_corrs)}")
            else:
                print(f"    - {msg}")
                print(f"      相关系数: {', '.join(selected_feat_corrs)}")
        else:
            msg = f"[{component_col}] 警告: 未找到有效特征，仅保存分量自身"
            if logger:
                logger.warning(msg)
            else:
                print(f"    - {msg}")

        msg = f"保存文件: {out_path} (形状: {matrix_df.shape})"
        if logger:
            logger.info(msg)
        else:
            print(f"      {msg}")
        success_count += 1

    return success_count


def process_dataset(
        input_dir: str,
        output_dir: str,
        dataset_name: str,
        methods: List[str] = None,
        corr_method: str = "spearman",
        correlation_threshold: float = 0.15,
        log_file: str = None,
) -> Dict[str, int]:
    """对指定数据集（WindPower 或 SolarPower）批量构建 IMF 特征矩阵。

    基于相关性阈值选择特征，而不是固定数量。

    参数:
    - log_file: 日志文件路径，如果为None则自动在输出目录创建

    返回:
    - 统计字典，包含每个方法处理的日期数和文件数
    """
    if methods is None:
        methods = ["emd", "eemd", "ceemdan", "vmd"]

    lower_array = []
    for m in methods:
        m_lower = m.lower()
        lower_array.append(m_lower)
    methods = lower_array

    base_step4 = os.path.join(input_dir, dataset_name)
    if not os.path.isdir(base_step4):
        raise FileNotFoundError(f"未找到 step4 目录: {base_step4}")

    # 使用唯一的logger名称避免冲突
    logger_name = f'{dataset_name.lower()}_imf_feature_matrix_{'_'.join(methods)}'

    # 设置日志
    if log_file is None:
        log_path = os.path.join(output_dir, dataset_name, 'logs')
        ensure_dir(log_path)
        log_file = os.path.join(log_path, f'{logger_name}.log')

    logger = setup_logger(level='INFO', log_file=log_file, logger_name=logger_name)
    logger.info(f"开始处理数据集: {dataset_name}")
    logger.info(f"输入目录: {input_dir}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"分解方法: {', '.join(methods)}")
    logger.info(f"相关性方法: {corr_method}")
    logger.info(f"相关性阈值: {correlation_threshold} (选取绝对相关系数 >= {correlation_threshold} 的特征)")
    logger.info(f"日志文件: {log_file}")

    print(f"\n{'=' * 70}")
    print(f"开始处理数据集: {dataset_name}")
    print(f"输出目录: {output_dir}")
    print(f"日志文件: {log_file}")
    print(f"{'=' * 70}\n")

    stats = {}
    total_files = 0
    total_dates = 0

    for method in methods:
        print(f"\n[方法] {method.upper()}")
        dates = list_available_dates(base_step4, method)
        if not dates:
            print(f"  - 未找到可用日期，跳过")
            stats[method] = {"dates": 0, "files": 0}
            continue

        print(f"  - 找到 {len(dates)} 个日期: {', '.join(dates)}")
        method_files = 0

        for date_str in dates:
            try:
                file_count = process_single_date(
                    input_dir=input_dir,
                    output_dir=output_dir,
                    dataset_name=dataset_name,
                    method=method,
                    date_str=date_str,
                    corr_method=corr_method,
                    correlation_threshold=correlation_threshold,
                    logger=logger,
                )
                method_files += file_count
            except Exception as e:
                error_msg = f"处理日期 {date_str} 失败: {e}"
                if logger:
                    logger.error(error_msg)
                else:
                    print(f"  - [错误] {error_msg}")
                continue

        stats[method] = {"dates": len(dates), "files": method_files}
        total_files += method_files
        total_dates += len(dates)
        msg = f"{method.upper()}: 处理 {len(dates)} 个日期，生成 {method_files} 个特征矩阵文件"
        if logger:
            logger.info(msg)
        print(f"  - [完成] {msg}")

    if logger:
        logger.info(f"数据集 {dataset_name} 处理完成")
        logger.info(f"总计: {total_dates} 个日期, {total_files} 个特征矩阵文件")

    print(f"\n{'=' * 70}")
    print(f"数据集 {dataset_name} 处理完成")
    print(f"总计: {total_dates} 个日期, {total_files} 个特征矩阵文件")
    print(f"{'=' * 70}\n")

    return stats


def main():
    """示例入口：对风电和光伏数据集分别构建 IMF 特征矩阵。"""
    print("\n" + "=" * 70)
    print("IMF 特征矩阵构建工具")
    print("=" * 70)

    # 获取项目根目录的绝对路径
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    all_stats = {}
    for ds in ["SolarPower", "WindPower"]:
        try:
            stats = process_dataset(
                input_dir=os.path.join(project_root, "data", "step4"),
                output_dir=os.path.join(project_root, "data", "step5"),
                dataset_name=ds,
                methods=['VMD', 'CEEMDAN', 'OPTIMIZE_VMD_CEEMDAN'],  # emd eemd vmd ceemdan optimize_vmd_ceemdan
                corr_method="spearman",
                correlation_threshold=0.15,
                log_file=None  # 自动设置日志文件
            )
            all_stats[ds] = stats
        except Exception as e:
            print(f"\n[严重错误] 处理数据集 {ds} 时发生异常: {e}")
            traceback.print_exc()
            continue

    # 打印最终统计
    print("\n" + "=" * 70)
    print("全部处理完成 - 最终统计")
    print("=" * 70)
    for ds, stats in all_stats.items():
        print(f"\n{ds}:")
        total_dates = sum(s["dates"] for s in stats.values())
        total_files = sum(s["files"] for s in stats.values())
        print(f"  总日期数: {total_dates}")
        print(f"  总文件数: {total_files}")
        for method, method_stats in stats.items():
            print(f"    {method.upper()}: {method_stats['dates']} 个日期, {method_stats['files']} 个文件")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
