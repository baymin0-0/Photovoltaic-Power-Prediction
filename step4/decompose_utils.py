# -*- coding: utf-8 -*-
"""
IMF分解公共工具模块

提供模态分解的公共函数，供风力发电和光伏发电分解脚本调用
"""
import os
import logging
import numpy as np
import pandas as pd
from PyEMD import EMD, CEEMDAN, EEMD
from optimizeDecompose.vmdpy import VMD
from optimizeDecompose.optimize_vmd_ceemdan import decompose_optimize_vmd_ceemdan
from typing import Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 筛选后的数据集文件路径（由step2相关性分析生成）
FILTERED_FILE_MAP = {
    'SolarPower': os.path.join(BASE_DIR, '..', 'data', 'step2', 'SolarPower', 'SOLETE_SolarPower_15min_Filtered.csv'),
    'WindPower': os.path.join(BASE_DIR, '..', 'data', 'step2', 'WindPower', 'SOLETE_WindPower_15min_Filtered.csv'),
}
_FILTERED_CACHE: Dict[str, pd.DataFrame] = {}


def ensure_dir(path: str) -> None:
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)


def setup_logger(level: str = 'INFO', log_file: Optional[str] = None, logger_name: str = 'imf_decompose') -> logging.Logger:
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


def get_target_col(df: pd.DataFrame, dataset_type: str) -> Optional[str]:
    """根据数据集类型识别目标功率列
    
    参数:
    - df: 数据DataFrame
    - dataset_type: 数据集类型，'WindPower' 或 'SolarPower'
    
    返回:
    - 目标列名，如果未找到则返回None
    """
    # 优先识别特定列名
    if dataset_type == 'WindPower':
        target_candidates = ['WindPower[kW]']
    elif dataset_type == 'SolarPower':
        target_candidates = ['SolarPower[kW]']
    else:
        target_candidates = ['WindPower[kW]', 'SolarPower[kW]']

    for c in target_candidates:
        if c in df.columns:
            return c

    # 尝试识别通用功率列名
    for c in df.columns:
        lc = c.lower()
        if 'power' in lc or lc in ('pac', 'pdc'):
            return c
    return None


def load_filtered_dataset(dataset_name: str) -> pd.DataFrame:
    """加载并缓存对应数据集的15分钟特征数据。
    
    参数:
    - dataset_name: 数据集名称，'WindPower' 或 'SolarPower'
    
    返回:
    - 包含15分钟数据的DataFrame
    """
    if dataset_name not in FILTERED_FILE_MAP:
        raise ValueError(f"未知数据集: {dataset_name}")
    if dataset_name not in _FILTERED_CACHE:
        path = FILTERED_FILE_MAP[dataset_name]
        if not os.path.exists(path):
            raise FileNotFoundError(f"未找到对应的15分钟数据文件: {path}")
        df = pd.read_csv(path)
        if 'timestamp' not in df.columns:
            raise ValueError(f"{path} 中缺少 timestamp 列")
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['_date_only'] = df['timestamp'].dt.date
        _FILTERED_CACHE[dataset_name] = df
    return _FILTERED_CACHE[dataset_name]


def decompose_emd(x: np.ndarray) -> Dict[str, np.ndarray]:
    """EMD分解
    
    参数:
    - x: 输入信号序列
    
    返回:
    - 包含 'IMFs' 和 'RES' 的字典
    """
    emd = EMD()
    imfs = emd.emd(x)
    # 残差为原始信号减去所有IMFs
    res = x - imfs.sum(axis=0) if imfs.size > 0 else x.copy()
    return {'IMFs': imfs, 'RES': res}


def decompose_eemd(x: np.ndarray, trials: int = 100, noise_width: float = 0.2) -> Dict[str, np.ndarray]:
    """EEMD分解
    
    参数:
    - x: 输入信号序列
    - trials: 集成试验次数
    - noise_width: 噪声宽度
    
    返回:
    - 包含 'IMFs' 和 'RES' 的字典
    """
    eemd = EEMD(trials=trials, noise_width=noise_width)
    imfs = eemd.eemd(x)
    res = x - imfs.sum(axis=0) if imfs.size > 0 else x.copy()
    return {'IMFs': imfs, 'RES': res}


def decompose_ceemdan(x: np.ndarray, trials: int = 100, noise_width: float = 0.2) -> Dict[str, np.ndarray]:
    """CEEMDAN分解
    
    参数:
    - x: 输入信号序列
    - trials: 集成试验次数
    - noise_width: 噪声宽度
    
    返回:
    - 包含 'IMFs' 和 'RES' 的字典
    """
    ce = CEEMDAN(trials=trials, noise_width=noise_width)
    imfs = ce.ceemdan(x)
    res = x - imfs.sum(axis=0) if imfs.size > 0 else x.copy()
    return {'IMFs': imfs, 'RES': res}


def decompose_vmd(x: np.ndarray, K: int = 6, alpha: float = 2000, tau: float = 0.0,
                  DC: int = 0, init: int = 1, tol: float = 1e-7) -> Dict[str, np.ndarray]:
    """VMD分解
    
    参数:
    - x: 输入信号序列
    - K: 模态数
    - alpha: 数据保真度平衡参数
    - tau: 噪声容忍度
    - DC: 是否包含DC分量
    - init: 初始化方法
    - tol: 收敛容差
    
    返回:
    - 包含 'IMFs' 和 'RES' 的字典
    """
    # VMD 返回 (u, u_hat, omega)
    u, _, _ = VMD(x, alpha, tau, K, DC, init, tol)
    # 输出为 (K, N)
    imfs = u
    res = x - imfs.sum(axis=0) if imfs.size > 0 else x.copy()
    return {'IMFs': imfs, 'RES': res}


def save_imfs(output_dir: str, method: str, date_str: str,
              imf_pack: Dict[str, np.ndarray]) -> str:
    """保存IMF分解结果到CSV文件
    
    参数:
    - output_dir: 输出目录
    - method: 分解方法名称
    - date_str: 日期字符串
    - imf_pack: 包含 'IMFs' 和 'RES' 的字典
    
    返回:
    - 输出文件路径
    """
    ensure_dir(output_dir)
    imfs = imf_pack['IMFs']  # shape: (M, N)
    res = imf_pack['RES']  # shape: (N,)
    data = {}
    for i in range(imfs.shape[0]):
        data[f'IMF{i + 1}'] = imfs[i]
    data['RES'] = res
    out_df = pd.DataFrame(data)
    out_path = os.path.join(output_dir, f'{method}_IMFs_{date_str}.csv')
    out_df.to_csv(out_path, index=False, encoding='utf-8-sig')
    return out_path


def save_optimized_imfs(output_dir: str, method: str, date_str: str,
                        imf_pack: Dict[str, np.ndarray]) -> str:
    """保存优化VMD+CEEMDAN分解结果到CSV文件（动态数量的IMF分量）

    参数:
    - output_dir: 输出目录
    - method: 分解方法名称
    - date_str: 日期字符串
    - imf_pack: 包含 'IMF1', 'IMF2', ..., 'IMFn', 'RES' 的字典

    返回:
    - 输出文件路径
    """
    ensure_dir(output_dir)
    data = {}

    # 提取所有IMF分量（动态数量）
    imf_keys = [k for k in imf_pack.keys() if k.startswith('IMF') and k != 'IMFs']
    imf_keys.sort()  # 确保IMF1, IMF2, ...的顺序

    for key in imf_keys:
        data[key] = imf_pack[key]

    # 添加残差
    if 'RES' in imf_pack:
        data['RES'] = imf_pack['RES']

    out_df = pd.DataFrame(data)
    out_path = os.path.join(output_dir, f'{method}_IMFs_{date_str}.csv')
    out_df.to_csv(out_path, index=False, encoding='utf-8-sig')
    return out_path


def process_file(csv_path: str, dataset_name: str, methods: List[str],
                 logger: logging.Logger, output_dir: str,
                 filtered_data_path: Optional[str] = None) -> None:
    """处理单个相似日数据集文件，执行IMF分解
    
    参数:
    - csv_path: 相似日数据集CSV文件路径
    - dataset_name: 数据集名称（'WindPower' 或 'SolarPower'）
    - methods: 要执行的分解方法列表
    - logger: 日志记录器
    - output_dir: 输出目录（默认：'decomposed'）
    - filtered_data_path: 15分钟特征数据文件路径（可选，用于提取特征数据）
    """
    df = pd.read_csv(csv_path)
    target_col = get_target_col(df, dataset_name)
    if not target_col:
        logger.warning(f"跳过：未找到目标功率列 -> {csv_path}")
        return

    # 统一去除缺失
    x = df[target_col].to_numpy(dtype=float)
    mask = np.isfinite(x)
    if mask.sum() < len(x):
        logger.info(f"{os.path.basename(csv_path)}: 目标列存在缺失，已剔除 {len(x) - mask.sum()} 个样本（以零替代）")
        x = np.where(mask, x, 0.0)

    # 解析日期
    base = os.path.basename(csv_path)
    # 约定文件名格式：<dataset>_similar_days_YYYY-MM-DD.csv
    if '_similar_days_' in base:
        _, date_str = base.split('_similar_days_')
        date_str = date_str.replace('.csv', '')
    else:
        date_str = 'unknown'

    logger.info(f"处理 {base} | 目标列: {target_col} | 长度: {len(x)} | 方法: {methods}")

    # --- 输出相似日期的特征数据 ---
    unique_dates: set = set()
    if 'date' in df.columns:
        unique_dates = {pd.to_datetime(d).date() for d in df['date']}
    if not unique_dates:
        if 'timestamp' in df.columns:
            unique_dates = {ts.date() for ts in pd.to_datetime(df['timestamp'])}

    if unique_dates:
        try:
            if filtered_data_path and os.path.exists(filtered_data_path):
                filtered_df = pd.read_csv(filtered_data_path)
                filtered_df['timestamp'] = pd.to_datetime(filtered_df['timestamp'])
                filtered_df['_date_only'] = filtered_df['timestamp'].dt.date
            else:
                filtered_df = load_filtered_dataset(dataset_name)

            subset = filtered_df[filtered_df['_date_only'].isin(unique_dates)].copy()
            if subset.empty:
                logger.warning(f"{base}: 在15分钟数据中未找到对应的特征记录")
            else:
                subset = subset.sort_values('timestamp')
                # 移除临时列和目标列
                cols_to_drop = []
                if '_date_only' in subset.columns:
                    cols_to_drop.append('_date_only')
                # 去除目标列（避免数据泄露）
                target_col_in_subset = get_target_col(subset, dataset_name)
                if target_col_in_subset and target_col_in_subset in subset.columns:
                    cols_to_drop.append(target_col_in_subset)
                if cols_to_drop:
                    subset = subset.drop(columns=cols_to_drop)
                features_dir = os.path.join(output_dir, 'features', date_str)
                ensure_dir(features_dir)
                features_path = os.path.join(
                    features_dir, f'features_{date_str}.csv'
                )
                subset.to_csv(features_path, index=False, encoding='utf-8-sig')
                logger.info(f"保存特征数据集: {features_path} (记录数: {len(subset)}, 列数: {len(subset.columns)})")
        except Exception as exc:
            logger.error(f"{base}: 提取特征数据失败 -> {exc}")
    else:
        logger.warning(f"{base}: 未能解析出相似日期集合，跳过特征数据输出")

    # 执行分解
    for m in methods:
        m_lower = m.lower()
        try:
            if m_lower == 'emd':
                pack = decompose_emd(x)
                out_dir = os.path.join(output_dir, m_lower, date_str)
                out_path = save_imfs(out_dir, m_lower, date_str, pack)
                logger.info(f"保存 {m.upper()} IMF: {out_path}")
            elif m_lower == 'eemd':
                pack = decompose_eemd(x)
                out_dir = os.path.join(output_dir, m_lower, date_str)
                out_path = save_imfs(out_dir, m_lower, date_str, pack)
                logger.info(f"保存 {m.upper()} IMF: {out_path}")
            elif m_lower == 'ceemdan':
                pack = decompose_ceemdan(x)
                out_dir = os.path.join(output_dir, m_lower, date_str)
                out_path = save_imfs(out_dir, m_lower, date_str, pack)
                logger.info(f"保存 {m.upper()} IMF: {out_path}")
            elif m_lower == 'vmd':
                pack = decompose_vmd(x)
                out_dir = os.path.join(output_dir, m_lower, date_str)
                out_path = save_imfs(out_dir, m_lower, date_str, pack)
                logger.info(f"保存 {m.upper()} IMF: {out_path}")
            elif m_lower == 'optimize_vmd_ceemdan':
                # 优化VMD+CEEMDAN混合分解（输出多个分量：IMF1、IMF2、...IMFn、残差）
                pack = decompose_optimize_vmd_ceemdan(x)
                out_dir = os.path.join(output_dir, m_lower, date_str)
                out_path = save_optimized_imfs(out_dir, m_lower, date_str, pack)
                logger.info(f"保存 {m.upper()} IMF: {out_path}")
                logger.info(f"VMD优化参数: K={pack['optimize_params']['K']}, "
                            f"alpha={pack['optimize_params']['alpha']:.2f}")
            else:
                logger.warning(f"未知方法，已跳过: {m}")
                continue
        except Exception as e:
            logger.error(f"{m} 分解失败: {e}")
