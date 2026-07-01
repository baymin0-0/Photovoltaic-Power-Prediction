# -*- coding: utf-8 -*-
"""
相似日选择公共工具模块

提供综合距离相似日选择的公共函数和类，供风力发电和光伏发电分析脚本调用
"""
import os
import time
import logging
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
from dtaidistance import dtw
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from dataclasses import dataclass
import matplotlib.font_manager as fm
from typing import Dict, List, Optional, Tuple, Set

warnings.filterwarnings("ignore")

# Matplotlib 中文字体设置（防止中文乱码）
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")


def setup_logger(level: str = 'INFO', log_file: Optional[str] = None) -> logging.Logger:
    """初始化日志器（控制台+可选文件）。"""
    logger = logging.getLogger('similar_day_selection')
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


@dataclass
class SimilarDayResult:
    """相似日匹配结果的数据结构。
    - target_date: 目标日期
    - similar_date: 匹配到的历史相似日期
    - comprehensive_similarity: 归一化/选择后的综合相似度（越大越相似，范围0-1）
    - euclidean_similarity/grey_similarity/cosine_similarity/dtw_similarity/spearman_similarity/mahalanobis_similarity: 各分量相似度（范围0-1）
    """
    target_date: pd.Timestamp
    similar_date: pd.Timestamp
    comprehensive_similarity: float
    euclidean_similarity: float
    grey_similarity: float
    cosine_similarity: float
    dtw_similarity: float
    spearman_similarity: float
    mahalanobis_similarity: float


class ComprehensiveSimilarityCalculator:
    """综合相似度计算器

    按序列逐点拼接为长向量后，计算六个相似度分量（所有值范围0-1，越大越相似）：
    - 欧氏相似度（幅值接近）：将欧氏距离转换为相似度，使用 exp(-distance/scale)
    - 灰色关联度（趋势接近）：本身就是相似度(0-1，越大越相似)
    - 余弦相似度（形状方向接近）：归一化到0-1范围，越大越相似
    - DTW相似度（动态时间规整）：将DTW距离转换为相似度，使用 exp(-distance/scale)
    - Spearman相似度（秩相关性）：将Spearman相关系数归一化到0-1范围，对异常值更鲁棒，能捕捉非线性单调关系
    - 马氏相似度（协方差结构）：考虑变量间协方差的距离度量，使用 exp(-distance/scale)

    再对六项做（同一目标下的候选集）归一加权组合得到综合相似度。
    """

    def __init__(self, weights: Optional[List[float]] = None, rho: float = 0.5,
                 downsample_to: int = 0, window_ratio: float = 0.0,
                 cov_matrix: Optional[np.ndarray] = None):
        # weights: [欧氏, 灰关, 余弦, DTW, Spearman, 马氏]；rho: 灰关分辨系数
        # downsample_to: >0 时将序列等距下采样至此长度（提高DTW效率）；
        # window_ratio: (0~1]，Sakoe-Chiba窗口占比（限制|i-j|<=w）。0表示不限制。
        # cov_matrix: 马氏距离使用的协方差矩阵（可选，如果为None则使用简化计算）
        # 默认权重分配理由（6个分量）：
        # - DTW (0.20): 时序对齐最重要，能捕捉时间错位的相似性
        # - 灰色关联度 (0.20): 趋势相似性对时间序列很重要
        # - 马氏距离 (0.20): 考虑协方差结构的距离度量，对多维相关性更准确
        # - Spearman (0.15): 对异常值鲁棒，能捕捉非线性单调关系
        # - 欧氏 (0.15): 基础幅值度量，但不如时序度量重要
        # - 余弦 (0.10): 形状方向度量，有一定重要性但相对较低
        self.cov_matrix = cov_matrix
        self.weights = weights or [0.15, 0.20, 0.10, 0.20, 0.15, 0.20]  # 默认权重（6个分量）
        self.rho = rho
        self.downsample_to = max(0, int(downsample_to))
        self.window_ratio = max(0.0, min(1.0, float(window_ratio)))

    @staticmethod
    def _normalize(series: np.ndarray) -> np.ndarray:
        # 0-1 标准化，常用于灰色关联度预处理；常见极端安全保护
        min_val, max_val = np.min(series), np.max(series)
        if max_val - min_val == 0:
            return np.zeros_like(series)
        return (series - min_val) / (max_val - min_val)

    @staticmethod
    def _euclidean(x: np.ndarray, y: np.ndarray) -> float:
        # 欧氏距离：幅值接近度
        if len(x) == 0 or len(y) == 0 or len(x) != len(y):
            return float('inf')  # 长度不一致或为空，返回无穷大
        return float(np.sqrt(np.sum((x - y) ** 2)))

    def _grey_relation(self, x: np.ndarray, y: np.ndarray) -> float:
        # 灰色关联度：越接近1表示越相似；返回平均关联系数
        if len(x) == 0 or len(y) == 0 or len(x) != len(y):
            return 0.0  # 长度不一致或为空，返回0（不相似）
        x_norm, y_norm = self._normalize(x), self._normalize(y)
        delta = np.abs(x_norm - y_norm)
        min_delta, max_delta = np.min(delta), np.max(delta)
        if max_delta == 0:
            return 1.0  # 完全一致
        coeff = (min_delta + self.rho * max_delta) / (delta + self.rho * max_delta)
        return float(np.mean(coeff))

    @staticmethod
    def _cosine(x: np.ndarray, y: np.ndarray) -> float:
        # 余弦相似度：越接近1表示越相似（只看方向/形状）
        if len(x) == 0 or len(y) == 0 or len(x) != len(y):
            return 0.0  # 长度不一致或为空，返回0（不相似）
        norm_x, norm_y = np.linalg.norm(x), np.linalg.norm(y)
        if norm_x == 0 or norm_y == 0:
            return 0.0  # 零向量，返回0
        return float(np.dot(x, y) / (norm_x * norm_y))

    @staticmethod
    def _mahalanobis_distance(x: np.ndarray, y: np.ndarray, cov_matrix: Optional[np.ndarray] = None) -> float:
        """
        计算马氏距离（Mahalanobis distance）

        马氏距离考虑了变量之间的协方差结构，能够更好地处理：
        - 变量间的相关性
        - 不同变量的尺度差异
        - 多维空间中的真实距离度量

        注意：对于展平后的时间序列向量，我们假设数据按时间点组织，
        每个时间点的特征是连续的。如果向量长度不能被特征数整除，
        则回退到欧氏距离。

        参数:
        - x, y: 两个等长的特征向量（可能是展平后的时间序列）
        - cov_matrix: 协方差矩阵，形状为(n_features, n_features)

        返回:
        - 马氏距离（float），越小表示越相似
        """
        if len(x) == 0 or len(y) == 0 or len(x) != len(y):
            return float('inf')  # 长度不一致或为空，返回无穷大

        # 如果没有提供协方差矩阵，回退到欧氏距离
        if cov_matrix is None:
            diff = x - y
            return float(np.sqrt(np.sum(diff ** 2)))

        n_features = cov_matrix.shape[0]
        n_total = len(x)

        # 检查向量长度是否能被特征数整除
        if n_total % n_features != 0:
            # 如果不能整除，假设这是展平后的时间序列
            # 我们需要在每个时间点的多维特征上计算马氏距离，然后平均
            # 但这里我们简化处理，回退到欧氏距离
            diff = x - y
            return float(np.sqrt(np.sum(diff ** 2)))

        try:
            # 计算协方差矩阵的逆矩阵
            cov_inv = np.linalg.inv(cov_matrix)

            # 将展平的向量重新组织为时间序列矩阵
            n_timepoints = n_total // n_features
            x_reshaped = x.reshape(n_timepoints, n_features)
            y_reshaped = y.reshape(n_timepoints, n_features)

            # 计算每个时间点的马氏距离
            mahalanobis_distances = []
            for i in range(n_timepoints):
                diff = x_reshaped[i] - y_reshaped[i]
                mahalanobis_sq = diff.T @ cov_inv @ diff
                mahalanobis_distances.append(np.sqrt(max(0, mahalanobis_sq)))

            # 返回平均马氏距离
            return float(np.mean(mahalanobis_distances))

        except (np.linalg.LinAlgError, ValueError):
            # 如果协方差矩阵奇异或计算出错，回退到欧氏距离
            diff = x - y
            return float(np.sqrt(np.sum(diff ** 2)))

    @staticmethod
    def _spearman_correlation(x: np.ndarray, y: np.ndarray) -> float:
        # Spearman相关系数：基于秩的相关性，范围[-1, 1]，越大表示单调相关性越强
        # 对异常值更鲁棒，能捕捉非线性单调关系
        # 如果序列长度不足或长度不一致，返回0（无相关性）
        if len(x) < 2 or len(y) < 2 or len(x) != len(y):
            return 0.0
        # 计算秩（使用scipy.stats.rankdata）
        # Spearman相关系数 = 秩的皮尔逊相关系数
        try:
            x_rank = rankdata(x, method='average')
            y_rank = rankdata(y, method='average')
            # 计算秩的皮尔逊相关系数
            # 公式：ρ = Σ((R_x - R̄_x)(R_y - R̄_y)) / (n * σ_Rx * σ_Ry)
            # 其中 R_x, R_y 是秩，R̄_x, R̄_y 是秩的均值，σ_Rx, σ_Ry 是秩的标准差
            x_rank_mean = np.mean(x_rank)
            y_rank_mean = np.mean(y_rank)
            numerator = np.sum((x_rank - x_rank_mean) * (y_rank - y_rank_mean))
            # 使用总体标准差（ddof=0）以匹配标准公式
            x_rank_std = np.std(x_rank, ddof=0)
            y_rank_std = np.std(y_rank, ddof=0)
            if x_rank_std == 0 or y_rank_std == 0:
                # 如果秩的标准差为0（所有值相同），返回0（无相关性）
                return 0.0
            # 标准皮尔逊相关系数公式：cov / (std_x * std_y)
            # cov = E[(X-E[X])(Y-E[Y])] = Σ((x-mean_x)(y-mean_y)) / n
            # 所以：ρ = numerator / n / (std_x * std_y) = numerator / (n * std_x * std_y)
            return float(numerator / (len(x) * x_rank_std * y_rank_std))
        except Exception:
            # 如果计算失败（例如内存不足），返回0
            return 0.0

    def _downsample(self, x: np.ndarray) -> np.ndarray:
        if 0 < self.downsample_to < len(x):
            idx = np.linspace(0, len(x) - 1, self.downsample_to).astype(int)
            return x[idx]
        return x

    def _dtw_distance(self, x: np.ndarray, y: np.ndarray) -> float:
        # DTW距离：动态时间规整距离
        if len(x) == 0 or len(y) == 0:
            return float('inf')  # 空序列，返回无穷大
        # 下采样
        x = self._downsample(x)
        y = self._downsample(y)
        # 下采样后再次检查
        if len(x) == 0 or len(y) == 0:
            return float('inf')
        try:
            if self.window_ratio > 0:
                # dtaidistance 的 window 参数是 Sakoe-Chiba 窗口的半径（绝对值）
                # 窗口限制路径搜索范围：|i - j| <= radius
                radius = int(max(len(x), len(y)) * self.window_ratio)
                # 确保 radius 至少为 1（如果序列长度 > 0）
                radius = max(1, radius)
                return float(dtw.distance(x, y, use_pruning=True, window=radius))
            else:
                return float(dtw.distance(x, y, use_pruning=True))
        except Exception as e:
            # 如果DTW计算失败（例如内存不足），返回一个很大的值
            return float('inf')

    def compute_components(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """返回相似度分量（未加权、未归一）。

        所有返回值都是"相似度"概念，范围0-1，越大表示越相似：
        - euclidean: 欧氏相似度 = exp(-欧氏距离/scale)，将距离转换为相似度
        - grey: 灰色关联度，本身就是相似度(0-1)
        - cosine: 余弦相似度，归一化到0-1范围
        - dtw: DTW相似度 = exp(-DTW距离/scale)，将距离转换为相似度
        - spearman: Spearman相似度，将Spearman相关系数归一化到0-1范围
        - mahalanobis: 马氏相似度 = exp(-马氏距离/scale)，考虑协方差结构的距离度量（可选）
        """
        # 计算原始距离/相似度值
        d_euc = self._euclidean(x, y)  # 欧氏距离
        grey_sim = self._grey_relation(x, y)  # 灰色关联度：0-1，越大越相似
        cosine_sim = self._cosine(x, y)  # 余弦相似度：-1到1，越大越相似
        d_dtw = self._dtw_distance(x, y)  # DTW距离
        spearman_corr = self._spearman_correlation(x, y)  # Spearman相关系数：-1到1，越大越相似
        d_mahalanobis = self._mahalanobis_distance(x, y, self.cov_matrix)  # 马氏距离

        # 将距离转换为相似度（使用指数衰减函数）
        # 对于欧氏距离，使用序列的标准差和长度的组合作为尺度
        # 欧氏距离的尺度：考虑序列的标准差和长度
        if len(x) > 0:
            euc_scale = np.sqrt(len(x)) * (np.std(x) + np.std(y) + 1e-10)  # 考虑序列长度
        else:
            euc_scale = 1.0

        # 对于DTW距离，使用更合适的尺度
        # DTW距离通常比欧氏距离大，因为它是累积距离
        # 使用序列长度和标准差来估计DTW的尺度
        if len(x) > 0:
            # DTW距离的尺度：考虑序列长度和标准差
            # DTW是累积距离，所以尺度应该考虑序列长度
            dtw_scale = np.sqrt(len(x)) * (np.std(x) + np.std(y) + 1e-10)
        else:
            dtw_scale = 1.0

        # 对于马氏距离，使用与欧氏距离类似的尺度
        # 马氏距离已经考虑了协方差，所以尺度可以相对简单
        mahalanobis_scale = np.sqrt(len(x)) * (np.std(x) + np.std(y) + 1e-10) if len(x) > 0 else 1.0

        # 处理无穷大距离（当序列为空或长度不一致时）
        if np.isinf(d_euc) or d_euc < 0:
            s_euc = 0.0  # 距离为无穷大或无效，相似度为0
        else:
            s_euc = np.exp(-d_euc / euc_scale)  # 欧氏相似度：距离越小，相似度越大

        # 余弦相似度归一化到0-1范围：从[-1, 1]映射到[0, 1]
        s_cos = (cosine_sim + 1) / 2  # 余弦相似度：归一化到0-1

        # 处理无穷大DTW距离
        if np.isinf(d_dtw) or d_dtw < 0:
            s_dtw = 0.0  # DTW距离为无穷大或无效，相似度为0
        else:
            s_dtw = np.exp(-d_dtw / dtw_scale)  # DTW相似度：距离越小，相似度越大

        # 处理无穷大马氏距离
        if np.isinf(d_mahalanobis) or d_mahalanobis < 0:
            s_mahalanobis = 0.0  # 马氏距离为无穷大或无效，相似度为0
        else:
            s_mahalanobis = np.exp(-d_mahalanobis / mahalanobis_scale)  # 马氏相似度：距离越小，相似度越大

        # Spearman相关系数归一化到0-1范围：从[-1, 1]映射到[0, 1]
        s_spearman = (spearman_corr + 1) / 2  # Spearman相似度：归一化到0-1

        return {
            'euclidean': s_euc,
            'grey': grey_sim,
            'cosine': s_cos,
            'dtw': s_dtw,
            'spearman': s_spearman,
            'mahalanobis': s_mahalanobis,
        }


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """确保时间戳为datetime，并生成日期列用于按天分组/筛选

    注意：对于时间戳为 00:00:00 的记录，将其归到前一天
    因为 00:00:00 通常表示前一天的最后一个时间点（如 23:55:00 的下一个5分钟间隔）
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
        df['timestamp'] = pd.to_datetime(df['timestamp'])

    # 对于 00:00:00 的时间戳，将其归到前一天
    # 判断条件：小时和分钟都为0
    mask = (df['timestamp'].dt.hour == 0) & (df['timestamp'].dt.minute == 0)
    # 将 00:00:00 的时间戳减去1天
    df.loc[mask, 'timestamp'] = df.loc[mask, 'timestamp'] - pd.Timedelta(days=1)

    df['date'] = df['timestamp'].dt.date
    return df


def flatten_features(day_df: pd.DataFrame, feature_cols: List[str],
                     feature_stats: Optional[Dict[str, Dict[str, float]]] = None) -> np.ndarray:
    """将多列特征按时间拼接为一个长向量（体现时序+多维特征）

    参数:
    - day_df: 单日数据DataFrame
    - feature_cols: 特征列名列表
    - feature_stats: 特征统计信息字典，格式为 {feature_name: {'mean': float, 'std': float}}
                    如果提供，将对每个特征进行Z-score标准化；否则直接拼接

    返回:
    - 拼接后的特征向量（已标准化，如果提供了feature_stats）
    """
    features = day_df[feature_cols].to_numpy(dtype=float)

    # 如果提供了特征统计信息，进行Z-score标准化
    if feature_stats is not None:
        normalized_features = np.zeros_like(features)
        for i, col in enumerate(feature_cols):
            if col in feature_stats:
                mean_val = feature_stats[col]['mean']
                std_val = feature_stats[col]['std']
                if std_val > 1e-10:  # 避免除零
                    """
                    Z-score标准化说明
                    假设某个特征列的数据为：
                        原始值: [10.5, 12.3, 9.8, 11.7, 13.2]
                        均值 μ = 11.5
                        标准差 σ = 1.2
                    标准化过程：
                        位置0: (10.5 - 11.5) / 1.2 = (-1.0) / 1.2 = -0.833
                        位置1: (12.3 - 11.5) / 1.2 = 0.8 / 1.2 = 0.667
                        位置2: (9.8 - 11.5) / 1.2 = (-1.7) / 1.2 = -1.417
                        位置3: (11.7 - 11.5) / 1.2 = 0.2 / 1.2 = 0.167
                        位置4: (13.2 - 11.5) / 1.2 = 1.7 / 1.2 = 1.417
                    """
                    normalized_features[:, i] = (features[:, i] - mean_val) / std_val
                else:
                    normalized_features[:, i] = 0.0  # 标准差为0，标准化后为0
            else:
                normalized_features[:, i] = features[:, i]  # 没有统计信息，保持原值
        return normalized_features.flatten()
    else:
        # 没有提供统计信息，直接拼接（保持向后兼容）
        return features.flatten()


def compute_feature_stats(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Dict[str, float]]:
    """计算所有特征列的均值和标准差，用于Z-score标准化

    参数:
    - df: 完整数据集
    - feature_cols: 特征列名列表

    返回:
    - 特征统计信息字典，格式为 {feature_name: {'mean': float, 'std': float}}
    """
    stats = {}
    for col in feature_cols:
        if col in df.columns:
            mean_val = df[col].mean()
            std_val = df[col].std()
            stats[col] = {'mean': mean_val, 'std': max(std_val, 1e-10)}  # 避免标准差为0
        else:
            # 如果列不存在，使用默认值
            stats[col] = {'mean': 0.0, 'std': 1.0}
    return stats


def precompute_daily_vectors(df: pd.DataFrame, feature_cols: List[str],
                              feature_stats: Optional[Dict[str, Dict[str, float]]] = None) -> Dict[pd.Timestamp, np.ndarray]:
    """预计算每个日期的特征向量，避免重复flatten，提高性能。

    参数:
    - df: 完整数据集
    - feature_cols: 特征列名列表
    - feature_stats: 特征统计信息字典，用于标准化。如果为None，将自动计算

    返回:
    - 日期到特征向量的映射字典
    """
    # 如果没有提供统计信息，自动计算
    if feature_stats is None:
        feature_stats = compute_feature_stats(df, feature_cols)

    vectors: Dict[pd.Timestamp, np.ndarray] = {}
    for d, g in df.groupby('date'):
        vectors[pd.Timestamp(d)] = flatten_features(g, feature_cols, feature_stats)
    return vectors


def find_similar_days(
    df: pd.DataFrame,
    target_date: pd.Timestamp,
    feature_cols: List[str],
    calculator: ComprehensiveSimilarityCalculator,
    n_similar: int = 3,
    exclude_dates: Optional[Set[pd.Timestamp]] = None,
    logger: Optional[logging.Logger] = None,
) -> Tuple[List[SimilarDayResult], pd.DataFrame]:
    """针对单个目标日期，基于给定特征列与综合相似度计算器，寻找最相似的n个历史日期。
    优化：预计算所有候选的分量相似度，随后对"同一目标"的候选分量做 min-max 归一，再按权重加权。
    """
    target_day = df[df['date'] == target_date.date()].copy()
    if target_day.empty:
        return [], target_day

    # 预计算每日特征向量（减少重复拼接）
    # 先计算特征统计信息，用于Z-score标准化（解决量纲不一致问题）
    t0 = time.perf_counter()
    feature_stats = compute_feature_stats(df, feature_cols)
    vectors = precompute_daily_vectors(df, feature_cols, feature_stats)
    if target_date not in vectors:
        if logger:
            logger.warning(f"目标日 {target_date.date()} 数据缺失，跳过")
        return [], target_day
    target_vec = vectors[target_date]

    # 收集所有候选的分量相似度
    comp_records: List[Dict[str, float]] = []
    dates: List[pd.Timestamp] = []
    skipped_len = 0
    exclude_dates = exclude_dates or set()

    for d, vec in vectors.items():
        if d == target_date:
            continue
        if d in exclude_dates:
            continue
        if len(vec) != len(target_vec):
            # 避免不同天有效点数不同带来的对齐问题
            skipped_len += 1
            continue
        comps = calculator.compute_components(target_vec, vec)
        comp_records.append(comps)
        dates.append(d)

    if not comp_records:
        if logger:
            logger.warning(f"目标日 {target_date.date()} 无可用候选（长度不一致或数据缺失）")
        return [], target_day

    comps_df = pd.DataFrame(comp_records)
    if logger:
        logger.info(
            f"目标日 {target_date.date()} 候选数: {len(dates)}，长度不一致跳过: {skipped_len}; "
            f"分量相似度统计(原始): euclid[min={comps_df['euclidean'].min():.4f}, max={comps_df['euclidean'].max():.4f}], "
            f"grey[min={comps_df['grey'].min():.4f}, max={comps_df['grey'].max():.4f}], "
            f"cos[min={comps_df['cosine'].min():.4f}, max={comps_df['cosine'].max():.4f}], "
            f"dtw[min={comps_df['dtw'].min():.4f}, max={comps_df['dtw'].max():.4f}], "
            f"spearman[min={comps_df['spearman'].min():.4f}, max={comps_df['spearman'].max():.4f}], "
            f"mahalanobis[min={comps_df['mahalanobis'].min():.4f}, max={comps_df['mahalanobis'].max():.4f}]"
        )
    # 对六项分量在候选集上做 min-max 归一化（确保所有分量在0-1范围内，便于加权组合）
    comps_norm = (comps_df - comps_df.min()) / (comps_df.max() - comps_df.min() + 1e-12)
    w = np.array(calculator.weights, dtype=float)
    # 6个相似度分量的顺序：欧氏、灰关、余弦、DTW、Spearman、马氏
    ordered_cols = ['euclidean', 'grey', 'cosine', 'dtw', 'spearman', 'mahalanobis']
    mu = comps_norm[ordered_cols].to_numpy() @ w  # 综合相似度：越大越相似
    if logger:
        mins = comps_df.min()
        maxs = comps_df.max()
        logger.info(
            f"归一化尺度: euclid[min={mins['euclidean']:.4f}, max={maxs['euclidean']:.4f}], "
            f"grey[min={mins['grey']:.4f}, max={maxs['grey']:.4f}], "
            f"cos[min={mins['cosine']:.4f}, max={maxs['cosine']:.4f}], "
            f"dtw[min={mins['dtw']:.4f}, max={maxs['dtw']:.4f}], "
            f"spearman[min={mins['spearman']:.4f}, max={maxs['spearman']:.4f}], "
            f"mahalanobis[min={mins['mahalanobis']:.4f}, max={maxs['mahalanobis']:.4f}]; 权重={calculator.weights}"
        )

    # 组装结果
    results: List[SimilarDayResult] = []
    for i, d in enumerate(dates):
        results.append(
            SimilarDayResult(
                target_date=target_date,
                similar_date=d,
                comprehensive_similarity=float(mu[i]),
                euclidean_similarity=float(comps_df.loc[i, 'euclidean']),
                grey_similarity=float(comps_df.loc[i, 'grey']),
                cosine_similarity=float(comps_df.loc[i, 'cosine']),
                dtw_similarity=float(comps_df.loc[i, 'dtw']),
                spearman_similarity=float(comps_df.loc[i, 'spearman']),
                mahalanobis_similarity=float(comps_df.loc[i, 'mahalanobis']),
            )
        )

    # 按综合相似度从大到小排序，取前n个（相似度越大越相似）
    results.sort(key=lambda r: r.comprehensive_similarity, reverse=True)
    if logger:
        chosen = [(r.similar_date.strftime('%Y-%m-%d'), f"sim={r.comprehensive_similarity:.4f}") for r in results[:n_similar]]
        logger.info(
            f"目标日 {target_date.date()} 完成候选评估: 候选={len(results)}，返回前 {n_similar} 个; 选择={chosen}; "
            f"DTW配置: downsample_to={calculator.downsample_to}, window_ratio={calculator.window_ratio}"
        )
        logger.info(f"耗时: {(time.perf_counter()-t0)*1000:.1f} ms")
    return results[:n_similar], target_day


def plot_similarity_summary(summary_df: pd.DataFrame, dataset_name: str, output_dir: str) -> None:
    """
    单个函数内部分别绘制两张独立图表：
    1. 平均综合相似度柱状图（独立图，已改窄）
    2. 相似度散点图（独立图）
    复用逻辑，不拆分函数
    """
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['axes.unicode_minus'] = False
    FONT_SIZE = 9
    if summary_df.empty:
        return

    os.makedirs(output_dir, exist_ok=True)

    # ====================== 图1：平均相似度柱状图（已改窄，更紧凑） ======================
    plt.figure(figsize=(10, 6))  # 从 14 → 10，宽度明显变窄
    sns.barplot(
        data=summary_df,
        x='target_date',
        y='avg_similarity',
        hue='dataset',
        palette='viridis',
        width=0.4  # 柱子本身也变窄
    )
    plt.xlabel('Target date', fontsize=FONT_SIZE)
    plt.ylabel('Average integrated similarity', fontsize=FONT_SIZE)
    plt.xticks(rotation=0, fontsize=FONT_SIZE)
    plt.yticks(fontsize=FONT_SIZE)
    plt.grid(True, alpha=0.3)
    plt.legend().remove()
    plt.tight_layout()
    bar_path = os.path.join(output_dir, f'{dataset_name}_avg_similarity_bar.png')
    plt.savefig(bar_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {bar_path}")

    # ====================== 图2：相似度散点图 ======================
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=summary_df,
        x='target_date',
        y='comprehensive_similarity',
        hue='similar_date',
        style='dataset',
        palette='Spectral'
    )
    plt.xlabel('Target date', fontsize=FONT_SIZE)
    plt.ylabel('Integrated Similarity', fontsize=FONT_SIZE)
    plt.xticks(rotation=0, fontsize=FONT_SIZE)
    plt.yticks(fontsize=FONT_SIZE)
    plt.grid(True, alpha=0.3)
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles=handles[:12], labels=labels[:12], bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.legend().remove()
    plt.tight_layout()
    scatter_path = os.path.join(output_dir, f'{dataset_name}_similarity_scatter.png')
    plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {scatter_path}")


def load_top_features_from_correlation(corr_csv: str, threshold: float, available_cols: List[str]) -> List[str]:
    """从相关性结果文件中读取高贡献特征（|Correlation|>=threshold），并与数据集可用列求交集。"""
    try:
        corr = pd.read_csv(corr_csv)
        feats = corr.loc[corr['Correlation'].abs() >= threshold, 'Feature'].dropna().astype(str).tolist()
        feats = [f for f in feats if f in available_cols and f != 'timestamp']
        return feats
    except Exception as e:
        print(f"[WARN] 读取特征文件失败 {corr_csv}: {e}")
        return []


def analyze_dataset(
    file_path: str,
    dataset_name: str,
    target_col: str,
    feature_cols: List[str],
    output_root: str,
    n_similar: int = 3,
    n_target_days: int = 7,
    weights: Optional[List[float]] = None,
    rho: float = 0.5,
    downsample_to: int = 0,
    window_ratio: float = 0.0,
    cov_matrix: Optional[np.ndarray] = None,
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """
    针对某数据集（风/光）执行相似日分析：
    1) 读取筛选后数据集并规范化时间戳与日期列；
    2) 选取最后 n_target_days 天作为目标日期集合；
    3) 针对每个目标日计算最相似的 n_similar 个历史日；
    4) 生成"目标日+相似日"聚合数据集CSV与综合距离统计、可视化。

    参数新增：
    - weights: 相似度分量权重 (欧氏, 灰关, 余弦, DTW, Spearman, 马氏)
    - rho: 灰色关联度分辨系数
    - downsample_to: DTW序列下采样长度（>0启用）
    - window_ratio: DTW的Sakoe-Chiba带宽比例(0~1]
    - cov_matrix: 马氏距离使用的协方差矩阵（可选）
    """
    if logger:
        logger.info(f"开始处理数据集: {dataset_name}")
    df = pd.read_csv(file_path)
    df = prepare_dataframe(df)
    if logger:
        logger.info(f"读入文件: {file_path}，形状: {df.shape}")
    calculator = ComprehensiveSimilarityCalculator(weights=weights, rho=rho,
                                                     downsample_to=downsample_to, window_ratio=window_ratio,
                                                     cov_matrix=cov_matrix)
    if logger:
        logger.info(
            f"参数: weights={calculator.weights}, rho={rho}, downsample_to={downsample_to}, window_ratio={window_ratio}"
        )
    unique_dates = sorted(df['date'].unique())
    if len(unique_dates) < n_target_days:
        raise ValueError(f"Dataset {dataset_name} 可用日期不足 {n_target_days} 天")
    target_dates = [pd.Timestamp(d) for d in unique_dates[-n_target_days:]]
    if logger:
        logger.info(f"目标日期集合(最后{n_target_days}天): {[d.strftime('%Y-%m-%d') for d in target_dates]}")
    os.makedirs(output_root, exist_ok=True)
    summary_records: List[Dict[str, object]] = []
    for target_date in target_dates:
        # 对每个目标日寻找候选相似日并记录
        if logger:
            logger.info(f"处理目标日: {target_date.date()}，特征数: {len(feature_cols)}")
        exclude_dates = set(target_dates)
        # 可以包含当前的目标日期,但其他的目标日期不应该出现在当前相似日期中
        # exclude_dates.discard(target_date)
        results, target_day = find_similar_days(
            df,
            target_date,
            feature_cols,
            calculator,
            n_similar,
            exclude_dates=exclude_dates,
            logger=logger,
        )
        if not results:
            if logger:
                logger.warning(f"目标日 {target_date.date()} 未找到相似日（可能数据缺失）")
            continue
        if logger:
            logger.info(f"目标日 {target_date.date()} 相似日: {[r.similar_date.strftime('%Y-%m-%d') for r in results]}")
        # 包含当前目标日期数据集一并输出
        # combined_frames = [target_day]
        # 不包含当前目标日期数据集进行输出
        combined_frames = []
        for res in results:
            # 聚合相似日数据，便于后续CEEMDAN/Informer等建模
            similar_day_df = df[df['date'] == res.similar_date.date()].copy()
            combined_frames.append(similar_day_df)
            summary_records.append({
                'dataset': dataset_name,
                'target_date': target_date.strftime('%Y-%m-%d'),
                'similar_date': res.similar_date.strftime('%Y-%m-%d'),
                'comprehensive_similarity': res.comprehensive_similarity,
                'euclidean_similarity': res.euclidean_similarity,
                'grey_similarity': res.grey_similarity,
                'cosine_similarity': res.cosine_similarity,
                'dtw_similarity': res.dtw_similarity,
                'spearman_similarity': res.spearman_similarity,
                'mahalanobis_similarity': res.mahalanobis_similarity,
            })
        combined_df = pd.concat(combined_frames, ignore_index=True)
        combined_df = combined_df.sort_values('timestamp')
        output_file = os.path.join(
            output_root,
            f"{dataset_name}_similar_days_{target_date.strftime('%Y-%m-%d')}.csv",
        )
        combined_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        if logger:
            logger.info(f"已写出聚合数据: {output_file}，形状: {combined_df.shape}")
    summary_df = pd.DataFrame(summary_records)
    if not summary_df.empty:
        # 计算每个目标日的平均综合相似度（多相似日的均值，用于总体对比）
        summary_df['avg_similarity'] = summary_df.groupby(['dataset', 'target_date'])['comprehensive_similarity'].transform('mean')
        summary_path = os.path.join(output_root, f'{dataset_name}_similar_day_summary.csv')
        summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
        if logger:
            logger.info(f"已写出汇总: {summary_path}，记录数: {len(summary_df)}")
            plot_similarity_summary(summary_df, dataset_name, output_root)
    else:
        if logger:
            logger.warning(f"{dataset_name} 未生成汇总（缺少匹配数据）")
    return summary_df
