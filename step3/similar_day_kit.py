# -*- coding: utf-8 -*-
# @Time    : 2/6/2026 上午11:49
# @Author  : Jenkins
# @File    : similar_day_kit.py
# @Software: PyCharm
# -*- coding: utf-8 -*-
"""
相似日选择公共工具模块
去除Spearman相似度，保留5种距离/相似度指标，重新分配权重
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
    - euclidean_similarity/grey_similarity/cosine_similarity/dtw_similarity/mahalanobis_similarity: 各分量相似度（范围0-1）
    """
    target_date: pd.Timestamp
    similar_date: pd.Timestamp
    comprehensive_similarity: float
    euclidean_similarity: float
    grey_similarity: float
    cosine_similarity: float
    dtw_similarity: float
    mahalanobis_similarity: float


class ComprehensiveSimilarityCalculator:
    """综合相似度计算器
    按序列逐点拼接为长向量后，计算五个相似度分量（所有值范围0-1，越大越相似）：
    - 欧氏相似度（幅值接近）：将欧氏距离转换为相似度，使用 exp(-distance/scale)
    - 灰色关联度（趋势接近）：本身就是相似度(0-1，越大越相似)
    - 余弦相似度（形状方向接近）：归一化到0-1范围，越大越相似
    - DTW相似度（动态时间规整）：将DTW距离转换为相似度，使用 exp(-distance/scale)
    - 马氏相似度（协方差结构）：考虑变量间协方差的距离度量，使用 exp(-distance/scale)

    再对五项做（同一目标下的候选集）归一加权组合得到综合相似度。
    """

    def __init__(self, weights: Optional[List[float]] = None, rho: float = 0.5,
                 downsample_to: int = 0, window_ratio: float = 0.0,
                 cov_matrix: Optional[np.ndarray] = None):
        # weights: [欧氏, 灰关, 余弦, DTW, 马氏] 共5项
        # 新默认权重（总和=1）：DTW(0.25) > 马氏(0.27) > 灰色(0.22) > 欧氏(0.15) > 余弦(0.11)
        self.cov_matrix = cov_matrix
        self.weights = weights or [0.1066, 0.1794, 0.0607, 0.3266, 0.3266]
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
        马氏距离考虑了变量之间的协方差结构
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
                radius = int(max(len(x), len(y)) * self.window_ratio)
                radius = max(1, radius)
                return float(dtw.distance(x, y, use_pruning=True, window=radius))
            else:
                return float(dtw.distance(x, y, use_pruning=True))
        except Exception as e:
            return float('inf')

    def compute_components(self, x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """返回相似度分量（未加权、未归一）。
        所有返回值都是"相似度"概念，范围0-1，越大表示越相似：
        - euclidean: 欧氏相似度 = exp(-欧氏距离/scale)
        - grey: 灰色关联度，本身就是相似度(0-1)
        - cosine: 余弦相似度，归一化到0-1范围
        - dtw: DTW相似度 = exp(-DTW距离/scale)
        - mahalanobis: 马氏相似度 = exp(-马氏距离/scale)
        """
        # 计算原始距离/相似度值
        d_euc = self._euclidean(x, y)
        grey_sim = self._grey_relation(x, y)
        cosine_sim = self._cosine(x, y)
        d_dtw = self._dtw_distance(x, y)
        d_mahalanobis = self._mahalanobis_distance(x, y, self.cov_matrix)

        # 尺度参数
        if len(x) > 0:
            euc_scale = np.sqrt(len(x)) * (np.std(x) + np.std(y) + 1e-10)
            dtw_scale = np.sqrt(len(x)) * (np.std(x) + np.std(y) + 1e-10)
            mahalanobis_scale = np.sqrt(len(x)) * (np.std(x) + np.std(y) + 1e-10)
        else:
            euc_scale = dtw_scale = mahalanobis_scale = 1.0

        # 欧氏相似度
        if np.isinf(d_euc) or d_euc < 0:
            s_euc = 0.0
        else:
            s_euc = np.exp(-d_euc / euc_scale)

        # 余弦相似度归一化到0-1
        s_cos = (cosine_sim + 1) / 2

        # DTW相似度
        if np.isinf(d_dtw) or d_dtw < 0:
            s_dtw = 0.0
        else:
            s_dtw = np.exp(-d_dtw / dtw_scale)

        # 马氏相似度
        if np.isinf(d_mahalanobis) or d_mahalanobis < 0:
            s_mahalanobis = 0.0
        else:
            s_mahalanobis = np.exp(-d_mahalanobis / mahalanobis_scale)

        return {
            'euclidean': s_euc,
            'grey': grey_sim,
            'cosine': s_cos,
            'dtw': s_dtw,
            'mahalanobis': s_mahalanobis,
        }


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """确保时间戳为datetime，并生成日期列用于按天分组/筛选
    对于 00:00:00 的记录，将其归到前一天
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
        df['timestamp'] = pd.to_datetime(df['timestamp'])

    mask = (df['timestamp'].dt.hour == 0) & (df['timestamp'].dt.minute == 0)
    df.loc[mask, 'timestamp'] = df.loc[mask, 'timestamp'] - pd.Timedelta(days=1)

    df['date'] = df['timestamp'].dt.date
    return df


def flatten_features(day_df: pd.DataFrame, feature_cols: List[str],
                     feature_stats: Optional[Dict[str, Dict[str, float]]] = None) -> np.ndarray:
    """将多列特征按时间拼接为一个长向量（体现时序+多维特征）"""
    features = day_df[feature_cols].to_numpy(dtype=float)

    if feature_stats is not None:
        normalized_features = np.zeros_like(features)
        for i, col in enumerate(feature_cols):
            if col in feature_stats:
                mean_val = feature_stats[col]['mean']
                std_val = feature_stats[col]['std']
                if std_val > 1e-10:
                    normalized_features[:, i] = (features[:, i] - mean_val) / std_val
                else:
                    normalized_features[:, i] = 0.0
            else:
                normalized_features[:, i] = features[:, i]
        return normalized_features.flatten()
    else:
        return features.flatten()


def compute_feature_stats(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Dict[str, float]]:
    """计算所有特征列的均值和标准差，用于Z-score标准化"""
    stats = {}
    for col in feature_cols:
        if col in df.columns:
            mean_val = df[col].mean()
            std_val = df[col].std()
            stats[col] = {'mean': mean_val, 'std': max(std_val, 1e-10)}
        else:
            stats[col] = {'mean': 0.0, 'std': 1.0}
    return stats


def precompute_daily_vectors(df: pd.DataFrame, feature_cols: List[str],
                              feature_stats: Optional[Dict[str, Dict[str, float]]] = None) -> Dict[pd.Timestamp, np.ndarray]:
    """预计算每个日期的特征向量，避免重复flatten，提高性能。"""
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
    """针对单个目标日期，寻找最相似的n个历史日期。"""
    target_day = df[df['date'] == target_date.date()].copy()
    if target_day.empty:
        return [], target_day

    t0 = time.perf_counter()
    feature_stats = compute_feature_stats(df, feature_cols)
    vectors = precompute_daily_vectors(df, feature_cols, feature_stats)
    if target_date not in vectors:
        if logger:
            logger.warning(f"目标日 {target_date.date()} 数据缺失，跳过")
        return [], target_day
    target_vec = vectors[target_date]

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
    ordered_cols = ['euclidean', 'grey', 'cosine', 'dtw', 'mahalanobis']

    if logger:
        logger.info(
            f"目标日 {target_date.date()} 候选数: {len(dates)}，长度不一致跳过: {skipped_len}; "
            f"分量统计(原始): euclid[{comps_df['euclidean'].min():.4f},{comps_df['euclidean'].max():.4f}], "
            f"grey[{comps_df['grey'].min():.4f},{comps_df['grey'].max():.4f}], "
            f"cos[{comps_df['cosine'].min():.4f},{comps_df['cosine'].max():.4f}], "
            f"dtw[{comps_df['dtw'].min():.4f},{comps_df['dtw'].max():.4f}], "
            f"mahalanobis[{comps_df['mahalanobis'].min():.4f},{comps_df['mahalanobis'].max():.4f}]"
        )

    # min-max归一
    comps_norm = (comps_df - comps_df.min()) / (comps_df.max() - comps_df.min() + 1e-12)
    w = np.array(calculator.weights, dtype=float)
    mu = comps_norm[ordered_cols].to_numpy() @ w

    if logger:
        mins = comps_df.min()
        maxs = comps_df.max()
        logger.info(
            f"归一化尺度: euclid[{mins['euclidean']:.4f},{maxs['euclidean']:.4f}], "
            f"grey[{mins['grey']:.4f},{maxs['grey']:.4f}], "
            f"cos[{mins['cosine']:.4f},{maxs['cosine']:.4f}], "
            f"dtw[{mins['dtw']:.4f},{maxs['dtw']:.4f}], "
            f"mahalanobis[{mins['mahalanobis']:.4f},{maxs['mahalanobis']:.4f}]; 权重={calculator.weights}"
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
                mahalanobis_similarity=float(comps_df.loc[i, 'mahalanobis']),
            )
        )

    # 按综合相似度降序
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
    """绘制相似度汇总图表"""
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['axes.unicode_minus'] = False
    FONT_SIZE = 9
    if summary_df.empty:
        return

    os.makedirs(output_dir, exist_ok=True)

    # 图1：平均相似度柱状图
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=summary_df,
        x='target_date',
        y='avg_similarity',
        hue='dataset',
        palette='viridis',
        width=0.4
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

    # 图2：相似度散点图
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
    plt.legend().remove()
    plt.tight_layout()
    scatter_path = os.path.join(output_dir, f'{dataset_name}_similarity_scatter.png')
    plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {scatter_path}")


def load_top_features_from_correlation(corr_csv: str, threshold: float, available_cols: List[str]) -> List[str]:
    """从相关性结果文件中读取高贡献特征"""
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
    """针对某数据集（风/光）执行相似日分析"""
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
        if logger:
            logger.info(f"处理目标日: {target_date.date()}，特征数: {len(feature_cols)}")
        exclude_dates = set(target_dates)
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

        combined_frames = []
        for res in results:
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