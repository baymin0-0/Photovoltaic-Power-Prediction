# -*- coding: utf-8 -*-
"""
优化VMD+CEEMDAN混合分解模块

实现流程：
1. 贝叶斯优化VMD参数（K, alpha）
2. VMD分解
3. 使用多尺度排列熵(MPE)结合KMeans++算法对模态复杂度进行划分
4. 对高复杂度分量IMF进行CEEMDAN二次分解
5. 合并所有分量
6. 使用MPE按频率相似性将合并后的分量分组（基于MPE值范围）
7. 最终形成：IMF1、IMF2、...、IMFn + 残差（动态数量的分量）
   注：相似频率的分量会合并，不同频率的分量会分开，形成多个IMF分量
"""
import logging
import numpy as np
from .vmdpy import VMD
from PyEMD import CEEMDAN
from skopt import gp_minimize
from sklearn.cluster import KMeans
from typing import Dict, List, Tuple
from skopt.space import Integer, Real
from skopt.callbacks import VerboseCallback
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from pyentrp.entropy import permutation_entropy

# 设置日志（如果还没有配置）
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def validate_signal(signal: np.ndarray) -> np.ndarray:
    """
    验证和清理输入信号，处理无穷大值和NaN值

    参数:
    - signal: 输入信号

    返回:
    - 清理后的信号
    """
    if not np.isfinite(signal).all():
        logging.warning("输入信号包含无穷大值或NaN，进行数值清理")
        signal = np.nan_to_num(signal, nan=0.0, posinf=np.max(signal[np.isfinite(signal)]),
                               neginf=np.min(signal[np.isfinite(signal)]))

    if len(signal) == 0:
        logging.error("输入信号为空")
        raise ValueError("输入信号不能为空")

    return signal


def calculate_mpe(signal: np.ndarray, m: int = 3, tau: int = 1, max_scale: int = 10) -> np.ndarray:
    """
    计算信号的多尺度排列熵(MPE)

    参数:
    - signal: 输入信号
    - m: 嵌入维度
    - tau: 时间延迟
    - max_scale: 最大尺度因子

    返回:
    - 不同尺度下的排列熵值数组
    """
    mpe_values = np.zeros(max_scale)

    # 检查输入信号的数值有效性
    if not np.isfinite(signal).all():
        logging.warning("输入信号包含无穷大值或NaN，将使用0填充")
        return mpe_values

    if len(signal) == 0:
        logging.warning("输入信号为空")
        return mpe_values

    for s in range(1, max_scale + 1):
        # 粗粒化过程
        if len(signal) % s != 0:
            n = len(signal) // s * s
            signal_s = signal[:n]
        else:
            signal_s = signal

        # 分割成s个子序列并计算平均值
        if len(signal_s) >= s:
            try:
                signal_coarse = np.mean(signal_s.reshape(-1, s), axis=1)
                if len(signal_coarse) >= m:
                    try:
                        pe = permutation_entropy(signal_coarse, m, tau)
                        # 检查排列熵值的有效性
                        if np.isfinite(pe) and pe >= 0:
                            mpe_values[s - 1] = pe
                        else:
                            logging.warning(f"排列熵值无效 (scale={s}): {pe}")
                            mpe_values[s - 1] = 0.0
                    except Exception as e:
                        logging.warning(f"计算排列熵失败 (scale={s}): {e}")
                        mpe_values[s - 1] = 0.0
                else:
                    mpe_values[s - 1] = 0.0
            except Exception as e:
                logging.warning(f"粗粒化过程失败 (scale={s}): {e}")
                mpe_values[s - 1] = 0.0
        else:
            mpe_values[s - 1] = 0.0

    return mpe_values


def objective_function_vmd(params: Tuple, data: np.ndarray, tau: float = 0.0,
                           DC: int = 0, init: int = 1, tol: float = 1e-7) -> float:
    """
    VMD参数优化目标函数：评估VMD分解质量

    参数:
    - params: (K, alpha) 参数元组
    - data: 输入信号
    - tau, DC, init, tol: VMD其他参数

    返回:
    - 评分（越小越好）
    """
    K, alpha = params
    K = int(K)

    # 添加参数合理性检查
    if alpha < 100 or alpha > 10000:
        return 1e10  # 返回大但有限的值

    try:
        u, _, _ = VMD(data, alpha, tau, K, DC, init, tol)

        # 检查分解结果的数值稳定性
        if not np.isfinite(u).all() or u.size == 0:
            logging.debug(f"VMD结果包含无效值 (K={K}, alpha={alpha:.2f})")
            return 1e10

        # 重构信号
        reconstructed = np.sum(u, axis=0)

        # 检查重构结果
        if not np.isfinite(reconstructed).all():
            logging.debug(f"重构信号包含无效值 (K={K}, alpha={alpha:.2f})")
            return 1e10

        # 计算重构误差（越小越好）
        reconstruction_error = mean_squared_error(data, reconstructed)

        # 计算模态间相关系数（越小越好，避免模态重叠）
        correlation_penalty = 0.0
        if K > 1:
            for i in range(K):
                for j in range(i + 1, K):
                    try:
                        corr = np.corrcoef(u[i], u[j])[0, 1]
                        if np.isfinite(corr):
                            correlation_penalty += abs(corr)
                        else:
                            correlation_penalty += 1.0  # 惩罚无效相关系数
                    except Exception:
                        correlation_penalty += 1.0  # 惩罚计算失败的情况

        # 检查评分是否有效
        if not np.isfinite(reconstruction_error + correlation_penalty):
            return 1e10

        # 综合评分 - 调整权重以平衡重构误差和分离度
        score = 0.8 * reconstruction_error + 0.2 * correlation_penalty

        return score

    except Exception as e:
        logging.debug(f"VMD分解失败 (K={K}, alpha={alpha:.2f}): {e}")
        return 1e10  # 返回大但有限的值，而不是inf


def optimize_vmd_parameters_bayesian(data: np.ndarray, tau: float = 0.0, DC: int = 0,
                                     init: int = 1, tol: float = 1e-7,
                                     n_calls: int = 30, n_random_starts: int = 8) -> Tuple[int, float]:
    """
    使用贝叶斯优化优化VMD参数

    参数:
    - data: 输入信号
    - tau, DC, init, tol: VMD固定参数
    - n_calls: 优化迭代次数（默认30）
    - n_random_starts: 随机初始点数量（默认8）

    返回:
    - (最优K, 最优alpha)
    """
    # 基于信号长度和复杂度的智能参数范围选择
    signal_length = len(data)
    signal_std = np.std(data)

    # 根据信号特征调整参数范围
    if signal_length < 1000:
        # 短信号：较少的模态，较小的alpha
        k_min, k_max = 2, 6
        alpha_min, alpha_max = 300, 2000
    elif signal_length < 5000:
        # 中等长度信号
        k_min, k_max = 3, 7
        alpha_min, alpha_max = 500, 3000
    else:
        # 长信号：更多的模态，较大的alpha
        k_min, k_max = 4, 8
        alpha_min, alpha_max = 800, 4000

    # 根据信号复杂度调整alpha范围
    if signal_std > 0.5:
        # 高复杂度信号，alpha可以更大
        alpha_max = min(alpha_max * 1.5, 5000)

    # 定义参数搜索空间 - 基于信号特征的智能范围
    space = [
        Integer(k_min, k_max, name='K'),
        Real(alpha_min, alpha_max, prior='uniform', name='alpha')
    ]

    logging.info(f"智能参数空间: K=[{k_min},{k_max}], alpha=[{alpha_min:.0f},{alpha_max:.0f}]")

    def objective(params):
        return objective_function_vmd(params, data, tau, DC, init, tol)

    # 执行贝叶斯优化
    verbose_cb = VerboseCallback(n_total=n_calls) if n_calls <= 30 else None

    result = gp_minimize(
        objective,
        space,
        n_calls=n_calls,
        n_random_starts=n_random_starts,
        random_state=42,
        acq_func="EI",  # 期望改进采集函数，更好的探索-利用平衡
        kappa=1.96,  # 置信区间参数，控制探索程度
        callback=[verbose_cb] if verbose_cb else None
    )

    best_K, best_alpha = result.x
    logging.info(f"VMD参数优化完成: K={int(best_K)}, alpha={best_alpha:.2f}")

    return int(best_K), float(best_alpha)


def classify_complexity_by_mpe_kmeans(imfs: np.ndarray, m: int = 3, tau: int = 1,
                                      max_scale: int = 10,
                                      use_adaptive_threshold: bool = True,
                                      complexity_threshold: float = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用MPE对IMF进行复杂度分类，识别需要二次分解的高复杂度分量
    
    改进策略：
    1. 计算每个IMF的多维度复杂度指标（MPE、能量、方差等）
    2. 使用自适应阈值或分位数方法识别高复杂度分量
    3. 不再强制分为2类，而是根据实际复杂度分布确定
    
    参数:
    - imfs: IMF分量数组，shape=(K, N)
    - m, tau, max_scale: MPE参数
    - use_adaptive_threshold: 是否使用自适应阈值（True）或KMeans聚类（False）
    - complexity_threshold: 复杂度阈值（None时自动计算）
    
    返回:
    - (cluster_labels, high_complexity_indices)
      cluster_labels: 复杂度标签（0=低复杂度，1=高复杂度）
      high_complexity_indices: 需要二次分解的高复杂度IMF索引
    """
    K = imfs.shape[0]

    if K == 0:
        return np.array([]), np.array([], dtype=int)

    # 计算每个IMF的多维度复杂度指标
    complexity_metrics = []
    mpe_features = []

    for i in range(K):
        # MPE特征
        mpe_vals = calculate_mpe(imfs[i], m=m, tau=tau, max_scale=max_scale)
        mpe_features.append(mpe_vals)
        mpe_mean = np.mean(mpe_vals)

        # 能量指标（方差）
        energy = np.var(imfs[i])

        # 峰值指标（最大值与最小值的差异）
        peak_range = np.max(imfs[i]) - np.min(imfs[i]) if len(imfs[i]) > 0 else 0

        # 综合复杂度指标（归一化后组合）
        complexity_metrics.append({
            'mpe_mean': mpe_mean,
            'energy': energy,
            'peak_range': peak_range,
            'index': i
        })

    mpe_features = np.array(mpe_features)

    # 检查和处理MPE特征的数值有效性
    if not np.isfinite(mpe_features).all():
        logging.warning("MPE特征包含无穷大值或NaN，进行数值清理")
        mpe_features = np.nan_to_num(mpe_features, nan=0.0, posinf=1.0, neginf=0.0)

    if use_adaptive_threshold:
        # 方法1: 基于多维度指标的自适应阈值方法

        # 提取复杂度指标
        mpe_means = np.array([m['mpe_mean'] for m in complexity_metrics])
        energies = np.array([m['energy'] for m in complexity_metrics])
        peak_ranges = np.array([m['peak_range'] for m in complexity_metrics])

        # 归一化各项指标（避免量纲影响）
        if np.std(mpe_means) > 0:
            mpe_means_norm = (mpe_means - np.min(mpe_means)) / (np.max(mpe_means) - np.min(mpe_means) + 1e-10)
        else:
            mpe_means_norm = np.zeros_like(mpe_means)

        if np.std(energies) > 0:
            energies_norm = (energies - np.min(energies)) / (np.max(energies) - np.min(energies) + 1e-10)
        else:
            energies_norm = np.zeros_like(energies)

        if np.std(peak_ranges) > 0:
            peak_ranges_norm = (peak_ranges - np.min(peak_ranges)) / (np.max(peak_ranges) - np.min(peak_ranges) + 1e-10)
        else:
            peak_ranges_norm = np.zeros_like(peak_ranges)

        # 综合复杂度分数（加权组合）
        # MPE权重较高，因为它是主要的复杂度指标
        complexity_scores = 0.5 * mpe_means_norm + 0.3 * energies_norm + 0.2 * peak_ranges_norm

        # 自动确定复杂度阈值
        if complexity_threshold is None:
            # 使用上四分位数（75%分位数）作为阈值
            # 复杂度分数高于75%分位数的分量被认为是高复杂度
            threshold_percentile = 75
            complexity_threshold = np.percentile(complexity_scores, threshold_percentile)

            # 如果阈值太低，使用中位数
            if complexity_threshold < np.median(complexity_scores):
                complexity_threshold = np.median(complexity_scores)

            # 如果所有分量复杂度都很高，降低阈值以至少选择一部分
            if np.sum(complexity_scores >= complexity_threshold) == 0:
                complexity_threshold = np.percentile(complexity_scores, 50)  # 使用中位数

        logging.info(f"复杂度阈值: {complexity_threshold:.4f} (自动确定)")
        logging.info(f"复杂度分数范围: [{complexity_scores.min():.4f}, {complexity_scores.max():.4f}]")

        # 根据阈值分类
        high_complexity_indices = np.where(complexity_scores >= complexity_threshold)[0]
        cluster_labels = np.zeros(K, dtype=int)
        cluster_labels[high_complexity_indices] = 1

        # 确保至少有一个高复杂度分量（如果所有分量复杂度都很高）
        if len(high_complexity_indices) == 0:
            # 选择复杂度分数最高的分量
            max_complexity_idx = np.argmax(complexity_scores)
            high_complexity_indices = np.array([max_complexity_idx])
            cluster_labels[max_complexity_idx] = 1
            logging.info(f"所有分量复杂度较低，选择复杂度最高的分量进行二次分解")

        # 确保不是所有分量都被标记为高复杂度（至少保留一些低复杂度分量）
        if len(high_complexity_indices) == K:
            # 只选择复杂度分数最高的前一半
            sorted_indices = np.argsort(complexity_scores)[::-1]
            n_high = max(1, K // 2)
            high_complexity_indices = sorted_indices[:n_high]
            cluster_labels = np.zeros(K, dtype=int)
            cluster_labels[high_complexity_indices] = 1
            logging.info(f"所有分量复杂度都较高，选择前{n_high}个最高复杂度的分量进行二次分解")

        logging.info(f"复杂度分类完成: {len(high_complexity_indices)}个高复杂度IMF (需要二次分解), "
                     f"{K - len(high_complexity_indices)}个低复杂度IMF")

        # 输出详细信息
        for idx in high_complexity_indices:
            logging.info(f"  高复杂度IMF{idx + 1}: MPE={mpe_means[idx]:.4f}, "
                         f"能量={energies[idx]:.4f}, 复杂度分数={complexity_scores[idx]:.4f}")

    else:
        # 方法2: 使用KMeans++聚类（保持向后兼容）
        # 检查特征矩阵是否有有效的方差
        if np.std(mpe_features, axis=0).max() == 0:
            logging.warning("MPE特征无有效方差，使用默认分类")
            mid = K // 2
            cluster_labels = np.zeros(K, dtype=int)
            cluster_labels[mid:] = 1
            high_complexity_indices = np.arange(mid, K)
            return cluster_labels, high_complexity_indices

        # 标准化特征
        try:
            scaler = StandardScaler()
            normalized_features = scaler.fit_transform(mpe_features)
        except Exception as e:
            logging.error(f"标准化失败: {e}")
            normalized_features = mpe_features

        # 使用KMeans++聚类（分为2类：高复杂度/低复杂度）
        kmeans = KMeans(n_clusters=2, init='k-means++', random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(normalized_features)

        # 确定高复杂度类别（通过计算聚类中心与原点的距离）
        centroids = kmeans.cluster_centers_
        distances = np.linalg.norm(centroids, axis=1)
        high_complexity_label = np.argmax(distances)

        # 获取高复杂度IMF索引
        high_complexity_indices = np.where(cluster_labels == high_complexity_label)[0]

        logging.info(f"复杂度分类完成（KMeans）: {len(high_complexity_indices)}个高复杂度IMF, "
                     f"{K - len(high_complexity_indices)}个低复杂度IMF")

    return cluster_labels, high_complexity_indices


def decompose_high_complexity_imfs_with_ceemdan(imfs: np.ndarray, high_indices: np.ndarray,
                                                trials: int = 100, noise_width: float = 0.2) -> Tuple[
    List[np.ndarray], List[np.ndarray]]:
    """
    对高复杂度IMF进行CEEMDAN二次分解

    参数:
    - imfs: 所有IMF分量，shape=(K, N)
    - high_indices: 高复杂度IMF索引
    - trials, noise_width: CEEMDAN参数

    返回:
    - ceemdan_imfs: 每个高复杂度IMF的CEEMDAN分解得到的IMF分量列表
    - ceemdan_residuals: 每个高复杂度IMF的CEEMDAN残差列表
    """
    ceemdan = CEEMDAN(trials=trials, noise_width=noise_width)
    ceemdan_imfs = []
    ceemdan_residuals = []

    for idx in high_indices:
        logging.info(f"对IMF{idx + 1}进行CEEMDAN二次分解...")
        try:
            # 验证IMF分量
            imf_signal = validate_signal(imfs[idx])
            components = ceemdan.ceemdan(imf_signal)

            # 分离IMF和残差
            # 通常最后一个分量是残差，前面的都是IMF
            if len(components) > 1:
                imfs_part = components[:-1]  # IMF分量
                residual_part = components[-1]  # 残差
            else:
                # 如果只有一个分量，当作残差处理
                imfs_part = []
                residual_part = components[0] if len(components) > 0 else imf_signal.copy()

            # 过滤接近0的冗余IMF分量
            valid_imfs = [comp for comp in imfs_part
                          if not np.allclose(comp, 0, atol=1e-6)]

            ceemdan_imfs.append(valid_imfs)
            ceemdan_residuals.append(residual_part)

            logging.info(f"IMF{idx + 1} CEEMDAN分解完成: {len(valid_imfs)}个IMF分量 + 1个残差")

        except Exception as e:
            logging.warning(f"IMF{idx + 1} CEEMDAN分解失败: {e}")
            ceemdan_imfs.append([])
            # 如果CEEMDAN失败，将原始IMF作为残差
            ceemdan_residuals.append(imfs[idx].copy())

    return ceemdan_imfs, ceemdan_residuals


def merge_all_components(imfs: np.ndarray, high_indices: np.ndarray,
                         ceemdan_imfs: List[List[np.ndarray]], ceemdan_residuals: List[np.ndarray],
                         vmd_residual: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    合并所有分量：低复杂度IMF + CEEMDAN分解结果，并合并残差

    参数:
    - imfs: 所有VMD IMF分量，shape=(K, N)
    - high_indices: 高复杂度IMF索引
    - ceemdan_imfs: CEEMDAN分解得到的IMF分量
    - ceemdan_residuals: CEEMDAN分解得到的残差
    - vmd_residual: 原始VMD残差

    返回:
    - final_components: 合并后的所有分量列表
    - merged_residual: 合并后的残差
    """
    final_components = []
    ceemdan_idx = 0

    for i in range(imfs.shape[0]):
        if i in high_indices:
            # 高复杂度IMF：使用CEEMDAN分解结果
            if ceemdan_idx < len(ceemdan_imfs) and len(ceemdan_imfs[ceemdan_idx]) > 0:
                final_components.extend(ceemdan_imfs[ceemdan_idx])
            else:
                # 如果CEEMDAN失败，保留原IMF
                final_components.append(imfs[i])
            ceemdan_idx += 1
        else:
            # 低复杂度IMF：直接保留
            final_components.append(imfs[i])

    # 合并残差：VMD残差 + 所有CEEMDAN残差
    merged_residual = vmd_residual.copy()
    for ceemdan_res in ceemdan_residuals:
        merged_residual += ceemdan_res

    logging.info(f"合并完成: {len(final_components)}个分量 + 合并残差")
    logging.info(f"VMD残差能量: {np.sum(vmd_residual ** 2):.3f}")
    logging.info(f"CEEMDAN残差能量: {np.sum(np.array(ceemdan_residuals) ** 2):.3f}")
    logging.info(f"合并残差能量: {np.sum(merged_residual ** 2):.3f}")

    return final_components, merged_residual


def classify_frequency_by_mpe_kmeans(components: List[np.ndarray], m: int = 3, tau: int = 1,
                                     max_scale: int = 10, n_clusters: int = 3,
                                     similarity_threshold: float = None) -> Tuple[List[np.ndarray], Dict]:
    """
    使用MPE将合并后的分量按频率相似性分组，形成IMF1、IMF2、...、IMFn
    
    策略：
    1. 计算每个分量的频率特征（MPE均值）
    2. 按频率从高到低排序（MPE高=高频，MPE低=低频，类似IMF1到IMFn）
    3. 根据MPE值范围/相似性进行分组，相似频率的分量合并
    4. 形成多个IMF分量（IMF1、IMF2、...、IMFn），而不是固定的3个频率组
    
    参数:
    - components: 合并后的分量列表
    - m, tau, max_scale: MPE参数
    - n_clusters: 目标聚类数量（当use_frequency_similarity=False时使用）
    - similarity_threshold: MPE相似性阈值（None时自动计算）
    
    返回:
    - (merged_components, info_dict)
      merged_components: 按频率从高到低排序的IMF分量列表（IMF1、IMF2、...、IMFn）
    """
    if len(components) == 0:
        return [], {}

    # 计算每个分量的MPE特征
    mpe_features = []
    for comp in components:
        mpe_vals = calculate_mpe(comp, m=m, tau=tau, max_scale=max_scale)
        mpe_features.append(mpe_vals)

    mpe_features = np.array(mpe_features)

    # 检查和处理MPE特征的数值有效性
    if not np.isfinite(mpe_features).all():
        logging.warning("频率分类MPE特征包含无穷大值或NaN，进行数值清理")
        mpe_features = np.nan_to_num(mpe_features, nan=0.0, posinf=1.0, neginf=0.0)

    # 计算每个分量的MPE均值，用于频率排序
    mpe_means = np.mean(mpe_features, axis=1)

    # 按MPE均值从高到低排序（高频在前，低频在后，类似IMF1到IMFn）
    sorted_indices = np.argsort(mpe_means)[::-1]  # 降序排列
    sorted_components = [components[i] for i in sorted_indices]
    sorted_mpe_means = mpe_means[sorted_indices]

    logging.info(
        f"分量按频率排序完成（从高频到低频）: MPE均值范围 [{sorted_mpe_means.min():.4f}, {sorted_mpe_means.max():.4f}]")

    # 方法: 基于MPE值范围的相似性分组，形成IMF1、IMF2、...、IMFn
    if len(components) == 1:
        # 只有一个分量，直接返回
        merged_components = sorted_components
        group_indices = [[0]]
        frequency_labels = ['IMF1']
    else:
        # 计算相邻分量间的MPE差异
        frequency_gaps = np.diff(sorted_mpe_means)

        # 自动确定相似性阈值（如果未指定）
        if similarity_threshold is None:
            # 使用MPE差异的中位数或分位数作为阈值
            # 如果差异较大，说明频率不同，应该分开；如果差异小，说明频率相似，可以合并
            if len(frequency_gaps) > 0:
                # 使用中位数作为基础阈值
                median_gap = np.median(frequency_gaps)
                # 使用标准差调整阈值，使得分组更合理
                std_gap = np.std(frequency_gaps) if len(frequency_gaps) > 1 else median_gap
                similarity_threshold = max(median_gap * 0.5, std_gap * 0.3)
                # 如果阈值太小，使用更保守的值
                mpe_range = sorted_mpe_means.max() - sorted_mpe_means.min()
                similarity_threshold = max(similarity_threshold, mpe_range * 0.1)
            else:
                similarity_threshold = 0.1  # 默认阈值

        logging.info(f"MPE相似性阈值: {similarity_threshold:.4f}")

        # 根据MPE值范围进行分组
        # 相邻分量的MPE差异小于阈值时，合并为一组
        merged_components = []
        group_indices = []
        current_group = [0]  # 当前组的索引（在sorted_components中的索引）

        for i in range(1, len(sorted_components)):
            # 计算与当前组最后一个分量的MPE差异
            gap = sorted_mpe_means[current_group[-1]] - sorted_mpe_means[i]

            if gap <= similarity_threshold:
                # MPE差异小，频率相似，合并到当前组
                current_group.append(i)
            else:
                # MPE差异大，频率不同，开始新组
                # 先保存当前组
                if len(current_group) > 0:
                    merged_comp = np.sum([sorted_components[j] for j in current_group], axis=0)
                    merged_components.append(merged_comp)
                    group_indices.append([sorted_indices[j] for j in current_group])
                # 开始新组
                current_group = [i]

        # 保存最后一组
        if len(current_group) > 0:
            merged_comp = np.sum([sorted_components[j] for j in current_group], axis=0)
            merged_components.append(merged_comp)
            group_indices.append([sorted_indices[j] for j in current_group])

        # 生成IMF标签（IMF1、IMF2、...、IMFn）
        frequency_labels = [f'IMF{i + 1}' for i in range(len(merged_components))]

        logging.info(f"按MPE值范围分组完成: 形成{len(merged_components)}个IMF分量")
        for i, (label, indices) in enumerate(zip(frequency_labels, group_indices)):
            logging.info(f"  {label}: 包含{len(indices)}个原始分量, MPE均值={sorted_mpe_means[indices[0]]:.4f}")

    logging.info(f"频率分类完成: 形成{len(merged_components)}个IMF分量（IMF1到IMF{len(merged_components)}）")

    info = {
        'mpe_features': mpe_features,
        'mpe_means': mpe_means,
        'sorted_indices': sorted_indices.tolist(),  # 从高频到低频的排序索引
        'group_indices': group_indices,
        'frequency_labels': frequency_labels,
        'similarity_threshold': similarity_threshold
    }

    return merged_components, info


def decompose_optimize_vmd_ceemdan(x: np.ndarray,
                                   # VMD优化参数
                                   vmd_tau: float = 0.0, vmd_DC: int = 0, vmd_init: int = 1, vmd_tol: float = 1e-7,
                                   bayesian_n_calls: int = 30, bayesian_n_random_starts: int = 8,
                                   # MPE参数
                                   mpe_m: int = 3, mpe_tau: int = 1, mpe_max_scale: int = 10,
                                   # CEEMDAN参数
                                   ceemdan_trials: int = 100, ceemdan_noise_width: float = 0.2,
                                   # 复杂度分类参数
                                   use_adaptive_complexity: bool = True,
                                   complexity_threshold: float = None,
                                   # 是否使用默认VMD参数（跳过优化）
                                   use_default_vmd: bool = False) -> Dict[str, np.ndarray]:
    """
    完整的优化VMD+CEEMDAN混合分解流程

    算法流程:
    1. 贝叶斯优化VMD参数（K, alpha）
    2. VMD分解得到IMF和残差
    3. 基于MPE多维度指标进行复杂度分类，识别需要二次分解的高复杂度IMF（自适应阈值方法）
    4. 对高复杂度IMF进行CEEMDAN二次分解（保留残差）
    5. 合并所有分量，并将CEEMDAN残差与VMD残差合并
    6. 基于MPE值范围按频率相似性分组，形成IMF1、IMF2、...、IMFn

    参数:
    - x: 输入信号序列
    - vmd_*: VMD固定参数
    - bayesian_*: 贝叶斯优化参数
    - mpe_*: MPE参数
    - ceemdan_*: CEEMDAN参数
    - use_adaptive_complexity: 是否使用自适应阈值进行复杂度分类（True）或KMeans聚类（False）
    - complexity_threshold: 复杂度阈值（None时自动计算，基于75%分位数）
    - use_default_vmd: 是否使用默认VMD参数（跳过优化）

    返回:
    - 包含以下键的字典:
      - 'IMF1', 'IMF2', ..., 'IMFn': 按频率从高到低排序的IMF分量（动态数量，根据MPE值范围自动确定）
      - 'RES': 合并后的残差分量（VMD残差 + CEEMDAN残差）
      - 'optimize_params': VMD优化参数 {'K': int, 'alpha': float}
      - 'info': 详细信息字典（包含原始VMD残差、CEEMDAN残差等）
      - 向后兼容（当有3个分量时）:
        - 'IMF_HIGH_FREQ': 高频分量（对应IMF1）
        - 'IMF_MID_FREQ': 中频分量（对应IMF2）
        - 'IMF_LOW_FREQ': 低频分量（对应IMF3）
    """
    logging.info("=" * 60)
    logging.info("开始优化VMD+CEEMDAN混合分解")
    logging.info("=" * 60)

    # 输入信号验证和清理
    try:
        x = validate_signal(x)
    except Exception as e:
        logging.error(f"输入信号验证失败: {e}")
        raise

    # 步骤1: 贝叶斯优化VMD参数
    if use_default_vmd:
        K, alpha = 6, 2000.0
        logging.info(f"使用默认VMD参数: K={K}, alpha={alpha:.2f}")
    else:
        logging.info("步骤1: 贝叶斯优化VMD参数...")
        K, alpha = optimize_vmd_parameters_bayesian(
            x, vmd_tau, vmd_DC, vmd_init, vmd_tol,
            bayesian_n_calls, bayesian_n_random_starts
        )

    # 步骤2: VMD分解
    logging.info("步骤2: 执行VMD分解...")
    try:
        u, _, omega = VMD(x, alpha, vmd_tau, K, vmd_DC, vmd_init, vmd_tol)
        # 计算残差
        res = x - np.sum(u, axis=0) if u.size > 0 else x.copy()
        logging.info(f"VMD分解完成: {K}个IMF分量")
    except Exception as e:
        logging.error(f"VMD分解失败: {e}")
        raise

    # 步骤3: 使用MPE进行复杂度分类，识别需要二次分解的高复杂度分量
    logging.info("步骤3: 使用MPE进行复杂度分类（自适应阈值方法）...")
    cluster_labels, high_indices = classify_complexity_by_mpe_kmeans(
        u, m=mpe_m, tau=mpe_tau, max_scale=mpe_max_scale,
        use_adaptive_threshold=use_adaptive_complexity,  # 使用自适应阈值方法，不再强制分为2类
        complexity_threshold=complexity_threshold
    )

    # 步骤4: 对高复杂度IMF进行CEEMDAN二次分解
    logging.info("步骤4: 对高复杂度IMF进行CEEMDAN二次分解...")
    ceemdan_imfs, ceemdan_residuals = decompose_high_complexity_imfs_with_ceemdan(
        u, high_indices, ceemdan_trials, ceemdan_noise_width
    )

    # 步骤5: 合并所有分量和残差
    logging.info("步骤5: 合并所有分量和残差...")
    all_components, merged_residual = merge_all_components(
        u, high_indices, ceemdan_imfs, ceemdan_residuals, res
    )

    # 步骤6: 使用MPE按频率相似性将合并后的分量分组，形成IMF1、IMF2、...、IMFn
    logging.info("步骤6: 使用MPE按频率相似性进行频率分类...")
    frequency_components, frequency_info = classify_frequency_by_mpe_kmeans(
        all_components, m=mpe_m, tau=mpe_tau, max_scale=mpe_max_scale,
    )

    # 步骤7: 形成最终的IMF分量（IMF1、IMF2、...、IMFn）和残差
    logging.info("步骤7: 形成最终IMF分量...")

    # 确保至少有一个分量
    if len(frequency_components) == 0:
        logging.warning("未生成任何频率分量，创建默认分量")
        zero_comp = np.zeros_like(x)
        frequency_components = [zero_comp]
        frequency_info['frequency_labels'] = ['IMF1']

    # 构建结果字典：包含IMF1、IMF2、...、IMFn和RES
    result = {
        'RES': merged_residual,
        'optimize_params': {'K': K, 'alpha': alpha},
        'info': {
            'vmd_imfs': u,
            'vmd_residual': res,  # 原始VMD残差
            'cluster_labels': cluster_labels,
            'high_complexity_indices': high_indices,
            'ceemdan_imfs': ceemdan_imfs,
            'ceemdan_residuals': ceemdan_residuals,
            'merged_residual': merged_residual,  # 合并后的残差
            'all_components': all_components,
            'frequency_info': frequency_info
        }
    }

    # 添加动态数量的IMF分量（IMF1、IMF2、...、IMFn）
    for i, (comp, label) in enumerate(zip(frequency_components, frequency_info.get('frequency_labels', []))):
        imf_key = f'IMF{i + 1}'  # IMF1, IMF2, IMF3, ...
        result[imf_key] = comp
        logging.info(
            f"  {imf_key} ({label}): 长度={len(comp)}, MPE均值={np.mean(calculate_mpe(comp, mpe_m, mpe_tau, mpe_max_scale)):.4f}")

    logging.info("=" * 60)
    logging.info("优化VMD+CEEMDAN混合分解完成")
    logging.info(f"最终分量: {len(frequency_components)}个IMF分量 (IMF1到IMF{len(frequency_components)}) + 1个残差")
    logging.info("=" * 60)

    return result
