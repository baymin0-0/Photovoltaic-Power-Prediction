# -*- coding: utf-8 -*-
# @Time    : 2025/7/26 23:02
# @Author  : Jenkins
# @File    : vmdpy.py
# @Software: PyCharm
import math
import numpy as np


def VMD(f, alpha, tau, K, DC, init, tol):
    """
    修复后：确保输出u的长度与输入f的长度完全一致（无论输入为奇数/偶数）
    """
    # 记录原始输入长度（关键：用于最后还原）
    original_len = len(f)

    # 原逻辑：奇数长度时截断（导致长度减少），改为补零至偶数长度（不截断）
    if len(f) % 2 != 0:
        # 补一个零（或补最后一个值，根据信号特性选择），使长度为偶数
        f = np.append(f, 0)  # 替代原有的 f = f[:-1]
        # 若信号是连续的，也可补最后一个值：f = np.append(f, f[-1])

    # 后续步骤保持不变（镜像延拓、迭代分解等）
    fs = 1. / len(f)
    ltemp = len(f) // 2
    fMirr = np.append(np.flip(f[:ltemp], axis=0), f)
    fMirr = np.append(fMirr, np.flip(f[-ltemp:], axis=0))
    T = len(fMirr)
    t = np.arange(1, T + 1) / T
    freqs = t - 0.5 - (1 / T)
    Niter = 500
    Alpha = alpha * np.ones(K)
    f_hat = np.fft.fftshift((np.fft.fft(fMirr)))
    f_hat_plus = np.copy(f_hat)
    f_hat_plus[:T // 2] = 0

    # 初始化中心频率（不变）
    omega_plus = np.zeros([Niter, K])
    if init == 1:
        for i in range(K):
            omega_plus[0, i] = (0.5 / K) * (i)
    elif init == 2:
        omega_plus[0, :] = np.sort(np.exp(np.log(fs) + (np.log(0.5) - np.log(fs)) * np.random.rand(1, K)))
    else:
        omega_plus[0, :] = 0
    if DC:
        omega_plus[0, 0] = 0

    # 迭代分解（不变）
    lambda_hat = np.zeros([Niter, len(freqs)], dtype=complex)
    uDiff = tol + np.spacing(1)
    n = 0
    sum_uk = 0
    u_hat_plus = np.zeros([Niter, len(freqs), K], dtype=complex)

    while uDiff > tol and n < Niter - 1:
        k = 0
        sum_uk = u_hat_plus[n, :, K - 1] + sum_uk - u_hat_plus[n, :, 0]
        u_hat_plus[n + 1, :, k] = (f_hat_plus - sum_uk - lambda_hat[n, :] / 2) / (
                1. + Alpha[k] * (freqs - omega_plus[n, k]) ** 2)
        if not (DC):
            omega_plus[n + 1, k] = np.dot(freqs[T // 2:T], (abs(u_hat_plus[n + 1, T // 2:T, k]) ** 2)) / np.sum(
                abs(u_hat_plus[n + 1, T // 2:T, k]) ** 2)

        for k in np.arange(1, K):
            sum_uk = u_hat_plus[n + 1, :, k - 1] + sum_uk - u_hat_plus[n, :, k]
            u_hat_plus[n + 1, :, k] = (f_hat_plus - sum_uk - lambda_hat[n, :] / 2) / (
                    1 + Alpha[k] * (freqs - omega_plus[n, k]) ** 2)
            omega_plus[n + 1, k] = np.dot(freqs[T // 2:T], (abs(u_hat_plus[n + 1, T // 2:T, k]) ** 2)) / np.sum(
                abs(u_hat_plus[n + 1, T // 2:T, k]) ** 2)

        lambda_hat[n + 1, :] = lambda_hat[n, :] + tau * (np.sum(u_hat_plus[n + 1, :, :], axis=1) - f_hat_plus)
        n = n + 1
        uDiff = np.spacing(1)
        for i in range(K):
            uDiff = uDiff + (1 / T) * np.dot((u_hat_plus[n, :, i] - u_hat_plus[n - 1, :, i]),
                                             np.conj((u_hat_plus[n, :, i] - u_hat_plus[n - 1, :, i])))
        uDiff = np.abs(uDiff)

    # 后处理（核心修复：确保输出长度与原始输入一致）
    Niter = np.min([Niter, n])
    omega = omega_plus[:Niter, :]
    idxs = np.flip(np.arange(1, T // 2 + 1), axis=0)
    u_hat = np.zeros([T, K], dtype=complex)
    u_hat[T // 2:T, :] = u_hat_plus[Niter - 1, T // 2:T, :]
    u_hat[idxs, :] = np.conj(u_hat_plus[Niter - 1, T // 2:T, :])
    u_hat[0, :] = np.conj(u_hat[-1, :])

    u = np.zeros([K, len(t)])
    for k in range(K):
        u[k, :] = np.real(np.fft.ifft(np.fft.ifftshift(u_hat[:, k])))

    # 原始逻辑：切片为 T//4:3*T//4（长度等于补长后的f），改为切片后再截断至原始长度
    u = u[:, T // 4:3 * T // 4]  # 先按原逻辑切片（长度等于补长后的f）
    u = u[:, :original_len]  # 关键：截断到原始输入长度（无论原始是奇/偶）

    # 重新计算频谱（确保与u的长度匹配）
    u_hat = np.zeros([u.shape[1], K], dtype=complex)
    for k in range(K):
        u_hat[:, k] = np.fft.fftshift(np.fft.fft(u[k, :]))

    return u, u_hat, omega
