# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# Modified from OpenAI's diffusion repos
#     GLIDE: https://github.com/openai/glide-text2im/blob/main/glide_text2im/gaussian_diffusion.py
#     ADM:   https://github.com/openai/guided-diffusion/blob/main/guided_diffusion
#     IDDPM: https://github.com/openai/improved-diffusion/blob/main/improved_diffusion/gaussian_diffusion.py

"""
=============================================================================
扩散模型数学工具函数
=============================================================================

本模块提供扩散模型中使用的数学工具函数，主要用于:
1. KL 散度计算
2. 高斯分布的对数似然计算

这些函数用于计算变分下界 (VLB) 损失。

=============================================================================
"""

import torch as th
import numpy as np


def normal_kl(mean1, logvar1, mean2, logvar2):
    """
    计算两个高斯分布之间的 KL 散度
    
    KL(N(μ1, σ1²) || N(μ2, σ2²))
    
    KL 散度公式:
    KL = 0.5 * (log(σ2²/σ1²) + (σ1² + (μ1-μ2)²) / σ2² - 1)
       = 0.5 * (logvar2 - logvar1 - 1 + exp(logvar1 - logvar2) + (μ1-μ2)² * exp(-logvar2))
    
    参数:
        mean1: 第一个分布的均值
        logvar1: 第一个分布的对数方差 (log σ1²)
        mean2: 第二个分布的均值
        logvar2: 第二个分布的对数方差 (log σ2²)
    
    返回:
        KL 散度值
    
    注意:
        - 形状会自动广播，因此批次可以与标量比较
        - 使用对数方差而非方差，以提高数值稳定性
    """
    tensor = None
    for obj in (mean1, logvar1, mean2, logvar2):
        if isinstance(obj, th.Tensor):
            tensor = obj
            break
    assert tensor is not None, "at least one argument must be a Tensor"

    # 确保方差是张量（用于 th.exp()）
    logvar1, logvar2 = [
        x if isinstance(x, th.Tensor) else th.tensor(x).to(tensor)
        for x in (logvar1, logvar2)
    ]

    return 0.5 * (
        -1.0
        + logvar2
        - logvar1
        + th.exp(logvar1 - logvar2)
        + ((mean1 - mean2) ** 2) * th.exp(-logvar2)
    )


def approx_standard_normal_cdf(x):
    """
    标准正态分布累积分布函数 (CDF) 的快速近似
    
    使用 tanh 近似 erf 函数:
    CDF(x) ≈ 0.5 * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
    
    参数:
        x: 输入值
    
    返回:
        CDF 近似值
    
    注意:
        这个近似在 x ∈ [-4, 4] 范围内精度很高
    """
    return 0.5 * (1.0 + th.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * th.pow(x, 3))))


def continuous_gaussian_log_likelihood(x, *, means, log_scales):
    """
    计算连续高斯分布的对数似然
    
    log p(x | μ, σ) = -0.5 * (log(2π) + 2*log(σ) + ((x-μ)/σ)²)
    
    参数:
        x: 目标值
        means: 高斯分布均值
        log_scales: 高斯分布的对数标准差 (log σ)
    
    返回:
        对数概率（以 nats 为单位）
    """
    centered_x = x - means
    inv_stdv = th.exp(-log_scales)
    normalized_x = centered_x * inv_stdv
    log_probs = th.distributions.Normal(th.zeros_like(x), th.ones_like(x)).log_prob(normalized_x)
    return log_probs


def discretized_gaussian_log_likelihood(x, *, means, log_scales):
    """
    计算离散化高斯分布的对数似然
    
    用于图像生成任务，其中像素值是离散的（256 个级别）。
    将连续的高斯分布离散化到图像的 bin 中。
    
    对于图像值 x（已归一化到 [-1, 1]），计算:
    log P(x) = log(CDF(x + 1/255) - CDF(x - 1/255))
    
    其中 CDF 是高斯分布的累积分布函数
    
    参数:
        x: 目标图像。假设这是 uint8 值，已缩放到 [-1, 1] 范围
        means: 高斯均值张量
        log_scales: 高斯对数标准差张量
    
    返回:
        与 x 形状相同的对数概率张量（以 nats 为单位）
    
    特殊处理:
        - x < -0.999: 使用 log CDF(x + 1/255)
        - x > 0.999: 使用 log(1 - CDF(x - 1/255))
        - 其他: 使用 log(CDF(x + 1/255) - CDF(x - 1/255))
    """
    assert x.shape == means.shape == log_scales.shape
    
    centered_x = x - means
    inv_stdv = th.exp(-log_scales)
    
    # 计算 bin 的上下边界
    plus_in = inv_stdv * (centered_x + 1.0 / 255.0)   # 上边界
    cdf_plus = approx_standard_normal_cdf(plus_in)
    
    min_in = inv_stdv * (centered_x - 1.0 / 255.0)    # 下边界
    cdf_min = approx_standard_normal_cdf(min_in)
    
    # 计算对数概率，使用 clamp 避免 log(0)
    log_cdf_plus = th.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = th.log((1.0 - cdf_min).clamp(min=1e-12))
    cdf_delta = cdf_plus - cdf_min
    
    # 根据 x 的值选择合适的计算方式
    log_probs = th.where(
        x < -0.999,  # 接近最小值
        log_cdf_plus,
        th.where(
            x > 0.999,  # 接近最大值
            log_one_minus_cdf_min,
            th.log(cdf_delta.clamp(min=1e-12))  # 正常情况
        ),
    )
    
    assert log_probs.shape == x.shape
    return log_probs
