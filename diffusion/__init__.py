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
扩散模型模块
=============================================================================

本模块实现了 DDPM (Denoising Diffusion Probabilistic Models) 扩散模型。

扩散模型核心概念:
-----------------
1. 前向过程 (Forward Process / Diffusion):
   - 逐步向数据添加高斯噪声
   - q(x_t | x_{t-1}) = N(sqrt(1-β_t) * x_{t-1}, β_t * I)
   - 经过 T 步后，数据变成纯高斯噪声

2. 反向过程 (Reverse Process / Denoising):
   - 从噪声中逐步恢复数据
   - p(x_{t-1} | x_t) 由神经网络参数化
   - 模型学习预测噪声 ε 或直接预测 x_0

3. 噪声调度 (Noise Schedule):
   - β_t: 每一步添加的噪声量
   - linear: 线性递增
   - cosine: 余弦调度（更平滑）

主要组件:
---------
- GaussianDiffusion: 核心扩散类
- SpacedDiffusion: 支持步数跳跃的扩散类
- create_diffusion: 便捷的扩散对象创建函数

=============================================================================
"""

from . import gaussian_diffusion as gd
from .respace import SpacedDiffusion, space_timesteps


def create_diffusion(
    timestep_respacing,
    noise_schedule="linear", 
    use_kl=False,
    sigma_small=False,
    predict_xstart=False,
    learn_sigma=True,
    rescale_learned_sigmas=False,
    diffusion_steps=1000
):
    """
    创建扩散模型对象
    
    便捷函数，用于创建配置好的 SpacedDiffusion 对象
    
    参数:
        timestep_respacing: 时间步重采样设置
            - "": 使用所有步骤
            - "ddimN": DDIM 采样 N 步
            - "N": 使用 N 个均匀分布的步骤
            - "N1,N2,...": 分段采样
        
        noise_schedule: 噪声调度类型
            - "linear": 线性调度 β 从 0.0001 到 0.02
            - "squaredcos_cap_v2": 余弦调度（更平滑）
        
        use_kl: 是否使用 KL 散度作为损失（而非 MSE）
        
        sigma_small: 如果不学习方差，是否使用较小的固定方差
        
        predict_xstart: 模型预测类型
            - False: 预测噪声 ε (更常用)
            - True: 直接预测原始数据 x_0
        
        learn_sigma: 是否学习方差参数
            - True: 模型同时输出均值和方差
            - False: 使用固定方差
        
        rescale_learned_sigmas: 是否重缩放学习的方差
        
        diffusion_steps: 总扩散步数，默认 1000
    
    返回:
        SpacedDiffusion: 配置好的扩散模型对象
    
    示例:
        # 训练时使用所有 1000 步
        diffusion = create_diffusion("")
        
        # 推理时使用 250 步 (DDPM 采样)
        diffusion = create_diffusion("250")
        
        # 推理时使用 50 步 DDIM 采样
        diffusion = create_diffusion("ddim50")
    """
    # 获取噪声调度 (β 序列)
    betas = gd.get_named_beta_schedule(noise_schedule, diffusion_steps)
    
    # 确定损失类型
    if use_kl:
        # 使用 KL 散度损失（变分下界）
        loss_type = gd.LossType.RESCALED_KL
    elif rescale_learned_sigmas:
        # 使用重缩放的 MSE 损失
        loss_type = gd.LossType.RESCALED_MSE
    else:
        # 使用标准 MSE 损失（最常用）
        loss_type = gd.LossType.MSE
    
    # 处理时间步重采样设置
    if timestep_respacing is None or timestep_respacing == "":
        # 使用所有步骤
        timestep_respacing = [diffusion_steps]
    
    return SpacedDiffusion(
        # 选择要使用的时间步子集
        use_timesteps=space_timesteps(diffusion_steps, timestep_respacing),
        betas=betas,
        # 模型均值类型：预测噪声 ε 或原始数据 x_0
        model_mean_type=(
            gd.ModelMeanType.EPSILON if not predict_xstart else gd.ModelMeanType.START_X
        ),
        # 模型方差类型
        model_var_type=(
            (
                gd.ModelVarType.FIXED_LARGE  # 固定大方差
                if not sigma_small
                else gd.ModelVarType.FIXED_SMALL  # 固定小方差
            )
            if not learn_sigma
            else gd.ModelVarType.LEARNED_RANGE  # 学习方差范围
        ),
        loss_type=loss_type
    )
