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
高斯扩散模型核心实现
=============================================================================

本模块实现了 DDPM (Denoising Diffusion Probabilistic Models) 的核心逻辑。

扩散模型数学基础:
-----------------

1. 前向过程 (加噪过程):
   q(x_t | x_{t-1}) = N(x_t; √(1-β_t) * x_{t-1}, β_t * I)
   
   可以直接从 x_0 采样:
   q(x_t | x_0) = N(x_t; √ᾱ_t * x_0, (1-ᾱ_t) * I)
   
   其中:
   - α_t = 1 - β_t
   - ᾱ_t = ∏_{s=1}^t α_s (累积乘积)

2. 反向过程 (去噪过程):
   p(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), Σ_θ(x_t, t))
   
   后验分布 (已知 x_0 和 x_t):
   q(x_{t-1} | x_t, x_0) = N(x_{t-1}; μ̃_t, β̃_t * I)
   
   其中:
   - μ̃_t = (√ᾱ_{t-1} * β_t * x_0 + √α_t * (1-ᾱ_{t-1}) * x_t) / (1-ᾱ_t)
   - β̃_t = (1-ᾱ_{t-1}) * β_t / (1-ᾱ_t)

3. 训练目标:
   - 预测噪声 ε: L = E[||ε - ε_θ(x_t, t)||²]
   - 预测 x_0: L = E[||x_0 - x_θ(x_t, t)||²]
   - 变分下界: L_VLB = E[KL(q(x_{t-1}|x_t,x_0) || p_θ(x_{t-1}|x_t))]

主要类:
------
- GaussianDiffusion: 高斯扩散模型的完整实现

关键方法:
---------
- q_sample: 前向扩散采样
- p_sample: 单步反向采样 (DDPM)
- ddim_sample: 单步 DDIM 采样
- training_losses: 计算训练损失

=============================================================================
"""


import math
import numpy as np
import torch as th
import enum

from .diffusion_utils import discretized_gaussian_log_likelihood, normal_kl


def mean_flat(tensor):
    """
    计算除 batch 维度外所有维度的均值
    
    参数:
        tensor: 输入张量 [B, ...]
    
    返回:
        均值张量 [B]
    """
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


#################################################################################
#                             枚举类型定义                                         #
#################################################################################

class ModelMeanType(enum.Enum):
    """
    模型预测类型枚举
    
    定义模型输出的含义:
    - PREVIOUS_X: 模型预测 x_{t-1}
    - START_X: 模型预测 x_0
    - EPSILON: 模型预测噪声 ε（最常用）
    """
    PREVIOUS_X = enum.auto()  # 预测 x_{t-1}
    START_X = enum.auto()     # 预测 x_0
    EPSILON = enum.auto()     # 预测噪声 ε


class ModelVarType(enum.Enum):
    """
    模型方差类型枚举
    
    定义如何处理反向过程的方差:
    - LEARNED: 完全学习方差
    - FIXED_SMALL: 使用固定的小方差 β̃_t
    - FIXED_LARGE: 使用固定的大方差 β_t
    - LEARNED_RANGE: 学习 FIXED_SMALL 和 FIXED_LARGE 之间的插值系数
    """
    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()


class LossType(enum.Enum):
    """
    损失函数类型枚举
    
    - MSE: 均方误差损失
    - RESCALED_MSE: 重缩放的 MSE 损失
    - KL: KL 散度损失（变分下界）
    - RESCALED_KL: 重缩放的 KL 散度
    """
    MSE = enum.auto()
    RESCALED_MSE = enum.auto()
    KL = enum.auto()
    RESCALED_KL = enum.auto()

    def is_vb(self):
        """判断是否为变分下界损失"""
        return self == LossType.KL or self == LossType.RESCALED_KL


#################################################################################
#                             噪声调度函数                                         #
#################################################################################

def _warmup_beta(beta_start, beta_end, num_diffusion_timesteps, warmup_frac):
    """
    预热 beta 调度
    
    前 warmup_frac 比例的步数使用线性预热，之后使用 beta_end
    """
    betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    warmup_time = int(num_diffusion_timesteps * warmup_frac)
    betas[:warmup_time] = np.linspace(beta_start, beta_end, warmup_time, dtype=np.float64)
    return betas


def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    """
    获取 beta 调度（旧 API，已弃用）
    
    参数:
        beta_schedule: 调度类型
            - "quad": 二次方调度
            - "linear": 线性调度
            - "warmup10": 10% 预热
            - "warmup50": 50% 预热
            - "const": 常数
            - "jsd": Jensen-Shannon 散度调度
        beta_start: 起始 β
        beta_end: 结束 β
        num_diffusion_timesteps: 总步数
    
    返回:
        betas: β 序列 [T]
    """
    if beta_schedule == "quad":
        # 二次方调度：β 平方根线性增加
        betas = (
            np.linspace(
                beta_start ** 0.5,
                beta_end ** 0.5,
                num_diffusion_timesteps,
                dtype=np.float64,
            )
            ** 2
        )
    elif beta_schedule == "linear":
        # 线性调度
        betas = np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "warmup10":
        betas = _warmup_beta(beta_start, beta_end, num_diffusion_timesteps, 0.1)
    elif beta_schedule == "warmup50":
        betas = _warmup_beta(beta_start, beta_end, num_diffusion_timesteps, 0.5)
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":
        # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    """
    获取预定义的 beta 调度
    
    这是推荐使用的 API，提供在不同步数下行为一致的调度
    
    参数:
        schedule_name: 调度名称
            - "linear": 线性调度（来自 Ho et al.）
            - "squaredcos_cap_v2": 余弦调度（更平滑）
        num_diffusion_timesteps: 总步数
    
    返回:
        betas: β 序列 [T]
    """
    if schedule_name == "linear":
        # 线性调度，来自 Ho et al.，扩展到任意步数
        scale = 1000 / num_diffusion_timesteps
        return get_beta_schedule(
            "linear",
            beta_start=scale * 0.0001,
            beta_end=scale * 0.02,
            num_diffusion_timesteps=num_diffusion_timesteps,
        )
    elif schedule_name == "squaredcos_cap_v2":
        # 余弦调度，更平滑的噪声添加
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    根据 ᾱ_t 函数创建 beta 调度
    
    给定 ᾱ_t 的累积乘积函数，反推出每一步的 β_t
    
    参数:
        num_diffusion_timesteps: 总步数
        alpha_bar: 函数，接收 t ∈ [0, 1]，返回 ᾱ_t
        max_beta: β 的最大值（避免数值问题）
    
    返回:
        betas: β 序列 [T]
    
    推导:
        α_t = 1 - β_t
        ᾱ_t = ∏_{s=1}^t α_s
        因此: β_t = 1 - ᾱ_t / ᾱ_{t-1}
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


#################################################################################
#                             高斯扩散模型主类                                      #
#################################################################################

class GaussianDiffusion:
    """
    高斯扩散模型
    
    实现 DDPM 的核心训练和采样逻辑
    
    参数:
        betas: β 序列 [T]，控制每步添加的噪声量
        model_mean_type: 模型预测类型 (ModelMeanType)
        model_var_type: 方差处理类型 (ModelVarType)
        loss_type: 损失函数类型 (LossType)
    
    主要属性:
        num_timesteps: 总步数 T
        alphas_cumprod: ᾱ_t = ∏_{s=1}^t (1-β_s)
        sqrt_alphas_cumprod: √ᾱ_t，用于 q(x_t|x_0) 的均值
        sqrt_one_minus_alphas_cumprod: √(1-ᾱ_t)，用于 q(x_t|x_0) 的标准差
        posterior_mean_coef1, posterior_mean_coef2: q(x_{t-1}|x_t,x_0) 均值系数
        posterior_variance: q(x_{t-1}|x_t,x_0) 的方差 β̃_t
    """

    def __init__(
        self,
        *,
        betas,
        model_mean_type,
        model_var_type,
        loss_type
    ):
        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type
        self.loss_type = loss_type

        # 使用 float64 保证精度
        betas = np.array(betas, dtype=np.float64)
        self.betas = betas
        assert len(betas.shape) == 1, "betas must be 1-D"
        assert (betas > 0).all() and (betas <= 1).all()

        self.num_timesteps = int(betas.shape[0])

        # ========== 计算各种 alpha 系数 ==========
        alphas = 1.0 - betas
        # ᾱ_t: alpha 的累积乘积
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        # ᾱ_{t-1}: 用于计算后验
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        # ᾱ_{t+1}: 用于 DDIM 反向
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)
        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        # ========== q(x_t | x_0) 的计算系数 ==========
        # x_t = √ᾱ_t * x_0 + √(1-ᾱ_t) * ε
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # ========== q(x_{t-1} | x_t, x_0) 后验分布的系数 ==========
        # 后验方差: β̃_t = β_t * (1-ᾱ_{t-1}) / (1-ᾱ_t)
        self.posterior_variance = (
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # 对数方差（裁剪以避免 t=0 时的问题）
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        ) if len(self.posterior_variance) > 1 else np.array([])

        # 后验均值系数:
        # μ̃_t = coef1 * x_0 + coef2 * x_t
        # coef1 = √ᾱ_{t-1} * β_t / (1-ᾱ_t)
        self.posterior_mean_coef1 = (
            betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # coef2 = √α_t * (1-ᾱ_{t-1}) / (1-ᾱ_t)
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        )

    def q_mean_variance(self, x_start, t):
        """
        获取 q(x_t | x_0) 的均值和方差
        
        参数:
            x_start: x_0，原始数据 [N, C, ...]
            t: 时间步 [N]
        
        返回:
            mean: 均值 = √ᾱ_t * x_0
            variance: 方差 = 1 - ᾱ_t
            log_variance: 对数方差
        """
        mean = _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        variance = _extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = _extract_into_tensor(self.log_one_minus_alphas_cumprod, t, x_start.shape)
        return mean, variance, log_variance

    def q_sample(self, x_start, t, noise=None):
        """
        前向扩散采样: 从 q(x_t | x_0) 采样
        
        x_t = √ᾱ_t * x_0 + √(1-ᾱ_t) * ε
        
        参数:
            x_start: x_0，原始数据
            t: 时间步
            noise: 可选的预生成噪声
        
        返回:
            x_t: 加噪后的数据
        """
        if noise is None:
            noise = th.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """
        计算后验分布 q(x_{t-1} | x_t, x_0) 的均值和方差
        
        这是真实的后验分布（已知 x_0 和 x_t）
        
        参数:
            x_start: x_0
            x_t: 当前噪声数据
            t: 时间步
        
        返回:
            posterior_mean: 后验均值
            posterior_variance: 后验方差
            posterior_log_variance_clipped: 裁剪后的对数方差
        """
        assert x_start.shape == x_t.shape
        # μ̃_t = coef1 * x_0 + coef2 * x_t
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = _extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, model, x, t, clip_denoised=True, denoised_fn=None, model_kwargs=None):
        """
        计算模型预测的 p(x_{t-1} | x_t) 的均值和方差
        
        参数:
            model: 去噪模型
            x: x_t，当前噪声数据
            t: 时间步
            clip_denoised: 是否将预测的 x_0 裁剪到 [-1, 1]
            denoised_fn: 可选的后处理函数
            model_kwargs: 传递给模型的额外参数
        
        返回:
            dict:
                - 'mean': 模型预测的均值
                - 'variance': 模型预测的方差
                - 'log_variance': 对数方差
                - 'pred_xstart': 预测的 x_0
                - 'extra': 模型的额外输出
        """
        if model_kwargs is None:
            model_kwargs = {}

        B, C = x.shape[:2]
        assert t.shape == (B,)
        
        # 模型前向传播
        model_output = model(x, t, **model_kwargs)
        if isinstance(model_output, tuple):
            model_output, extra = model_output
        else:
            extra = None

        # ========== 处理方差预测 ==========
        if self.model_var_type in [ModelVarType.LEARNED, ModelVarType.LEARNED_RANGE]:
            # 模型同时输出均值和方差
            assert model_output.shape == (B, C * 2, *x.shape[2:])
            model_output, model_var_values = th.split(model_output, C, dim=1)
            
            # LEARNED_RANGE: 在最小方差和最大方差之间插值
            min_log = _extract_into_tensor(self.posterior_log_variance_clipped, t, x.shape)
            max_log = _extract_into_tensor(np.log(self.betas), t, x.shape)
            # model_var_values 在 [-1, 1]，映射到 [min_var, max_var]
            frac = (model_var_values + 1) / 2
            model_log_variance = frac * max_log + (1 - frac) * min_log
            model_variance = th.exp(model_log_variance)
        else:
            # 使用固定方差
            model_variance, model_log_variance = {
                ModelVarType.FIXED_LARGE: (
                    np.append(self.posterior_variance[1], self.betas[1:]),
                    np.log(np.append(self.posterior_variance[1], self.betas[1:])),
                ),
                ModelVarType.FIXED_SMALL: (
                    self.posterior_variance,
                    self.posterior_log_variance_clipped,
                ),
            }[self.model_var_type]
            model_variance = _extract_into_tensor(model_variance, t, x.shape)
            model_log_variance = _extract_into_tensor(model_log_variance, t, x.shape)

        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x

        # ========== 从模型输出恢复 x_0 ==========
        if self.model_mean_type == ModelMeanType.START_X:
            # 模型直接预测 x_0
            pred_xstart = process_xstart(model_output)
        else:
            # 模型预测噪声 ε，通过公式恢复 x_0
            # x_0 = (x_t - √(1-ᾱ_t) * ε) / √ᾱ_t
            pred_xstart = process_xstart(
                self._predict_xstart_from_eps(x_t=x, t=t, eps=model_output)
            )
        
        # 使用 q(x_{t-1} | x_t, x_0) 的公式计算均值
        model_mean, _, _ = self.q_posterior_mean_variance(x_start=pred_xstart, x_t=x, t=t)

        assert model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
            "extra": extra,
        }

    def _predict_xstart_from_eps(self, x_t, t, eps):
        """
        从噪声预测恢复 x_0
        
        公式: x_0 = (x_t - √(1-ᾱ_t) * ε) / √ᾱ_t
             = √(1/ᾱ_t) * x_t - √(1/ᾱ_t - 1) * ε
        """
        assert x_t.shape == eps.shape
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        """
        从 x_0 预测计算对应的噪声
        
        公式: ε = (x_t - √ᾱ_t * x_0) / √(1-ᾱ_t)
             = (√(1/ᾱ_t) * x_t - x_0) / √(1/ᾱ_t - 1)
        """
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - pred_xstart
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def condition_mean(self, cond_fn, p_mean_var, x, t, model_kwargs=None):
        """
        使用条件函数调整均值（用于 classifier guidance）
        
        new_mean = mean + variance * ∇_x log p(y|x)
        """
        gradient = cond_fn(x, t, **model_kwargs)
        new_mean = p_mean_var["mean"].float() + p_mean_var["variance"] * gradient.float()
        return new_mean

    def condition_score(self, cond_fn, p_mean_var, x, t, model_kwargs=None):
        """
        使用条件函数调整分数（用于 classifier-free guidance）
        
        调整预测的噪声 ε：ε_new = ε - √(1-ᾱ_t) * ∇_x log p(y|x)
        """
        alpha_bar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)

        eps = self._predict_eps_from_xstart(x, t, p_mean_var["pred_xstart"])
        eps = eps - (1 - alpha_bar).sqrt() * cond_fn(x, t, **model_kwargs)

        out = p_mean_var.copy()
        out["pred_xstart"] = self._predict_xstart_from_eps(x, t, eps)
        out["mean"], _, _ = self.q_posterior_mean_variance(x_start=out["pred_xstart"], x_t=x, t=t)
        return out

    def p_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
    ):
        """
        DDPM 单步采样: 从 p(x_{t-1} | x_t) 采样
        
        x_{t-1} = μ + σ * z, 其中 z ~ N(0, I)
        
        参数:
            model: 去噪模型
            x: x_t，当前状态
            t: 时间步
            clip_denoised: 是否裁剪 x_0 预测
            denoised_fn: 后处理函数
            cond_fn: 条件函数（用于 guidance）
            model_kwargs: 模型额外参数
        
        返回:
            dict:
                - 'sample': 采样结果 x_{t-1}
                - 'pred_xstart': 预测的 x_0
        """
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        noise = th.randn_like(x)
        
        # t=0 时不添加噪声
        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )
        
        # 应用条件函数
        if cond_fn is not None:
            out["mean"] = self.condition_mean(cond_fn, out, x, t, model_kwargs=model_kwargs)
        
        # 采样: x_{t-1} = μ + σ * z
        sample = out["mean"] + nonzero_mask * th.exp(0.5 * out["log_variance"]) * noise
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}

    def p_sample_loop(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
    ):
        """
        DDPM 完整采样循环: 从纯噪声生成样本
        
        从 x_T ~ N(0, I) 开始，逐步采样直到 x_0
        
        参数:
            model: 去噪模型
            shape: 生成样本的形状 (N, C, H, W)
            noise: 可选的初始噪声
            clip_denoised: 是否裁剪
            denoised_fn: 后处理函数
            cond_fn: 条件函数
            model_kwargs: 模型额外参数
            device: 计算设备
            progress: 是否显示进度条
        
        返回:
            最终采样结果 x_0
        """
        final = None
        for sample in self.p_sample_loop_progressive(
            model,
            shape,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
        ):
            final = sample
        return final["sample"]

    def p_sample_loop_progressive(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
    ):
        """
        DDPM 采样循环生成器
        
        与 p_sample_loop 相同，但作为生成器，在每个时间步 yield 中间结果
        """
        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        
        # 初始化为纯噪声
        if noise is not None:
            img = noise
        else:
            img = th.randn(*shape, device=device)
        
        # 从 T-1 到 0 逆序遍历
        indices = list(range(self.num_timesteps))[::-1]

        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices)

        for i in indices:
            t = th.tensor([i] * shape[0], device=device)
            with th.no_grad():
                out = self.p_sample(
                    model,
                    img,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                )
                yield out
                img = out["sample"]

    def ddim_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        eta=0.0,
    ):
        """
        DDIM 单步采样
        
        DDIM 允许确定性采样（eta=0）或随机采样（eta>0）
        
        公式:
        x_{t-1} = √ᾱ_{t-1} * x_0_pred + √(1-ᾱ_{t-1}-σ²) * ε_pred + σ * z
        
        其中 σ = η * √((1-ᾱ_{t-1})/(1-ᾱ_t)) * √(1-ᾱ_t/ᾱ_{t-1})
        
        参数:
            eta: 控制随机性，0 为确定性，1 为 DDPM
        """
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        if cond_fn is not None:
            out = self.condition_score(cond_fn, out, x, t, model_kwargs=model_kwargs)

        # 计算噪声预测（即使模型预测 x_0）
        eps = self._predict_eps_from_xstart(x, t, out["pred_xstart"])

        alpha_bar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
        alpha_bar_prev = _extract_into_tensor(self.alphas_cumprod_prev, t, x.shape)
        
        # DDIM 的 σ
        sigma = (
            eta
            * th.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar))
            * th.sqrt(1 - alpha_bar / alpha_bar_prev)
        )
        
        # DDIM 采样公式
        noise = th.randn_like(x)
        mean_pred = (
            out["pred_xstart"] * th.sqrt(alpha_bar_prev)
            + th.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps
        )
        
        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )
        sample = mean_pred + nonzero_mask * sigma * noise
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}

    def ddim_reverse_sample(
        self,
        model,
        x,
        t,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        eta=0.0,
    ):
        """
        DDIM 反向采样: 从 x_t 采样 x_{t+1}
        
        用于图像编辑等任务，将真实图像编码到噪声空间
        
        注意: 仅支持 eta=0（确定性）
        """
        assert eta == 0.0, "Reverse ODE only for deterministic path"
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        if cond_fn is not None:
            out = self.condition_score(cond_fn, out, x, t, model_kwargs=model_kwargs)
            
        eps = (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
            - out["pred_xstart"]
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x.shape)
        alpha_bar_next = _extract_into_tensor(self.alphas_cumprod_next, t, x.shape)

        # 反向 DDIM
        mean_pred = out["pred_xstart"] * th.sqrt(alpha_bar_next) + th.sqrt(1 - alpha_bar_next) * eps

        return {"sample": mean_pred, "pred_xstart": out["pred_xstart"]}

    def ddim_sample_loop(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        eta=0.0,
    ):
        """
        DDIM 完整采样循环
        """
        final = None
        for sample in self.ddim_sample_loop_progressive(
            model,
            shape,
            noise=noise,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            cond_fn=cond_fn,
            model_kwargs=model_kwargs,
            device=device,
            progress=progress,
            eta=eta,
        ):
            final = sample
        return final["sample"]

    def ddim_sample_loop_progressive(
        self,
        model,
        shape,
        noise=None,
        clip_denoised=True,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        device=None,
        progress=False,
        eta=0.0,
    ):
        """
        DDIM 采样循环生成器
        """
        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        if noise is not None:
            img = noise
        else:
            img = th.randn(*shape, device=device)
        indices = list(range(self.num_timesteps))[::-1]

        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices)

        for i in indices:
            t = th.tensor([i] * shape[0], device=device)
            with th.no_grad():
                out = self.ddim_sample(
                    model,
                    img,
                    t,
                    clip_denoised=clip_denoised,
                    denoised_fn=denoised_fn,
                    cond_fn=cond_fn,
                    model_kwargs=model_kwargs,
                    eta=eta,
                )
                yield out
                img = out["sample"]

    def _vb_terms_bpd(
            self, model, x_start, x_t, t, clip_denoised=True, model_kwargs=None
    ):
        """
        计算变分下界的单个时间步项
        
        返回 KL 散度或负对数似然（以 bits-per-dim 为单位）
        """
        true_mean, _, true_log_variance_clipped = self.q_posterior_mean_variance(
            x_start=x_start, x_t=x_t, t=t
        )
        out = self.p_mean_variance(
            model, x_t, t, clip_denoised=clip_denoised, model_kwargs=model_kwargs
        )
        kl = normal_kl(
            true_mean, true_log_variance_clipped, out["mean"], out["log_variance"]
        )
        kl = mean_flat(kl) / np.log(2.0)

        decoder_nll = -discretized_gaussian_log_likelihood(
            x_start, means=out["mean"], log_scales=0.5 * out["log_variance"]
        )
        assert decoder_nll.shape == x_start.shape
        decoder_nll = mean_flat(decoder_nll) / np.log(2.0)

        # t=0 时返回 decoder NLL，否则返回 KL
        output = th.where((t == 0), decoder_nll, kl)
        return {"output": output, "pred_xstart": out["pred_xstart"]}

    def training_losses(self, model, x_start, t, model_kwargs=None, noise=None):
        """
        计算训练损失
        
        这是训练扩散模型的核心函数
        
        参数:
            model: 去噪模型
            x_start: x_0，原始数据
            t: 时间步
            model_kwargs: 模型额外参数
            noise: 可选的预生成噪声
        
        返回:
            dict:
                - 'loss': 主损失
                - 'mse': MSE 损失（如果使用）
                - 'vb': 变分下界损失（如果使用）
        """
        if model_kwargs is None:
            model_kwargs = {}
        if noise is None:
            noise = th.randn_like(x_start)
        
        # 前向扩散：从 x_0 采样 x_t
        x_t = self.q_sample(x_start, t, noise=noise)

        terms = {}

        if self.loss_type == LossType.KL or self.loss_type == LossType.RESCALED_KL:
            # 使用变分下界作为损失
            terms["loss"] = self._vb_terms_bpd(
                model=model,
                x_start=x_start,
                x_t=x_t,
                t=t,
                clip_denoised=False,
                model_kwargs=model_kwargs,
            )["output"]
            if self.loss_type == LossType.RESCALED_KL:
                terms["loss"] *= self.num_timesteps
                
        elif self.loss_type == LossType.MSE or self.loss_type == LossType.RESCALED_MSE:
            # 使用 MSE 损失
            model_output = model(x_t, t, **model_kwargs)

            # 处理学习方差的情况
            if self.model_var_type in [
                ModelVarType.LEARNED,
                ModelVarType.LEARNED_RANGE,
            ]:
                B, C = x_t.shape[:2]
                assert model_output.shape == (B, C * 2, *x_t.shape[2:])
                model_output, model_var_values = th.split(model_output, C, dim=1)
                
                # 方差预测使用 VLB 损失，但不影响均值预测
                frozen_out = th.cat([model_output.detach(), model_var_values], dim=1)
                terms["vb"] = self._vb_terms_bpd(
                    model=lambda *args, r=frozen_out: r,
                    x_start=x_start,
                    x_t=x_t,
                    t=t,
                    clip_denoised=False,
                )["output"]
                if self.loss_type == LossType.RESCALED_MSE:
                    terms["vb"] *= self.num_timesteps / 1000.0

            # 确定 MSE 的目标
            target = {
                ModelMeanType.PREVIOUS_X: self.q_posterior_mean_variance(
                    x_start=x_start, x_t=x_t, t=t
                )[0],
                ModelMeanType.START_X: x_start,
                ModelMeanType.EPSILON: noise,
            }[self.model_mean_type]
            
            assert model_output.shape == target.shape == x_start.shape
            terms["mse"] = mean_flat((target - model_output) ** 2)
            
            if "vb" in terms:
                terms["loss"] = terms["mse"] + terms["vb"]
            else:
                terms["loss"] = terms["mse"]
        else:
            raise NotImplementedError(self.loss_type)

        return terms

    def _prior_bpd(self, x_start):
        """
        计算先验 KL 散度项
        
        这是变分下界中不可优化的项，只依赖于编码器
        """
        batch_size = x_start.shape[0]
        t = th.tensor([self.num_timesteps - 1] * batch_size, device=x_start.device)
        qt_mean, _, qt_log_variance = self.q_mean_variance(x_start, t)
        kl_prior = normal_kl(
            mean1=qt_mean, logvar1=qt_log_variance, mean2=0.0, logvar2=0.0
        )
        return mean_flat(kl_prior) / np.log(2.0)

    def calc_bpd_loop(self, model, x_start, clip_denoised=True, model_kwargs=None):
        """
        计算完整的变分下界 (VLB)
        
        遍历所有时间步计算 VLB 的每一项
        
        返回:
            dict:
                - total_bpd: 总 VLB
                - prior_bpd: 先验项
                - vb: 每个时间步的 VLB
                - xstart_mse: 每个时间步的 x_0 MSE
                - mse: 每个时间步的 ε MSE
        """
        device = x_start.device
        batch_size = x_start.shape[0]

        vb = []
        xstart_mse = []
        mse = []
        
        for t in list(range(self.num_timesteps))[::-1]:
            t_batch = th.tensor([t] * batch_size, device=device)
            noise = th.randn_like(x_start)
            x_t = self.q_sample(x_start=x_start, t=t_batch, noise=noise)
            
            with th.no_grad():
                out = self._vb_terms_bpd(
                    model,
                    x_start=x_start,
                    x_t=x_t,
                    t=t_batch,
                    clip_denoised=clip_denoised,
                    model_kwargs=model_kwargs,
                )
            vb.append(out["output"])
            xstart_mse.append(mean_flat((out["pred_xstart"] - x_start) ** 2))
            eps = self._predict_eps_from_xstart(x_t, t_batch, out["pred_xstart"])
            mse.append(mean_flat((eps - noise) ** 2))

        vb = th.stack(vb, dim=1)
        xstart_mse = th.stack(xstart_mse, dim=1)
        mse = th.stack(mse, dim=1)

        prior_bpd = self._prior_bpd(x_start)
        total_bpd = vb.sum(dim=1) + prior_bpd
        
        return {
            "total_bpd": total_bpd,
            "prior_bpd": prior_bpd,
            "vb": vb,
            "xstart_mse": xstart_mse,
            "mse": mse,
        }


#################################################################################
#                             工具函数                                            #
#################################################################################

def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    从 1D numpy 数组中提取值，并广播到目标形状
    
    参数:
        arr: 1D numpy 数组，如 alphas_cumprod
        timesteps: 时间步索引张量
        broadcast_shape: 目标形状
    
    返回:
        提取并广播后的张量
    """
    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res + th.zeros(broadcast_shape, device=timesteps.device)
