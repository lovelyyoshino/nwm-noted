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
时间步重采样模块
=============================================================================

本模块实现了扩散过程的时间步重采样功能，允许在推理时使用比训练时更少的步骤。

核心概念:
---------
原始扩散模型使用 T 步（如 1000 步）进行训练和采样。
但在推理时，我们可以只使用其中的子集（如 50 步）来加速采样。

时间步重采样方法:
----------------
1. 均匀采样: 从 T 步中均匀选择 N 步
2. DDIM 采样: 使用 DDIM 论文中的等间距采样
3. 分段采样: 不同阶段使用不同的采样密度

类:
---
- SpacedDiffusion: 支持时间步跳跃的扩散类
- _WrappedModel: 时间步映射的模型包装器

函数:
-----
- space_timesteps: 计算要使用的时间步子集

=============================================================================
"""

import numpy as np
import torch as th

from .gaussian_diffusion import GaussianDiffusion


def space_timesteps(num_timesteps, section_counts):
    """
    计算要使用的时间步子集
    
    从原始扩散过程中选择一部分时间步，用于加速采样。
    
    参数:
        num_timesteps: 原始扩散步数（如 1000）
        
        section_counts: 采样策略，可以是：
            - 整数列表 [10, 15, 20]: 将原始步数分成若干段，
              每段分别采样指定数量的步骤
            - 字符串 "10,15,20": 同上
            - 字符串 "ddimN": 使用 DDIM 论文的固定步长采样 N 步
    
    返回:
        set: 要使用的时间步集合
    
    示例:
        # 从 1000 步中采样 250 步（均匀分布）
        space_timesteps(1000, [250])
        
        # DDIM 50 步采样
        space_timesteps(1000, "ddim50")
        
        # 前 500 步采样 10 步，后 500 步采样 40 步
        space_timesteps(1000, [10, 40])
    """
    if isinstance(section_counts, str):
        # 处理 DDIM 格式: "ddimN"
        if section_counts.startswith("ddim"):
            desired_count = int(section_counts[len("ddim"):])
            # 寻找一个整数步长使得步数正好等于 desired_count
            for i in range(1, num_timesteps):
                if len(range(0, num_timesteps, i)) == desired_count:
                    return set(range(0, num_timesteps, i))
            raise ValueError(
                f"cannot create exactly {num_timesteps} steps with an integer stride"
            )
        # 处理逗号分隔格式: "10,15,20"
        section_counts = [int(x) for x in section_counts.split(",")]
    
    # 计算每段的基本大小
    size_per = num_timesteps // len(section_counts)
    extra = num_timesteps % len(section_counts)
    
    start_idx = 0
    all_steps = []
    
    for i, section_count in enumerate(section_counts):
        # 当前段的大小（前几段可能多分配一步）
        size = size_per + (1 if i < extra else 0)
        
        if size < section_count:
            raise ValueError(
                f"cannot divide section of {size} steps into {section_count}"
            )
        
        # 计算采样步长
        if section_count <= 1:
            frac_stride = 1
        else:
            frac_stride = (size - 1) / (section_count - 1)
        
        # 选择时间步
        cur_idx = 0.0
        taken_steps = []
        for _ in range(section_count):
            taken_steps.append(start_idx + round(cur_idx))
            cur_idx += frac_stride
        
        all_steps += taken_steps
        start_idx += size
    
    return set(all_steps)


class SpacedDiffusion(GaussianDiffusion):
    """
    支持时间步跳跃的扩散类
    
    继承自 GaussianDiffusion，但可以只使用原始扩散过程中的部分时间步。
    这对于加速采样非常有用。
    
    工作原理:
    ---------
    1. 从原始的 betas 序列中选择子集
    2. 重新计算选中时间步的 betas（保持相同的累积 alpha）
    3. 模型调用时自动映射时间步
    
    参数:
        use_timesteps: 要使用的时间步集合
        **kwargs: 传递给 GaussianDiffusion 的参数
    
    示例:
        # 创建只使用 250 步的扩散过程
        timesteps = space_timesteps(1000, [250])
        diffusion = SpacedDiffusion(use_timesteps=timesteps, betas=betas, ...)
    """

    def __init__(self, use_timesteps, **kwargs):
        self.use_timesteps = set(use_timesteps)
        self.timestep_map = []  # 新时间步到原始时间步的映射
        self.original_num_steps = len(kwargs["betas"])

        # 创建基础扩散过程以获取 alphas_cumprod
        base_diffusion = GaussianDiffusion(**kwargs)
        
        # 重新计算选中时间步的 betas
        # 关键: 保持 alpha_bar (累积 alpha) 不变
        last_alpha_cumprod = 1.0
        new_betas = []
        
        for i, alpha_cumprod in enumerate(base_diffusion.alphas_cumprod):
            if i in self.use_timesteps:
                # 计算新的 beta: 使得 alpha_bar 保持不变
                # new_alpha = alpha_cumprod / last_alpha_cumprod
                # new_beta = 1 - new_alpha
                new_betas.append(1 - alpha_cumprod / last_alpha_cumprod)
                last_alpha_cumprod = alpha_cumprod
                self.timestep_map.append(i)
        
        kwargs["betas"] = np.array(new_betas)
        super().__init__(**kwargs)

    def p_mean_variance(
        self, model, *args, **kwargs
    ):
        """计算反向过程的均值和方差（使用包装后的模型）"""
        return super().p_mean_variance(self._wrap_model(model), *args, **kwargs)

    def training_losses(
        self, model, *args, **kwargs
    ):
        """计算训练损失（使用包装后的模型）"""
        return super().training_losses(self._wrap_model(model), *args, **kwargs)

    def condition_mean(self, cond_fn, *args, **kwargs):
        """条件均值（用于 classifier guidance）"""
        return super().condition_mean(self._wrap_model(cond_fn), *args, **kwargs)

    def condition_score(self, cond_fn, *args, **kwargs):
        """条件分数（用于 classifier-free guidance）"""
        return super().condition_score(self._wrap_model(cond_fn), *args, **kwargs)

    def _wrap_model(self, model):
        """
        包装模型以处理时间步映射
        
        由于使用了时间步子集，模型接收的时间步需要映射回原始时间步
        """
        if isinstance(model, _WrappedModel):
            return model
        return _WrappedModel(
            model, self.timestep_map, self.original_num_steps
        )

    def _scale_timesteps(self, t):
        """时间步缩放（由包装模型处理）"""
        return t


class _WrappedModel:
    """
    模型包装器
    
    将新的时间步索引映射回原始时间步，再传递给模型
    
    这是必要的，因为：
    - 训练时模型学习了原始时间步 [0, 1000) 的嵌入
    - 推理时我们使用子集，如 [0, 250)
    - 需要将 [0, 250) 映射回原始的时间步
    
    参数:
        model: 原始模型
        timestep_map: 时间步映射表
        original_num_steps: 原始总步数
    """
    def __init__(self, model, timestep_map, original_num_steps):
        self.model = model
        self.timestep_map = timestep_map
        self.original_num_steps = original_num_steps

    def __call__(self, x, ts, **kwargs):
        """
        前向传播
        
        参数:
            x: 输入
            ts: 新的时间步索引
            **kwargs: 其他参数
        
        返回:
            模型输出
        """
        # 将时间步映射回原始值
        map_tensor = th.tensor(self.timestep_map, device=ts.device, dtype=ts.dtype)
        new_ts = map_tensor[ts]
        
        # 调用原始模型
        return self.model(x, new_ts, **kwargs)
