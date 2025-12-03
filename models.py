# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

"""
=============================================================================
CDiT (Conditional Diffusion Transformer) 模型定义
=============================================================================

模型架构概述:
------------
CDiT 是一个基于 Transformer 的条件扩散模型，用于视觉世界模型任务。
核心思想是结合 DiT (Diffusion Transformer) 和条件生成机制。

主要组件:
--------
1. TimestepEmbedder: 将扩散时间步编码为向量
2. ActionEmbedder: 将动作 (x, y, yaw) 编码为向量
3. CDiTBlock: Transformer 块，包含自注意力和交叉注意力
4. FinalLayer: 输出层，将 Transformer 特征解码为图像 patch

条件机制:
--------
模型接收三种条件输入：
1. 扩散时间步 t: 当前去噪步骤
2. 目标动作 y: 目标位置和朝向 (x, y, yaw)
3. 上下文图像 x_cond: 历史观察帧

自适应层归一化 (adaLN-Zero):
--------------------------
- 使用条件信息调制 LayerNorm 的 scale 和 shift 参数
- 初始化时 gate 参数为 0，使模型初期行为类似残差网络
- 这种设计使训练更稳定

=============================================================================
"""

import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp  # 从 timm 库导入 ViT 组件


def modulate(x, shift, scale):
    """
    自适应层归一化的调制函数
    
    对归一化后的特征进行 scale 和 shift 变换:
    output = x * (1 + scale) + shift
    
    参数:
        x: 输入特征 [B, N, D]
        shift: 偏移量 [B, D]
        scale: 缩放量 [B, D]
    
    返回:
        调制后的特征 [B, N, D]
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


#################################################################################
#               时间步和动作的嵌入层                                              #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    时间步嵌入器
    
    将标量时间步转换为向量表示，使用正弦-余弦位置编码 + MLP
    
    流程:
    1. 使用正弦-余弦函数生成频率编码
    2. 通过 MLP 映射到目标维度
    
    参数:
        hidden_size: 输出向量维度
        frequency_embedding_size: 频率编码的维度
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        # 两层 MLP，中间使用 SiLU 激活函数
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),  # Swish 激活函数: x * sigmoid(x)
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        生成正弦-余弦时间步嵌入
        
        与 Transformer 位置编码类似，使用不同频率的正弦/余弦函数
        
        参数:
            t: 时间步张量 [N, 1] 或 [N]
            dim: 输出维度
            max_period: 控制最低频率，默认 10000
        
        返回:
            位置嵌入 [N, dim]
        
        原理:
        - 使用指数递减的频率: freq_i = exp(-log(max_period) * i / (dim/2))
        - 偶数维度使用 cos，奇数维度使用 sin
        - 高频分量捕捉细节，低频分量捕捉整体位置
        """
        # 参考: https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        # 计算频率: [0, 1, 2, ..., half-1] -> 指数递减
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        
        # t * freqs: [N, half]
        args = t.float() * freqs[None]
        
        # 拼接 cos 和 sin: [N, dim]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        
        # 如果维度是奇数，补零
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        """
        前向传播
        
        参数:
            t: 时间步 [N] 或 [N, 1]
        
        返回:
            时间步嵌入 [N, hidden_size]
        """
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class ActionEmbedder(nn.Module):
    """
    动作嵌入器
    
    将 (x, y, yaw) 动作向量编码为高维表示
    
    设计思路:
    - 分别对 x, y, yaw 使用独立的 TimestepEmbedder
    - 最后拼接成统一的动作表示
    - 这样可以独立学习每个维度的特征
    
    参数:
        hidden_size: 输出向量总维度
        frequency_embedding_size: 频率编码维度
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        # 将 hidden_size 分成三部分
        hsize = hidden_size // 3
        
        # 三个独立的嵌入器
        self.x_emb = TimestepEmbedder(hsize, frequency_embedding_size)      # x 坐标
        self.y_emb = TimestepEmbedder(hsize, frequency_embedding_size)      # y 坐标
        self.angle_emb = TimestepEmbedder(hidden_size - 2*hsize, frequency_embedding_size)  # 朝向角

    def forward(self, xya):
        """
        前向传播
        
        参数:
            xya: 动作向量 [N, 3]，包含 (x, y, yaw)
        
        返回:
            动作嵌入 [N, hidden_size]
        """
        # 分别编码 x, y, yaw，然后拼接
        return torch.cat([
            self.x_emb(xya[..., 0:1]),    # x 嵌入
            self.y_emb(xya[..., 1:2]),    # y 嵌入
            self.angle_emb(xya[..., 2:3]) # yaw 嵌入
        ], dim=-1)


#################################################################################
#                                 CDiT 核心模型                                   #
#################################################################################

class CDiTBlock(nn.Module):
    """
    CDiT Transformer 块
    
    使用自适应层归一化零初始化 (adaLN-Zero) 的条件 Transformer 块
    
    结构:
    1. Self-Attention: 对当前特征进行自注意力
    2. Cross-Attention: 当前特征 attend to 上下文图像特征
    3. FFN: 前馈神经网络
    
    每个子层都使用:
    - LayerNorm + adaLN 调制
    - 残差连接
    - Gate 机制（初始化为 0）
    
    参数:
        hidden_size: 隐藏层维度
        num_heads: 注意力头数
        mlp_ratio: FFN 隐藏层维度相对于 hidden_size 的比例
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        
        # ========== 自注意力层 ==========
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        
        # ========== 交叉注意力层 ==========
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm_cond = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.cttn = nn.MultiheadAttention(hidden_size, num_heads=num_heads, add_bias_kv=True, bias=True, batch_first=True, **block_kwargs)
        
        # ========== adaLN 调制层 ==========
        # 生成 11 个调制参数：
        # - Self-Attn: shift, scale, gate (3)
        # - Cross-Attn x_cond: shift, scale (2)
        # - Cross-Attn x: shift, scale, gate (3)
        # - FFN: shift, scale, gate (3)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 11 * hidden_size, bias=True)
        )

        # ========== 前馈网络 ==========
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")  # 近似 GELU，计算更快
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

    def forward(self, x, c, x_cond):
        """
        前向传播
        
        参数:
            x: 当前特征 [B, N, D]，N 是 patch 数量
            c: 条件向量 [B, D]，由时间步和动作嵌入组成
            x_cond: 上下文图像特征 [B, M, D]，M 是上下文 patch 数量
        
        返回:
            更新后的特征 [B, N, D]
        """
        # 计算所有调制参数
        shift_msa, scale_msa, gate_msa, \
        shift_ca_xcond, scale_ca_xcond, \
        shift_ca_x, scale_ca_x, gate_ca_x, \
        shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(11, dim=1)
        
        # 1. 自注意力 (Multi-head Self-Attention)
        # 残差连接 + 门控
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        
        # 2. 交叉注意力 (Cross-Attention)
        # Query: 当前特征 x
        # Key, Value: 上下文图像特征 x_cond
        x_cond_norm = modulate(self.norm_cond(x_cond), shift_ca_xcond, scale_ca_xcond)
        x = x + gate_ca_x.unsqueeze(1) * self.cttn(
            query=modulate(self.norm2(x), shift_ca_x, scale_ca_x),
            key=x_cond_norm,
            value=x_cond_norm,
            need_weights=False
        )[0]
        
        # 3. 前馈网络 (FFN)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm3(x), shift_mlp, scale_mlp))
        
        return x


class FinalLayer(nn.Module):
    """
    CDiT 的最终输出层
    
    将 Transformer 输出的特征解码为图像 patch
    
    结构:
    - adaLN 调制
    - 线性投影到 patch_size^2 * out_channels
    
    参数:
        hidden_size: 输入特征维度
        patch_size: 图像 patch 大小
        out_channels: 输出通道数（VAE 潜在空间通道 * 2，因为预测均值和方差）
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        
        # adaLN 只需要 shift 和 scale，不需要 gate
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        """
        前向传播
        
        参数:
            x: Transformer 输出特征 [B, N, D]
            c: 条件向量 [B, D]
        
        返回:
            图像 patch [B, N, patch_size^2 * out_channels]
        """
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class CDiT(nn.Module):
    """
    条件扩散 Transformer 主模型
    
    完整的 CDiT 模型，用于条件图像生成
    
    输入:
    - x: 噪声图像 [B, C, H, W]
    - t: 扩散时间步 [B]
    - y: 目标动作 [B, 3]
    - x_cond: 上下文图像 [B, num_cond, C, H, W]
    - rel_t: 相对时间 [B]
    
    输出:
    - 预测的噪声（或去噪图像）[B, out_C, H, W]
    
    参数:
        input_size: 输入图像尺寸（在潜在空间中）
        context_size: 上下文帧数量
        patch_size: patch 大小
        in_channels: 输入通道数
        hidden_size: Transformer 隐藏维度
        depth: Transformer 块数量
        num_heads: 注意力头数
        mlp_ratio: FFN 膨胀比例
        learn_sigma: 是否学习方差
    """
    def __init__(
        self,
        input_size=32,
        context_size=2,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        learn_sigma=True,
    ):
        super().__init__()
        self.context_size = context_size
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        
        # 输出通道：如果学习方差则是输入通道的 2 倍
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        
        # ========== 图像 Patch 嵌入 ==========
        # 将图像分割成 patch 并映射到隐藏维度
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        
        # ========== 条件嵌入器 ==========
        self.t_embedder = TimestepEmbedder(hidden_size)      # 扩散时间步嵌入
        self.y_embedder = ActionEmbedder(hidden_size)        # 动作嵌入
        self.time_embedder = TimestepEmbedder(hidden_size)   # 相对时间嵌入
        
        # ========== 位置编码 ==========
        # 可学习的位置编码
        # 包括上下文帧和目标帧的位置
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(
            torch.zeros(self.context_size + 1, num_patches, hidden_size),
            requires_grad=True
        ) # 形状为 (self.context_size + 1, num_patches, hidden_size)
        
        # ========== Transformer 主体 ==========
        self.blocks = nn.ModuleList([
            CDiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        ])
        
        # ========== 输出层 ==========
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        
        # 初始化权重
        self.initialize_weights()

    def initialize_weights(self):
        """
        权重初始化
        
        使用特定的初始化策略来稳定训练:
        1. Linear 层使用 Xavier 初始化
        2. 位置编码使用正态分布初始化
        3. adaLN 的输出层初始化为 0（零初始化策略）
        """
        # 基础初始化：所有 Linear 层使用 Xavier 初始化
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # 位置编码初始化
        nn.init.normal_(self.pos_embed, std=0.02)

        # Patch 嵌入层初始化（像 Linear 层一样初始化 Conv2d）
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # 动作嵌入器初始化
        nn.init.normal_(self.y_embedder.x_emb.mlp[0].weight, std=0.02)
        nn.init.normal_(self.y_embedder.x_emb.mlp[2].weight, std=0.02)
        nn.init.normal_(self.y_embedder.y_emb.mlp[0].weight, std=0.02)
        nn.init.normal_(self.y_embedder.y_emb.mlp[2].weight, std=0.02)
        nn.init.normal_(self.y_embedder.angle_emb.mlp[0].weight, std=0.02)
        nn.init.normal_(self.y_embedder.angle_emb.mlp[2].weight, std=0.02)

        # 时间步嵌入器初始化
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        nn.init.normal_(self.time_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embedder.mlp[2].weight, std=0.02)
            
        # ========== 关键：adaLN 层的零初始化 ==========
        # 这使得模型初始时相当于一个恒等映射（残差网络）
        # 有助于训练稳定性
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # 输出层也零初始化
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        将 patch 序列重组为图像
        
        逆 patch 操作：将 [B, N, P*P*C] 重组为 [B, C, H, W]
        
        参数:
            x: patch 序列 [B, N, patch_size^2 * out_channels]
               N = (H/patch_size) * (W/patch_size)
        
        返回:
            图像张量 [B, out_channels, H, W]
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)  # 假设图像是正方形
        assert h * w == x.shape[1]

        # 重塑为 [B, h, w, p, p, c]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        
        # 使用 einsum 重排维度
        # nhwpqc -> nchpwq -> [B, C, H, W]
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y, x_cond, rel_t):
        """
        前向传播
        
        参数:
            x: 噪声图像潜在表示 [B, C, H, W]
            t: 扩散时间步 [B] 或 [B, 1]
            y: 目标动作 [B, 3]
            x_cond: 上下文图像潜在表示 [B, num_cond, C, H, W]
            rel_t: 相对时间 [B] 或 [B, 1]
        
        返回:
            预测的噪声（如果 learn_sigma=True，则包含预测的方差）
            [B, out_channels, H, W]
        """
        # ========== 图像 Patch 嵌入 ==========
        # 当前帧（目标帧）嵌入 + 位置编码
        x = self.x_embedder(x) + self.pos_embed[self.context_size:]  # [1, N, D]
        
        # 上下文帧嵌入 + 位置编码
        # x_cond: [B, num_cond, C, H, W] -> [B, num_cond, N, D]
        x_cond = self.x_embedder(x_cond.flatten(0, 1)).unflatten(0, (x_cond.shape[0], x_cond.shape[1])) + self.pos_embed[:self.context_size]
        
        # 展平上下文的时间和空间维度: [B, num_cond * N, D]
        x_cond = x_cond.flatten(1, 2)
        
        # ========== 条件嵌入 ==========
        t = self.t_embedder(t[..., None])            # 扩散时间步嵌入 [B, D]
        y = self.y_embedder(y)                        # 动作嵌入 [B, D]
        time_emb = self.time_embedder(rel_t[..., None])  # 相对时间嵌入 [B, D]
        
        # 组合所有条件信息
        # 如果是无标签数据训练，不添加 y
        c = t + time_emb + y  # [B, D]

        # ========== Transformer 前向传播 ==========
        for block in self.blocks:
            x = block(x, c, x_cond)
        
        # ========== 输出层 ==========
        x = self.final_layer(x, c)  # [B, N, P*P*C]
        x = self.unpatchify(x)       # [B, C, H, W]
        
        return x


#################################################################################
#                   正弦-余弦位置编码函数（用于参考）                               #
#################################################################################
# 参考: https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    生成 2D 正弦-余弦位置编码
    
    参数:
        embed_dim: 嵌入维度
        grid_size: 网格大小（int）
        cls_token: 是否包含 CLS token
        extra_tokens: 额外 token 数量
    
    返回:
        位置编码 [grid_size*grid_size, embed_dim]
        或 [1+grid_size*grid_size, embed_dim]（包含 CLS token）
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w 在前
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    """
    从网格生成 2D 位置编码
    
    参数:
        embed_dim: 嵌入维度（必须是偶数）
        grid: 网格坐标 [2, 1, H, W]
    
    返回:
        位置编码 [H*W, embed_dim]
    """
    assert embed_dim % 2 == 0

    # 分别编码高度和宽度
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # [H*W, D/2]
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # [H*W, D/2]

    emb = np.concatenate([emb_h, emb_w], axis=1)  # [H*W, D]
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    生成 1D 正弦-余弦位置编码
    
    参数:
        embed_dim: 输出维度（必须是偶数）
        pos: 位置数组 [M]
    
    返回:
        位置编码 [M, embed_dim]
    """
    assert embed_dim % 2 == 0
    
    # 计算频率
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # [D/2]

    pos = pos.reshape(-1)  # [M]
    
    # 外积: [M, D/2]
    out = np.einsum('m,d->md', pos, omega)

    emb_sin = np.sin(out)  # [M, D/2]
    emb_cos = np.cos(out)  # [M, D/2]

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # [M, D]
    return emb


#################################################################################
#                                   CDiT 模型配置                                  #
#################################################################################

def CDiT_XL_2(**kwargs):
    """CDiT-XL/2: 超大模型，28 层，1152 维，16 头"""
    return CDiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)

def CDiT_L_2(**kwargs):
    """CDiT-L/2: 大模型，24 层，1024 维，16 头"""
    return CDiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)

def CDiT_B_2(**kwargs):
    """CDiT-B/2: 基础模型，12 层，768 维，12 头"""
    return CDiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)

def CDiT_S_2(**kwargs):
    """CDiT-S/2: 小模型，12 层，384 维，6 头"""
    return CDiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)


# 模型配置字典，用于根据名称创建模型
CDiT_models = {
    'CDiT-XL/2': CDiT_XL_2,  # ~675M 参数
    'CDiT-L/2':  CDiT_L_2,   # ~460M 参数
    'CDiT-B/2':  CDiT_B_2,   # ~130M 参数
    'CDiT-S/2':  CDiT_S_2    # ~33M 参数
}
