# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# NoMaD, GNM, ViNT: https://github.com/robodhruv/visualnav-transformer
# --------------------------------------------------------

"""
=============================================================================
NWM (Neural World Model) 训练脚本
=============================================================================

项目概述:
---------
这是一个基于扩散模型(Diffusion Model)的世界模型(World Model)训练脚本。
NWM 的目标是：给定当前观察图像和目标动作，预测未来的图像帧。

核心组件:
---------
1. CDiT (Conditional Diffusion Transformer): 条件扩散Transformer模型
   - 输入: 噪声图像、时间步、目标位置、上下文图像
   - 输出: 去噪后的预测图像

2. VAE (Variational AutoEncoder): 变分自编码器
   - 用于将图像压缩到潜在空间 (latent space)
   - 使用预训练的 Stable Diffusion VAE

3. Diffusion Process: 扩散过程
   - 前向过程: 逐步向图像添加噪声
   - 反向过程: 从噪声中恢复图像

训练流程:
---------
1. 加载上下文图像 (context images) 和目标图像 (goal images)
2. 通过 VAE 将图像编码到潜在空间
3. 对目标图像的潜在表示添加噪声
4. 训练 CDiT 模型预测噪声
5. 使用 EMA (指数移动平均) 维护模型权重的平滑版本

使用方法:
---------
python train.py --config config/your_config.yaml --epochs 300

=============================================================================
"""

from isolated_nwm_infer import model_forward_wrapper  # 导入模型前向传播包装器，用于评估
import torch

# TF32 加速设置：在 A100 等支持 TF32 的 GPU 上可以显著加速矩阵运算
# TF32 是一种 19 位浮点格式，在保持较好精度的同时提供更快的计算速度
torch.backends.cuda.matmul.allow_tf32 = True  # 允许 CUDA 矩阵乘法使用 TF32
torch.backends.cudnn.allow_tf32 = True        # 允许 cuDNN 使用 TF32

import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，适合服务器环境（无显示器）

from collections import OrderedDict  # 有序字典，用于 EMA 权重更新
from copy import deepcopy            # 深拷贝，用于创建 EMA 模型
from time import time                # 计时
import argparse                      # 命令行参数解析
import logging                       # 日志记录
import os                            # 文件系统操作
import matplotlib.pyplot as plt      # 绘图（用于可视化评估结果）
import yaml                          # YAML 配置文件解析


import torch.distributed as dist     # PyTorch 分布式训练
from torch.nn.parallel import DistributedDataParallel as DDP  # 分布式数据并行
from torch.utils.data import DataLoader, ConcatDataset        # 数据加载
from torch.utils.data.distributed import DistributedSampler   # 分布式采样器
from diffusers.models import AutoencoderKL  # Hugging Face 的 VAE 模型

from distributed import init_distributed  # 自定义分布式初始化函数
from models import CDiT_models            # CDiT 模型定义
from diffusion import create_diffusion    # 扩散过程创建函数
from datasets import TrainingDataset      # 训练数据集
from misc import transform                # 图像预处理变换

#################################################################################
#                             训练辅助函数                                        #
#################################################################################

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    更新 EMA (Exponential Moving Average) 模型的权重
    
    EMA 是一种常用的模型平滑技术：
    - 维护模型权重的指数移动平均值
    - 可以产生更稳定、泛化能力更强的模型
    - 在推理时通常使用 EMA 模型而非训练模型
    
    更新公式: ema_param = decay * ema_param + (1 - decay) * model_param
    
    参数:
        ema_model: EMA 模型
        model: 当前训练的模型
        decay: 衰减率，越大表示 EMA 更新越慢，默认 0.9999
    """
    # 获取 EMA 模型和当前模型的参数字典
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        # 处理 torch.compile 可能添加的前缀
        name = name.replace('_orig_mod.', '')
        # EMA 更新: new_ema = decay * old_ema + (1-decay) * current
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    设置模型所有参数的 requires_grad 属性
    
    参数:
        model: 目标模型
        flag: True 表示需要计算梯度，False 表示冻结参数
    """
    for p in model.parameters():
        p.requires_grad = flag


def cleanup():
    """
    清理分布式训练资源
    在训练结束时调用，销毁进程组
    """
    dist.destroy_process_group()


def create_logger(logging_dir):
    """
    创建日志记录器
    
    功能:
    - 在主进程 (rank 0) 创建真实的日志记录器
    - 在其他进程创建空日志记录器（避免重复输出）
    - 日志同时输出到控制台和文件
    
    参数:
        logging_dir: 日志文件保存目录
    
    返回:
        logger: 日志记录器对象
    """
    if dist.get_rank() == 0:  # 只在主进程创建真实的 logger
        logging.basicConfig(
            level=logging.INFO,
            # 格式: [蓝色时间戳] 消息内容
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            # 同时输出到控制台和文件
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # 其他进程使用空 logger
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger

#################################################################################
#                                  主训练循环                                      #
#################################################################################

def main(args):
    """
    NWM 模型训练主函数
    
    训练流程概述:
    1. 初始化分布式训练环境
    2. 加载配置文件
    3. 创建模型、优化器、数据集
    4. 训练循环：
       - 前向传播：编码图像 → 添加噪声 → 预测噪声
       - 反向传播：计算损失 → 更新权重
       - 定期保存检查点和评估
    """
    # 确保有可用的 GPU
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # ==================== 分布式训练初始化 ====================
    # 初始化 DDP (Distributed Data Parallel)
    _, rank, device, _ = init_distributed()
    
    # 为每个进程设置不同的随机种子，确保数据划分不同
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")
    
    # ==================== 配置文件加载 ====================
    # 首先加载默认评估配置
    with open("config/eval_config.yaml", "r") as f:
        default_config = yaml.safe_load(f)
    config = default_config
    
    # 然后加载用户指定的训练配置，覆盖默认配置
    with open(args.config, "r") as f:
        user_config = yaml.safe_load(f)
    config.update(user_config)
    
    # ==================== 实验目录设置 ====================
    # 创建实验结果目录
    os.makedirs(config['results_dir'], exist_ok=True)
    experiment_dir = f"{config['results_dir']}/{config['run_name']}"  # 实验文件夹
    checkpoint_dir = f"{experiment_dir}/checkpoints"  # 检查点保存文件夹
    
    if rank == 0:  # 只在主进程创建目录
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
    else:
        logger = create_logger(None)

    # ==================== 模型创建 ====================
    # 加载预训练的 VAE (Stable Diffusion 的 VAE)
    # VAE 用于将图像压缩到潜在空间，降低计算量，这个AutoencoderKL
    tokenizer = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-ema").to(device)
    
    # 计算潜在空间大小：VAE 将图像下采样 8 倍
    latent_size = config['image_size'] // 8
    assert config['image_size'] % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
    
    # 上下文帧数量（用作条件输入的历史帧数）
    num_cond = config['context_size']
    
    # 创建 CDiT 模型
    # context_size: 上下文帧数量
    # input_size: 潜在空间的空间尺寸
    # in_channels: 潜在空间的通道数（VAE 输出 4 通道）
    model = CDiT_models[config['model']](context_size=num_cond, input_size=latent_size, in_channels=4).to(device)
    
    # 创建 EMA 模型（深拷贝训练模型）
    # EMA 模型用于推理，不参与梯度计算
    ema = deepcopy(model).to(device)
    requires_grad(ema, False)  # 冻结 EMA 模型参数
    
    # ==================== 优化器设置 ====================
    # 使用 AdamW 优化器
    # 默认学习率 1e-4，无权重衰减
    lr = float(config.get('lr', 1e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)

    # 混合精度训练设置
    # bfloat16 可以加速训练同时保持数值稳定性
    bfloat_enable = bool(hasattr(args, 'bfloat16') and args.bfloat16)
    if bfloat_enable:
        scaler = torch.amp.GradScaler()  # 梯度缩放器，用于混合精度训练

    # ==================== 检查点恢复 ====================
    # 尝试加载已有的检查点
    latest_path = os.path.join(checkpoint_dir, "latest.pth.tar")
    print('Searching for model from ', checkpoint_dir)
    start_epoch = 0
    train_steps = 0
    
    if os.path.isfile(latest_path) or config.get('from_checkpoint', 0):
        # 防止同时存在 latest.pth.tar 和 from_checkpoint 配置
        if os.path.isfile(latest_path) and config.get('from_checkpoint', 0):
            raise ValueError("Resuming from checkpoint, this might override latest.pth.tar!!")
        
        # 确定要加载的检查点路径
        latest_path = latest_path if os.path.isfile(latest_path) else config.get('from_checkpoint', 0)
        print("Loading model from ", latest_path)
        latest_checkpoint = torch.load(latest_path, map_location=device, weights_only=False) 

        # 加载模型权重
        if "model" in latest_checkpoint:
            # 处理 torch.compile 可能添加的前缀
            model_ckp = {k.replace('_orig_mod.', ''):v for k,v in latest_checkpoint['model'].items()}
            res = model.load_state_dict(model_ckp, strict=True)
            print("Loading model weights", res)

            # 加载 EMA 模型权重
            model_ckp = {k.replace('_orig_mod.', ''):v for k,v in latest_checkpoint['ema'].items()}
            res = ema.load_state_dict(model_ckp, strict=True)
            print("Loading EMA model weights", res)
        else:
            # 如果没有保存的权重，初始化 EMA 为当前模型
            update_ema(ema, model, decay=0)

        # 加载优化器状态
        if "opt" in latest_checkpoint:
            opt_ckp = {k.replace('_orig_mod.', ''):v for k,v in latest_checkpoint['opt'].items()}
            opt.load_state_dict(opt_ckp)
            print("Loading optimizer params")
        
        # 恢复训练进度
        if "epoch" in latest_checkpoint:
            start_epoch = latest_checkpoint['epoch'] + 1
        
        if "train_steps" in latest_checkpoint:
            train_steps = latest_checkpoint["train_steps"]
        
        # 恢复梯度缩放器状态
        if "scaler" in latest_checkpoint:
            scaler.load_state_dict(latest_checkpoint["scaler"])
        
    # ==================== 模型编译和分布式包装 ====================
    # torch.compile 可以加速约 40%，但可能影响某些 PyTorch 版本的性能
    if args.torch_compile:
        model = torch.compile(model)
    
    # 使用 DDP 包装模型以支持分布式训练
    model = DDP(model, device_ids=[device])
    
    # 创建扩散过程
    # 默认使用 1000 步，线性噪声调度
    diffusion = create_diffusion(timestep_respacing="")
    logger.info(f"CDiT Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ==================== 数据集创建 ====================
    train_dataset = []
    test_dataset = []

    # 遍历配置中的所有数据集
    for dataset_name in config["datasets"]:
        data_config = config["datasets"][dataset_name]

        for data_split_type in ["train", "test"]:
            if data_split_type in data_config:
                    # 每个观察采样的目标数量
                    goals_per_obs = int(data_config["goals_per_obs"])
                    if data_split_type == 'test':
                        goals_per_obs = 4  # 测试时标准化为 4 个目标
                    
                    # 目标距离范围设置
                    if "distance" in data_config:
                        min_dist_cat=data_config["distance"]["min_dist_cat"]
                        max_dist_cat=data_config["distance"]["max_dist_cat"]
                    else:
                        min_dist_cat=config["distance"]["min_dist_cat"]
                        max_dist_cat=config["distance"]["max_dist_cat"]

                    # 轨迹预测长度
                    if "len_traj_pred" in data_config:
                        len_traj_pred=data_config["len_traj_pred"]
                    else:
                        len_traj_pred=config["len_traj_pred"]

                    # 创建数据集实例
                    dataset = TrainingDataset(
                        data_folder=data_config["data_folder"],      # 数据文件夹路径
                        data_split_folder=data_config[data_split_type],  # 数据划分文件夹
                        dataset_name=dataset_name,                    # 数据集名称
                        image_size=config["image_size"],              # 图像尺寸
                        min_dist_cat=min_dist_cat,                    # 最小目标距离
                        max_dist_cat=max_dist_cat,                    # 最大目标距离
                        len_traj_pred=len_traj_pred,                  # 轨迹预测长度
                        context_size=config["context_size"],          # 上下文大小
                        normalize=config["normalize"],                # 是否归一化
                        goals_per_obs=goals_per_obs,                  # 每观察的目标数
                        transform=transform,                          # 图像变换
                        predefined_index=None,                        # 预定义索引
                        traj_stride=1,                                # 轨迹步长
                    )
                    if data_split_type == "train":
                        train_dataset.append(dataset)
                    else:
                        test_dataset.append(dataset)
                    print(f"Dataset: {dataset_name} ({data_split_type}), size: {len(dataset)}")

    # 合并来自不同机器人/场景的数据集
    print(f"Combining {len(train_dataset)} datasets.")
    train_dataset = ConcatDataset(train_dataset)
    test_dataset = ConcatDataset(test_dataset)

    # 创建分布式采样器
    # 确保每个进程处理不同的数据子集
    sampler = DistributedSampler(
        train_dataset,
        num_replicas=dist.get_world_size(),  # 总进程数
        rank=rank,                            # 当前进程编号
        shuffle=True,                         # 打乱数据
        seed=args.global_seed
    )
    
    # 创建数据加载器
    loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],      # 每个进程的批次大小
        shuffle=False,                         # 使用 sampler，不需要 shuffle
        sampler=sampler,
        num_workers=config['num_workers'],    # 数据加载的工作进程数
        pin_memory=True,                      # 使用固定内存加速数据传输
        drop_last=True,                       # 丢弃不完整的最后一个批次
        persistent_workers=True               # 保持工作进程存活
    )
    logger.info(f"Dataset contains {len(train_dataset):,} images")

    # ==================== 训练准备 ====================
    model.train()  # 设置为训练模式（启用 dropout 等）
    ema.eval()     # EMA 模型始终保持评估模式

    # 监控变量
    log_steps = 0           # 日志间隔内的步数
    running_loss = 0        # 累积损失
    start_time = time()     # 计时起点

    logger.info(f"Training for {args.epochs} epochs...")
    
    # ==================== 训练循环 ====================
    for epoch in range(start_epoch, args.epochs):
        # 设置 epoch 确保每个 epoch 数据顺序不同
        sampler.set_epoch(epoch)
        logger.info(f"Beginning epoch {epoch}...")

        for x, y, rel_t in loader:
            """
            数据格式说明:
            x: 图像序列 [B, T, C, H, W]
               - B: 批次大小
               - T: 时间步数 = context_size + goals_per_obs
               - C, H, W: 通道、高度、宽度
            
            y: 目标位置 [B, goals_per_obs, 3]
               - 3 维: x, y, yaw (位置和朝向)
            
            rel_t: 相对时间 [B, goals_per_obs]
               - 目标帧相对当前帧的时间偏移
            """
            # 将数据移动到 GPU
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            rel_t = rel_t.to(device, non_blocking=True)
            
            # 混合精度训练上下文
            with torch.amp.autocast('cuda', enabled=bfloat_enable, dtype=torch.bfloat16):
                with torch.no_grad():
                    # ========== VAE 编码 ==========
                    # 将图像编码到潜在空间
                    B, T = x.shape[:2]
                    x = x.flatten(0,1)  # [B*T, C, H, W]
                    
                    # VAE 编码：图像 → 潜在表示
                    # mul_(0.18215) 是 Stable Diffusion 的标准缩放因子
                    x = tokenizer.encode(x).latent_dist.sample().mul_(0.18215)
                    x = x.unflatten(0, (B, T))  # [B, T, C, h, w]，其中 h, w = H/8, W/8（VAE 下采样 8 倍）
                
                # ========== 准备训练数据 ==========
                num_goals = T - num_cond  # 目标帧数量
                
                # x_start: 目标图像的潜在表示（模型需要预测的内容）
                x_start = x[:, num_cond:].flatten(0, 1)  # [B*num_goals, C, h, w]
                
                # x_cond: 上下文图像的潜在表示（作为条件输入）
                # 为每个目标复制上下文
                x_cond = x[:, :num_cond].unsqueeze(1).expand(B, num_goals, num_cond, x.shape[2], x.shape[3], x.shape[4]).flatten(0, 1)
                
                # 展平 batch 和 goals 维度
                y = y.flatten(0, 1)        # [B*num_goals, 3]
                rel_t = rel_t.flatten(0, 1)  # [B*num_goals]
                
                # ========== 扩散训练 ==========
                # 随机采样时间步
                t = torch.randint(0, diffusion.num_timesteps, (x_start.shape[0],), device=device)
                
                # 模型条件输入
                model_kwargs = dict(y=y, x_cond=x_cond, rel_t=rel_t)
                
                # 计算扩散损失
                # 内部流程：
                # 1. 对 x_start 添加噪声得到 x_t
                # 2. 模型预测噪声
                # 3. 计算预测噪声和真实噪声的 MSE
                loss_dict = diffusion.training_losses(model, x_start, t, model_kwargs)
                loss = loss_dict["loss"].mean()

            # ========== 反向传播和参数更新 ==========
            opt.zero_grad()
            
            if not bfloat_enable:
                # 标准反向传播
                loss.backward()
                opt.step()
            else:
                # 混合精度训练的反向传播
                scaler.scale(loss).backward()
                
                # 可选的梯度裁剪
                if config.get('grad_clip_val', 0) > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config['grad_clip_val'])
                
                scaler.step(opt)
                scaler.update()
            
            # 更新 EMA 模型
            update_ema(ema, model.module)

            # ========== 日志记录 ==========
            running_loss += loss.detach().item()
            log_steps += 1
            train_steps += 1
            
            if train_steps % args.log_every == 0:
                # 计算训练速度
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                samples_per_sec = dist.get_world_size()*x_cond.shape[0]*steps_per_sec
                
                # 跨进程同步损失值
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()
                
                logger.info(f"(step={train_steps:07d}) Train Loss: {avg_loss:.4f}, Train Steps/Sec: {steps_per_sec:.2f}, Samples/Sec: {samples_per_sec:.2f}")
                
                # 重置监控变量
                running_loss = 0
                log_steps = 0
                start_time = time()

            # ========== 保存检查点 ==========
            if train_steps % args.ckpt_every == 0 and train_steps > 0:
                if rank == 0:  # 只在主进程保存
                    checkpoint = {
                        "model": model.module.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "args": args,
                        "epoch": epoch,
                        "train_steps": train_steps
                    }
                    if bfloat_enable:
                        checkpoint.update({"scaler": scaler.state_dict()})
                    
                    # 保存最新检查点
                    checkpoint_path = f"{checkpoint_dir}/latest.pth.tar"
                    torch.save(checkpoint, checkpoint_path)
                    
                    # 每隔一定步数额外保存一个带编号的检查点
                    if train_steps % (10*args.ckpt_every) == 0 and train_steps > 0:
                        checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pth.tar"
                        torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")
            
            # ========== 模型评估 ==========
            if train_steps % args.eval_every == 0 and train_steps > 0:
                eval_start_time = time()
                save_dir = os.path.join(experiment_dir, str(train_steps))
                
                # 使用 EMA 模型进行评估
                sim_score = evaluate(ema, tokenizer, diffusion, test_dataset, rank, config["batch_size"], config["num_workers"], latent_size, device, save_dir, args.global_seed, bfloat_enable, num_cond)
                
                dist.barrier()  # 同步所有进程
                eval_end_time = time()
                eval_time = eval_end_time - eval_start_time
                logger.info(f"(step={train_steps:07d}) Perceptual Loss: {sim_score:.4f}, Eval Time: {eval_time:.2f}")

    # ==================== 训练结束 ====================
    model.eval()  # 切换到评估模式
    logger.info("Done!")
    cleanup()  # 清理分布式资源


@torch.no_grad
def evaluate(model, vae, diffusion, test_dataloaders, rank, batch_size, num_workers, latent_size, device, save_dir, seed, bfloat_enable, num_cond):
    """
    模型评估函数
    
    使用 DreamSim 感知相似度指标评估生成图像质量
    
    参数:
        model: 待评估的模型 (EMA 模型)
        vae: VAE 编码器/解码器
        diffusion: 扩散过程
        test_dataloaders: 测试数据集
        rank: 当前进程编号
        batch_size: 批次大小
        num_workers: 数据加载工作进程数
        latent_size: 潜在空间大小
        device: 计算设备
        save_dir: 结果保存目录
        seed: 随机种子
        bfloat_enable: 是否启用 bfloat16
        num_cond: 上下文帧数量
    
    返回:
        sim_score: 平均感知相似度分数（越低越好）
    """
    # 创建分布式采样器和数据加载器
    sampler = DistributedSampler(
        test_dataloaders,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=True,
        seed=seed
    )
    loader = DataLoader(
        test_dataloaders,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    # 加载 DreamSim 感知相似度模型
    from dreamsim import dreamsim
    eval_model, _ = dreamsim(pretrained=True)
    
    score = torch.tensor(0.).to(device)
    n_samples = torch.tensor(0).to(device)

    # 只运行一个批次进行快速评估
    for x, y, rel_t in loader:
        x = x.to(device)
        y = y.to(device)
        rel_t = rel_t.to(device).flatten(0, 1)
        
        with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
            B, T = x.shape[:2]
            num_goals = T - num_cond
            
            # 使用模型生成预测图像
            samples = model_forward_wrapper((model, diffusion, vae), x, y, num_timesteps=None, latent_size=latent_size, device=device, num_cond=num_cond, num_goals=num_goals, rel_t=rel_t)
            
            # 准备真实目标图像
            x_start_pixels = x[:, num_cond:].flatten(0, 1)
            x_cond_pixels = x[:, :num_cond].unsqueeze(1).expand(B, num_goals, num_cond, x.shape[2], x.shape[3], x.shape[4]).flatten(0, 1)
            
            # 将图像范围从 [-1, 1] 转换到 [0, 1]
            samples = samples * 0.5 + 0.5
            x_start_pixels = x_start_pixels * 0.5 + 0.5
            x_cond_pixels = x_cond_pixels * 0.5 + 0.5
            
            # 计算感知相似度
            res = eval_model(x_start_pixels, samples)
            score += res.sum()
            n_samples += len(res)
        break  # 只评估一个批次
    
    # 主进程保存可视化结果
    if rank == 0:
        os.makedirs(save_dir, exist_ok=True)
        for i in range(min(samples.shape[0], 10)):
            _, ax = plt.subplots(1,3,dpi=256)
            # 显示：上下文最后一帧、真实目标、预测结果
            ax[0].imshow((x_cond_pixels[i, -1].permute(1,2,0).cpu().numpy()*255).astype('uint8'))
            ax[1].imshow((x_start_pixels[i].permute(1,2,0).cpu().numpy()*255).astype('uint8'))
            ax[2].imshow((samples[i].permute(1,2,0).cpu().float().numpy()*255).astype('uint8'))
            plt.savefig(f'{save_dir}/{i}.png')
            plt.close()

    # 跨进程聚合评估结果
    dist.all_reduce(score)
    dist.all_reduce(n_samples)
    sim_score = score/n_samples
    return sim_score


def get_args_parser():
    """
    命令行参数解析器
    
    返回:
        parser: 参数解析器对象
    """
    parser = argparse.ArgumentParser()
    
    # 必需参数
    parser.add_argument("--config", type=str, required=True,
                        help="配置文件路径")
    
    # 训练参数
    parser.add_argument("--epochs", type=int, default=300,
                        help="训练轮数")
    parser.add_argument("--global-seed", type=int, default=0,
                        help="全局随机种子")
    
    # 日志和保存参数
    parser.add_argument("--log-every", type=int, default=100,
                        help="日志记录间隔（步数）")
    parser.add_argument("--ckpt-every", type=int, default=2000,
                        help="检查点保存间隔（步数）")
    parser.add_argument("--eval-every", type=int, default=5000,
                        help="评估间隔（步数）")
    
    # 性能优化参数
    parser.add_argument("--bfloat16", type=int, default=1,
                        help="是否使用 bfloat16 混合精度训练")
    parser.add_argument("--torch-compile", type=int, default=1,
                        help="是否使用 torch.compile 加速")
    
    return parser


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    main(args)
