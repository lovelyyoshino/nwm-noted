# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
=============================================================================
NWM 推理脚本
=============================================================================

本模块提供 NWM 模型的推理功能，用于:
1. 生成未来帧预测
2. 进行模型评估
3. 支持不同的评估模式（时间预测、滚动预测）

评估模式:
---------
1. Time 模式: 在固定时间点 (1s, 2s, 4s, 8s, 16s) 预测未来帧
2. Rollout 模式: 逐帧自回归预测，模拟连续视频生成

使用方法:
---------
python isolated_nwm_infer.py \
    --exp config/your_exp.yaml \
    --datasets go_stanford,recon \
    --eval_type time \
    --output_dir outputs/

=============================================================================
"""

from distributed import init_distributed  # 分布式初始化
import torch
# 启用 TF32 加速
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import yaml
import argparse
import os
import numpy as np

from diffusion import create_diffusion
from diffusers.models import AutoencoderKL

import misc
import distributed as dist
from models import CDiT_models
from datasets import EvalDataset
from PIL import Image


def save_image(output_file, img, unnormalize_img):
    """
    保存图像到文件
    
    参数:
        output_file: 输出文件路径
        img: 图像张量 [C, H, W]
        unnormalize_img: 是否进行反归一化
    """
    img = img.detach().cpu()
    if unnormalize_img:
        img = misc.unnormalize(img)
        
    img = img * 255
    img = img.byte()
    image = Image.fromarray(img.permute(1, 2, 0).numpy(), mode='RGB')
    image.save(output_file)
    
    
def get_dataset_eval(config, dataset_name, eval_type, predefined_index=True):
    """
    创建评估数据集
    
    参数:
        config: 配置字典
        dataset_name: 数据集名称
        eval_type: 评估类型 ('time' 或 'rollout')
        predefined_index: 是否使用预定义索引（确保可复现）
    
    返回:
        EvalDataset: 评估数据集对象
    """
    data_config = config["eval_datasets"][dataset_name]    
    
    if predefined_index:
        # 使用预定义的评估索引，确保评估可复现
        predefined_index = f"data_splits/{dataset_name}/test/{eval_type}.pkl"
    else:
        predefined_index = None
    
    dataset = EvalDataset(
        data_folder=data_config["data_folder"],
        data_split_folder=data_config["test"],
        dataset_name=dataset_name,
        image_size=config["image_size"],
        min_dist_cat=config["eval_distance"]["eval_min_dist_cat"],
        max_dist_cat=config["eval_distance"]["eval_max_dist_cat"],
        len_traj_pred=config["eval_len_traj_pred"],
        traj_stride=config["traj_stride"], 
        context_size=config["eval_context_size"],
        normalize=config["normalize"],
        transform=misc.transform,
        goals_per_obs=4,
        predefined_index=predefined_index,
        traj_names='traj_names.txt'
    )
    
    return dataset


@torch.no_grad()
def model_forward_wrapper(all_models, curr_obs, curr_delta, num_timesteps, latent_size, device, num_cond, num_goals=1, rel_t=None, progress=False):
    """
    模型前向传播包装器
    
    封装了完整的推理流程:
    1. 将观察图像编码到潜在空间
    2. 从噪声开始进行扩散采样
    3. 将潜在表示解码回图像空间
    
    参数:
        all_models: 模型元组 (model, diffusion, vae)
        curr_obs: 当前观察图像 [B, T, C, H, W]
        curr_delta: 目标动作/位置 [B, num_goals, 3]
        num_timesteps: 时间步数（用于计算相对时间）
        latent_size: 潜在空间大小
        device: 计算设备
        num_cond: 上下文帧数量
        num_goals: 目标数量
        rel_t: 相对时间（可选）
        progress: 是否显示进度条
    
    返回:
        samples: 生成的图像 [B*num_goals, C, H, W]
    """
    model, diffusion, vae = all_models
    x = curr_obs.to(device)
    y = curr_delta.to(device)

    with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
        B, T = x.shape[:2]

        # 如果没有提供相对时间，根据 num_timesteps 计算
        if rel_t is None:
            rel_t = (torch.ones(B) * (1. / 128.)).to(device)
            rel_t *= num_timesteps

        # ========== VAE 编码 ==========
        # 将图像编码到潜在空间
        x = x.flatten(0, 1)  # [B*T, C, H, W]
        x = vae.encode(x).latent_dist.sample().mul_(0.18215)  # VAE 编码
        x = x.unflatten(0, (B, T))  # [B, T, C, h, w]
        
        # 准备上下文图像（为每个目标复制）
        x_cond = x[:, :num_cond].unsqueeze(1).expand(
            B, num_goals, num_cond, x.shape[2], x.shape[3], x.shape[4]
        ).flatten(0, 1)  # [B*num_goals, num_cond, C, h, w]
        
        # 初始化随机噪声
        z = torch.randn(B * num_goals, 4, latent_size, latent_size, device=device)
        
        # 准备条件输入
        y = y.flatten(0, 1)  # [B*num_goals, 3]
        model_kwargs = dict(y=y, x_cond=x_cond, rel_t=rel_t)
        
        # ========== 扩散采样 ==========
        samples = diffusion.p_sample_loop(
            model.forward, 
            z.shape, 
            z, 
            clip_denoised=False, 
            model_kwargs=model_kwargs, 
            progress=progress, 
            device=device
        )
        
        # ========== VAE 解码 ==========
        samples = vae.decode(samples / 0.18215).sample
        
        # 裁剪到有效范围
        return torch.clip(samples, -1., 1.)


def generate_rollout(args, output_dir, rollout_fps, idxs, all_models, obs_image, gt_image, delta, num_cond, device):
    """
    生成滚动预测
    
    自回归地逐帧生成未来图像，每一步使用前一步的预测作为输入
    
    参数:
        args: 命令行参数
        output_dir: 输出目录
        rollout_fps: 输出帧率
        idxs: 样本索引
        all_models: 模型元组
        obs_image: 观察图像 [B, T, C, H, W]
        gt_image: 真实未来图像 [B, T, C, H, W]
        delta: 动作增量 [B, T, 3]
        num_cond: 上下文帧数
        device: 设备
    """
    # 根据输出帧率调整步长
    rollout_stride = args.input_fps // rollout_fps
    
    # 对 GT 图像和动作进行下采样
    gt_image = gt_image[:, rollout_stride-1::rollout_stride]
    delta = delta.unflatten(1, (-1, rollout_stride)).sum(2)  # 累积动作
    
    curr_obs = obs_image.clone().to(device)
    
    # 逐帧生成
    for i in range(gt_image.shape[1]):
        curr_delta = delta[:, i:i+1].to(device)
        
        if args.gt:
            # 使用真实图像（用于创建评估基准）
            x_pred_pixels = gt_image[:, i].clone().to(device)
        else:
            # 使用模型预测
            x_pred_pixels = model_forward_wrapper(
                all_models, curr_obs, curr_delta, rollout_stride, 
                args.latent_size, num_cond=num_cond, num_goals=1, device=device
            )

        # 更新观察窗口（滑动窗口）
        curr_obs = torch.cat((curr_obs, x_pred_pixels.unsqueeze(1)), dim=1)
        curr_obs = curr_obs[:, 1:]  # 移除最早的帧
        
        # 保存预测结果
        visualize_preds(output_dir, idxs, i, x_pred_pixels)


def generate_time(args, output_dir, idxs, all_models, obs_image, gt_output, delta, secs, num_cond, device):
    """
    生成时间点预测
    
    在指定的时间点 (1s, 2s, 4s, ...) 直接预测未来图像
    不使用自回归，每次都从当前观察直接预测
    
    参数:
        args: 命令行参数
        output_dir: 输出目录
        idxs: 样本索引
        all_models: 模型元组
        obs_image: 观察图像
        gt_output: 真实未来图像
        delta: 动作增量
        secs: 要预测的时间点（秒）
        num_cond: 上下文帧数
        device: 设备
    """
    # 将秒转换为帧数
    eval_timesteps = [sec * args.input_fps for sec in secs]
    
    for sec, timestep in zip(secs, eval_timesteps):
        # 累积动作到目标时间点
        curr_delta = delta[:, :timestep].sum(dim=1, keepdim=True)
        
        if args.gt:
            # 使用真实图像
            x_pred_pixels = gt_output[:, timestep-1].clone().to(device)
        else:
            # 使用模型预测
            x_pred_pixels = model_forward_wrapper(
                all_models, obs_image, curr_delta, timestep, 
                args.latent_size, num_cond=num_cond, num_goals=1, device=device
            )
        
        visualize_preds(output_dir, idxs, sec, x_pred_pixels)


def visualize_preds(output_dir, idxs, sec, x_pred_pixels):
    """
    保存预测结果
    
    参数:
        output_dir: 输出目录
        idxs: 样本索引
        sec: 时间点/帧编号
        x_pred_pixels: 预测图像 [B, C, H, W]
    """
    for batch_idx, sample_idx in enumerate(idxs.squeeze()):
        sample_idx = int(sample_idx.item())
        sample_folder = os.path.join(output_dir, f'id_{sample_idx}')
        os.makedirs(sample_folder, exist_ok=True)
        image_file = os.path.join(sample_folder, f'{sec}.png')
        save_image(image_file, x_pred_pixels[batch_idx], True)


@torch.no_grad
def main(args):
    """
    推理主函数
    
    流程:
    1. 初始化分布式环境
    2. 加载配置和模型
    3. 遍历数据集进行推理
    4. 保存预测结果
    """
    # 初始化分布式环境
    _, _, device, _ = init_distributed()
    print(args)
    device = torch.device(device)
    num_tasks = dist.get_world_size()
    global_rank = dist.get_rank()
    exp_eval = args.exp

    # ========== 设置输出目录 ==========
    if args.gt:
        # 生成真实图像作为评估基准
        args.save_output_dir = os.path.join(args.output_dir, 'gt')
    else:
        exp_name = os.path.basename(exp_eval).split('.')[0]
        args.save_output_dir = os.path.join(args.output_dir, exp_name)
    
    if args.ckp != '0100000':
        args.save_output_dir = args.save_output_dir + "_%s" % (args.ckp)

    os.makedirs(args.save_output_dir, exist_ok=True)

    # ========== 加载配置 ==========
    with open("config/eval_config.yaml", "r") as f:
        default_config = yaml.safe_load(f)
    config = default_config

    with open(exp_eval, "r") as f:
        user_config = yaml.safe_load(f)
    config.update(user_config)

    latent_size = config['image_size'] // 8
    args.latent_size = config['image_size'] // 8
    num_cond = config['context_size']
    
    # ========== 加载模型 ==========
    print("loading")
    model_lst = (None, None, None)
    
    if not args.gt:
        # 创建并加载模型
        model = CDiT_models[config['model']](
            context_size=num_cond, 
            input_size=latent_size, 
            in_channels=4
        )
        
        # 加载检查点（使用 EMA 权重）
        ckp = torch.load(
            f'{config["results_dir"]}/{config["run_name"]}/checkpoints/{args.ckp}.pth.tar', 
            map_location='cpu', 
            weights_only=False
        )
        print(model.load_state_dict(ckp["ema"], strict=True))
        
        model.eval()
        model.to(device)
        model = torch.compile(model)  # 加速推理
        
        # 创建扩散过程（使用 250 步采样）
        diffusion = create_diffusion(str(250))
        
        # 加载 VAE
        vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-ema").to(device)
        
        # DDP 包装
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device], find_unused_parameters=False
        )
        model_lst = (model, diffusion, vae)

    # ========== 加载数据集 ==========
    dataset_names = args.datasets.split(',')
    datasets = {}

    for dataset_name in dataset_names:
        dataset_val = get_dataset_eval(config, dataset_name, args.eval_type, predefined_index=True)

        # 处理数据集大小不能被进程数整除的情况
        if len(dataset_val) % num_tasks != 0:
            print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                  'This will slightly alter validation results as extra duplicate entries are added to achieve '
                  'equal num of samples per-process.')
        
        sampler_val = torch.utils.data.DistributedSampler(
            dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False
        )

        curr_data_loader = torch.utils.data.DataLoader(
            dataset_val, 
            sampler=sampler_val,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False
        )
        datasets[dataset_name] = curr_data_loader

    # ========== 执行推理 ==========
    print_freq = 1
    header = 'Evaluation: '
    metric_logger = dist.MetricLogger(delimiter="  ")

    for dataset_name in dataset_names:
        dataset_save_output_dir = os.path.join(args.save_output_dir, dataset_name)
        os.makedirs(dataset_save_output_dir, exist_ok=True)
        curr_data_loader = datasets[dataset_name]
        
        for data_iter_step, (idxs, obs_image, gt_image, delta) in enumerate(
            metric_logger.log_every(curr_data_loader, print_freq, header)
        ):
            with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
                # 只使用最后 num_cond 帧作为上下文
                obs_image = obs_image[:, -num_cond:].to(device)
                gt_image = gt_image.to(device)
                num_cond = config["context_size"]
                
                if args.eval_type == 'rollout':
                    # 滚动预测模式
                    for rollout_fps in args.rollout_fps_values:
                        curr_rollout_output_dir = os.path.join(
                            dataset_save_output_dir, f'rollout_{rollout_fps}fps'
                        )
                        os.makedirs(curr_rollout_output_dir, exist_ok=True)
                        generate_rollout(
                            args, curr_rollout_output_dir, rollout_fps, idxs, 
                            model_lst, obs_image, gt_image, delta, num_cond, device
                        )
                        
                elif args.eval_type == 'time':
                    # 时间点预测模式
                    secs = np.array([2**i for i in range(0, args.num_sec_eval)])  # 1, 2, 4, 8, 16 秒
                    curr_time_output_dir = os.path.join(dataset_save_output_dir, 'time')
                    os.makedirs(curr_time_output_dir, exist_ok=True)
                    generate_time(
                        args, curr_time_output_dir, idxs, model_lst, 
                        obs_image, gt_image, delta, secs, num_cond, device
                    )
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # 基本参数
    parser.add_argument("--output_dir", type=str, default=None, help="输出目录")
    parser.add_argument("--exp", type=str, default=None, help="实验配置文件路径")
    parser.add_argument("--ckp", type=str, default='0100000', help="检查点名称")
    parser.add_argument("--num_sec_eval", type=int, default=5, help="评估的时间点数量")
    parser.add_argument("--input_fps", type=int, default=4, help="输入帧率")
    parser.add_argument("--datasets", type=str, default=None, help="数据集名称（逗号分隔）")
    parser.add_argument("--num_workers", type=int, default=8, help="数据加载工作进程数")
    parser.add_argument("--batch_size", type=int, default=16, help="批次大小")
    parser.add_argument("--eval_type", type=str, default=None, help="评估类型: 'time' 或 'rollout'")
    
    # 滚动评估参数
    parser.add_argument("--rollout_fps_values", type=str, default='1,4', help="滚动预测的帧率")
    parser.add_argument("--gt", type=int, default=0, help="设为 1 生成真实图像作为基准")
    
    args = parser.parse_args()
    
    args.rollout_fps_values = [int(fps) for fps in args.rollout_fps_values.split(',')]
    
    main(args)
