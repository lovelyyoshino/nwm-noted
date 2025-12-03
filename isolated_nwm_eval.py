# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
=============================================================================
NWM 评估脚本
=============================================================================

本模块用于评估 NWM 模型生成图像的质量，计算各种图像质量指标。

评估指标:
---------
1. LPIPS (Learned Perceptual Image Patch Similarity):
   - 基于深度学习的感知相似度指标
   - 值越低表示图像越相似

2. DreamSim:
   - 另一种感知相似度指标
   - 对人类感知更敏感

3. FID (Frechet Inception Distance):
   - 比较生成图像和真实图像的特征分布
   - 值越低表示生成质量越好

评估模式:
---------
1. Time 评估: 在固定时间点 (1s, 2s, 4s, ...) 比较预测和真实图像
2. Rollout 评估: 评估滚动预测的累积误差

使用方法:
---------
python isolated_nwm_eval.py \
    --gt_dir outputs/gt \
    --exp_dir outputs/my_exp \
    --datasets go_stanford,recon \
    --eval_types time,rollout

=============================================================================
"""

import torch
import argparse
from tqdm import tqdm
import os
import numpy as np
import json

from PIL import Image

# 评估指标
import lpips
from dreamsim import dreamsim
from torcheval.metrics import FrechetInceptionDistance
from torchvision import transforms
import distributed as dist


def get_loss_fn(loss_fn_type, secs, device):
    """
    创建损失/评估函数
    
    参数:
        loss_fn_type: 损失类型 ('lpips', 'dreamsim', 'fid')
        secs: 评估的时间点列表
        device: 计算设备
    
    返回:
        loss_fn: 损失函数或指标字典
    """
    if loss_fn_type == 'lpips':
        # LPIPS: 使用 AlexNet 作为特征提取器
        general_lpips_loss_fn = lpips.LPIPS(net='alex').to(device)
        
        def loss_fn(img0_paths, img1_paths):
            """
            计算批量图像的 LPIPS 距离
            
            参数:
                img0_paths: 真实图像路径列表
                img1_paths: 预测图像路径列表
            
            返回:
                平均 LPIPS 距离
            """
            img0_list = []
            img1_list = []
            
            for img0_path, img1_path in zip(img0_paths, img1_paths):
                # 加载并转换图像到 [-1, 1] 范围
                img0 = lpips.im2tensor(lpips.load_image(img0_path)).to(device)
                img1 = lpips.im2tensor(lpips.load_image(img1_path)).to(device)
                
                img0_list.append(img0)
                img1_list.append(img1)
                
            all_img0 = torch.cat(img0_list, dim=0)
            all_img1 = torch.cat(img1_list, dim=0)
            
            dist = general_lpips_loss_fn.forward(all_img0, all_img1)
            dist_avg = dist.mean()
            
            return dist_avg
            
    elif loss_fn_type == 'dreamsim':
        # DreamSim: 更贴近人类感知的相似度指标
        dreamsim_loss_fn, preprocess = dreamsim(pretrained=True, device=device)
        
        def loss_fn(img0_paths, img1_paths):
            """
            计算批量图像的 DreamSim 距离
            """
            img0_list = []
            img1_list = []
            
            for img0_path, img1_path in zip(img0_paths, img1_paths):
                img0 = preprocess(Image.open(img0_path)).to(device)
                img1 = preprocess(Image.open(img1_path)).to(device)
                
                img0_list.append(img0)
                img1_list.append(img1)
            
            all_img0 = torch.cat(img0_list, dim=0)
            all_img1 = torch.cat(img1_list, dim=0)
            
            dist = dreamsim_loss_fn(all_img0, all_img1)
            dist_mean = dist.mean()
            
            return dist_mean
            
    elif loss_fn_type == 'fid':
        # FID: 需要为每个时间点创建独立的指标
        # 因为 FID 需要累积特征统计信息
        fid_metrics = {}
        for sec in secs:
            fid_metrics[sec] = FrechetInceptionDistance(feature_dim=2048).to(device)
        
        return fid_metrics
    else:
        raise NotImplementedError
    
    return loss_fn


def evaluate(args, dataset_name, eval_type, metric_logger, loss_fns, gt_dir, exp_dir, secs, rollout_fps):
    """
    执行评估
    
    参数:
        args: 命令行参数
        dataset_name: 数据集名称
        eval_type: 评估类型 ('time' 或 'rollout')
        metric_logger: 指标记录器
        loss_fns: 损失函数元组 (lpips_fn, dreamsim_fn, fid_fn)
        gt_dir: 真实图像目录
        exp_dir: 预测图像目录
        secs: 评估时间点
        rollout_fps: 滚动预测帧率（仅用于 rollout 模式）
    """
    lpips_loss_fn, dreamsim_loss_fn, fid_loss_fn = loss_fns
    
    # 确定评估名称和图像索引
    if eval_type == 'rollout':
        eval_name = f'rollout_{rollout_fps}fps'
        image_idxs = (secs * rollout_fps) - 1  # 帧索引
    elif eval_type == 'time':
        eval_name = eval_type
        image_idxs = secs.copy()  # 直接使用秒数作为索引
        
    # 获取所有样本目录
    eps = os.listdir(gt_dir)
    
    # 批量处理
    for batch_start in tqdm(
        range(0, len(eps), args.batch_size), 
        total=(len(eps) + args.batch_size - 1) // args.batch_size
    ):
        batch_eps = eps[batch_start:batch_start + args.batch_size]
        
        # 初始化批次存储
        gt_batch, exp_batch = {}, {}
        gt_paths_batch, exp_paths_batch = {}, {}
        for sec in secs:
            gt_batch[sec] = []
            exp_batch[sec] = []
            gt_paths_batch[sec] = []
            exp_paths_batch[sec] = []
        
        # 收集批次中的图像
        for ep in batch_eps:
            gt_ep_dir = os.path.join(gt_dir, ep)
            exp_ep_dir = os.path.join(exp_dir, ep)
        
            if not os.path.isdir(gt_ep_dir) and not os.path.isdir(exp_ep_dir):
                continue
        
            for sec, image_idx in zip(secs, image_idxs):
                # 加载真实图像
                gt_sec_img_path = os.path.join(gt_ep_dir, f'{image_idx}.png')
                gt_sec_img = transforms.ToTensor()(
                    Image.open(gt_sec_img_path).convert("RGB")
                ).unsqueeze(0)
                
                # 加载预测图像
                exp_sec_img_path = os.path.join(exp_ep_dir, f'{image_idx}.png')
                exp_sec_img = transforms.ToTensor()(
                    Image.open(exp_sec_img_path).convert("RGB")
                ).unsqueeze(0)
                
                gt_batch[sec].append(gt_sec_img)
                gt_paths_batch[sec].append(gt_sec_img_path)
                exp_batch[sec].append(exp_sec_img)
                exp_paths_batch[sec].append(exp_sec_img_path)
            
        # 计算每个时间点的指标
        for sec in secs:
            # 计算 LPIPS
            lpips_dists = lpips_loss_fn(gt_paths_batch[sec], exp_paths_batch[sec])
            
            # 计算 DreamSim
            dreamsim_dists = dreamsim_loss_fn(gt_paths_batch[sec], exp_paths_batch[sec])
            
            # 更新指标记录
            metric_logger.meters[f'{dataset_name}_{eval_name}_lpips_{sec}s'].update(lpips_dists, n=1)
            metric_logger.meters[f'{dataset_name}_{eval_name}_dreamsim_{sec}s'].update(dreamsim_dists, n=1)
            
            # 更新 FID（累积特征统计）
            sec_gt_batch = torch.cat(gt_batch[sec], dim=0)
            sec_exp_batch = torch.cat(exp_batch[sec], dim=0)
            
            fid_loss_fn[sec].update(images=sec_gt_batch, is_real=True)
            fid_loss_fn[sec].update(images=sec_exp_batch, is_real=False)
            
    # 计算最终 FID
    for sec in secs:
        metric_logger.meters[f'{dataset_name}_{eval_name}_fid_{sec}s'].update(
            fid_loss_fn[sec].compute().item(), n=1
        )

        
def save_metric_to_disk(metric_logger, log_p):
    """
    保存评估指标到磁盘
    
    参数:
        metric_logger: 指标记录器
        log_p: 输出文件路径
    """
    # 同步所有进程的指标
    metric_logger.synchronize_between_processes()
    
    # 提取全局平均值
    log_stats = {k: float(meter.global_avg) for k, meter in metric_logger.meters.items()}
    
    # 保存为 JSON
    with open(log_p, 'w') as json_file:
        json.dump(log_stats, json_file, indent=4)


def main(args):
    """
    评估主函数
    
    流程:
    1. 初始化评估指标
    2. 遍历数据集和评估类型
    3. 计算并保存指标
    """
    device = 'cuda'
          
    # 获取数据集列表
    dataset_names = args.datasets.split(',')
    
    # 评估时间点: 1, 2, 4, 8, 16 秒
    secs = np.array([2**i for i in range(0, args.num_sec_eval)])
    
    # 初始化损失函数（LPIPS 和 DreamSim 不需要累积）
    lpips_loss_fn = get_loss_fn('lpips', secs, device)
    dreamsim_loss_fn = get_loss_fn('dreamsim', secs, device)

    # 遍历数据集
    for dataset_name in dataset_names:
        gt_dataset_dir = os.path.join(args.gt_dir, dataset_name)
        exp_dataset_dir = os.path.join(args.exp_dir, dataset_name)
        
        # ========== Rollout 评估 ==========
        if 'rollout' in args.eval_types:
            for rollout_fps in args.rollout_fps_values:
                try:
                    metric_logger = dist.MetricLogger(delimiter="  ")
                    print("Evaluating rollout", rollout_fps, dataset_name)
                    
                    eval_name = f'rollout_{rollout_fps}fps'
                    gt_dataset_rollout_dir = os.path.join(gt_dataset_dir, eval_name)
                    exp_dataset_rollout_dir = os.path.join(exp_dataset_dir, eval_name)
                    
                    # FID 需要为每个评估单独创建
                    rollout_fid_loss_fn = get_loss_fn('fid', secs, device)
                    rollout_loss_fns = (lpips_loss_fn, dreamsim_loss_fn, rollout_fid_loss_fn)
                    
                    with torch.no_grad():
                        evaluate(
                            args, dataset_name, 'rollout', metric_logger, 
                            rollout_loss_fns, gt_dataset_rollout_dir, 
                            exp_dataset_rollout_dir, secs, rollout_fps
                        )
                    
                    # 保存结果
                    output_fn = os.path.join(args.exp_dir, f'{dataset_name}_{eval_name}.json')
                    save_metric_to_disk(metric_logger, output_fn)
                    
                except Exception as e:
                    print(e)

        # ========== Time 评估 ==========
        if 'time' in args.eval_types:
            try:
                metric_logger = dist.MetricLogger(delimiter="  ")
                print("Evaluating time", dataset_name)
                
                eval_name = 'time'
                gt_dataset_time_dir = os.path.join(gt_dataset_dir, eval_name)
                exp_dataset_time_dir = os.path.join(exp_dataset_dir, eval_name)
                
                # 创建 FID 指标
                time_fid_loss_fn = get_loss_fn('fid', secs, device)
                time_loss_fns = (lpips_loss_fn, dreamsim_loss_fn, time_fid_loss_fn)
                
                with torch.no_grad():
                    evaluate(
                        args, dataset_name, eval_name, metric_logger,
                        time_loss_fns, gt_dataset_time_dir,
                        exp_dataset_time_dir, secs, None
                    )
                
                # 保存结果
                output_fn = os.path.join(args.exp_dir, f'{dataset_name}_{eval_name}.json')
                save_metric_to_disk(metric_logger, output_fn)
                
            except Exception as e:
                print(e)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # 基本参数
    parser.add_argument("--batch_size", type=int, default=64, help="批次大小")
    parser.add_argument("--eval_types", type=str, default='time,rollout,rollout_video', 
                        help="评估类型（逗号分隔）")
    parser.add_argument("--gt_dir", type=str, default=None, help="真实图像目录")
    parser.add_argument("--exp_dir", type=str, default=None, help="实验（预测）图像目录")
    parser.add_argument("--num_sec_eval", type=int, default=5, help="评估时间点数量")
    parser.add_argument("--datasets", type=str, default=None, help="数据集名称（逗号分隔）")
    
    # 帧率参数
    parser.add_argument("--input_fps", type=int, default=4, help="输入帧率")
    parser.add_argument("--rollout_fps_values", type=str, default='1,4', help="滚动预测帧率")
    
    # 实验参数
    parser.add_argument("--exp", type=str, default=None, help="实验名称（可选）")
    
    args = parser.parse_args()
    
    # 解析列表参数
    args.rollout_fps_values = [int(fps) for fps in args.rollout_fps_values.split(',')]
    args.eval_types = args.eval_types.split(',')
    
    main(args)
