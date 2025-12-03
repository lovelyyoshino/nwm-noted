# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
=============================================================================
NWM 规划评估脚本
=============================================================================

本模块用于评估 NWM 作为规划器的能力，即使用世界模型进行目标导向的导航规划。

核心思想:
---------
使用 CEM (Cross-Entropy Method) 优化来寻找能够到达目标的动作序列：
1. 采样多个随机动作序列
2. 使用 NWM 模拟每个动作序列的结果
3. 计算预测结果与目标图像的相似度
4. 保留最优的动作序列，更新采样分布
5. 重复直到收敛

评估指标:
---------
1. ATE (Absolute Trajectory Error): 绝对轨迹误差
   - 评估预测轨迹与真实轨迹的全局偏差

2. RPE (Relative Pose Error): 相对位姿误差
   - 评估相邻帧之间位姿变化的准确性
   - 包括平移误差和旋转误差

3. 终点误差:
   - pos_diff_norm: 最终位置误差
   - yaw_diff_norm: 最终朝向误差

CEM 优化流程:
-------------
1. 初始化动作分布 (mu, sigma)
2. 采样 N 个动作
3. 使用 NWM 预测每个动作的结果
4. 计算与目标图像的 LPIPS 距离
5. 选择 Top-K 个最佳动作
6. 更新 mu 和 sigma
7. 重复 opt_steps 次

使用方法:
---------
python planning_eval.py \
    --exp config/your_exp.yaml \
    --datasets go_stanford \
    --num_samples 10 \
    --topk 5 \
    --opt_steps 15

=============================================================================
"""

import torch
torch.backends.cuda.matmul.allow_tf32 = True  # TF32 加速
torch.backends.cudnn.allow_tf32 = True

import argparse
import yaml
import os
import numpy as np
import lpips
import torchvision.utils as vutils
import matplotlib.pyplot as plt

from diffusers.models import AutoencoderKL

# evo 轨迹评估库
# 用于计算 ATE、RPE 等标准轨迹评估指标
from evo.core.trajectory import PoseTrajectory3D
from evo.core import sync, metrics
import evo.main_ape as main_ape
import evo.main_rpe as main_rpe
from evo.core.metrics import PoseRelation

from diffusion import create_diffusion
from datasets import TrajectoryEvalDataset
from isolated_nwm_infer import model_forward_wrapper
from misc import calculate_delta_yaw, get_action_torch, save_planning_pred, log_viz_single, transform, unnormalize_data
from isolated_nwm_eval import save_metric_to_disk
import distributed as dist
from models import CDiT_models


# 加载数据配置（包含动作统计信息）
with open("config/data_config.yaml", "r") as f:
    data_config = yaml.safe_load(f)

# 加载规划超参数（CEM 的初始分布参数）
with open("config/data_hyperparams_plan.yaml", "r") as f:
    data_hyperparams = yaml.safe_load(f)

# 将动作统计信息转换为 PyTorch 张量
ACTION_STATS_TORCH = {}
for key in data_config['action_stats']:
    ACTION_STATS_TORCH[key] = torch.tensor(data_config['action_stats'][key])


#################################################################################
#                             可视化工具函数                                       #
#################################################################################

def plot_images_with_losses(preds, losses, save_path="predictions_with_losses.png"):
    """
    绘制预测图像网格并标注损失值
    
    参数:
        preds: 预测图像 [N, C, H, W]，范围 [-1, 1]
        losses: 每个预测的损失值 [N]
        save_path: 保存路径
    """
    # 反归一化到 [0, 1]
    preds = (preds + 1) / 2
    ncol = int(preds.size(0)**0.5)
    nrow = preds.size(0) // ncol
    if ncol * nrow < preds.size(0):
        nrow += 1
    grid_img = vutils.make_grid(preds, nrow=ncol, padding=2)
    np_grid = grid_img.to(torch.float32).permute(1, 2, 0).cpu().numpy()
    
    fig, ax = plt.subplots(figsize=(50, 50))
    ax.imshow(np_grid)
    ax.axis("off")

    img_height, img_width = np_grid.shape[0] // nrow, np_grid.shape[1] // ncol

    # 在每个图像上标注损失值
    for idx, loss in enumerate(losses):
        row = idx // ncol
        col = idx % ncol
        x = col * img_width
        y = row * img_height
        if idx == 0:
            text = f"GT Goal"  # 第一张是目标图像
        else:
            text = f"ID: {idx - 1}  Loss: {loss:.2f}"
        ax.text(x + img_width / 2, y + 15, text, color="white", 
                ha="center", va="top", fontsize=50, backgroundcolor="black")

    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_batch_final(init_imgs, pred_imgs, goal_imgs, idxs, losses, save_path="final_plan.png"):
    """
    绘制最终规划结果对比图
    
    创建三行图像：初始观察、最终预测、目标图像
    
    参数:
        init_imgs: 初始观察图像 [B, C, H, W]
        pred_imgs: 预测图像 [B, C, H, W]
        goal_imgs: 目标图像 [B, C, H, W]
        idxs: 样本索引
        losses: 损失值
        save_path: 保存路径
    """
    imgs_for_plotting = torch.cat([init_imgs, pred_imgs, goal_imgs])
    imgs_for_plotting = (imgs_for_plotting + 1) / 2  # 反归一化
    ncol = init_imgs.shape[0]
    grid_img = vutils.make_grid(imgs_for_plotting, nrow=ncol, padding=2)
    np_grid = grid_img.to(torch.float32).permute(1, 2, 0).cpu().numpy()
    
    fig, ax = plt.subplots(figsize=(ncol * 10, 30))
    ax.imshow(np_grid)
    ax.axis("off")

    img_height, img_width = np_grid.shape[0] // 3, np_grid.shape[1] // ncol

    # 在预测图像行标注索引和损失
    for i in range(ncol):
        x = i * img_width
        y_pred = img_height
        ax.text(x + img_width / 2, y_pred + 15, f"ID: {int(idxs[i].item())} Loss: {losses[i]:.2f}", 
                color="white", ha="center", va="top", fontsize=40, backgroundcolor="black")

    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


#################################################################################
#                             数据集加载函数                                       #
#################################################################################

def get_dataset_eval(config, dataset_name, predefined_index=True):
    """
    创建轨迹评估数据集
    
    参数:
        config: 配置字典
        dataset_name: 数据集名称
        predefined_index: 是否使用预定义索引（确保可复现性）
    
    返回:
        TrajectoryEvalDataset: 轨迹评估数据集
    """
    data_config = config["eval_datasets"][dataset_name]
    if predefined_index:
        predefined_index = f"data_splits/{dataset_name}/test/navigation_eval.pkl"
    else:
        predefined_index = None

    dataset = TrajectoryEvalDataset(
                data_folder=data_config["data_folder"],
                data_split_folder=data_config["test"],
                dataset_name=dataset_name,
                image_size=config["image_size"],
                min_dist_cat=config["trajectory_eval_distance"]["min_dist_cat"],
                max_dist_cat=config["trajectory_eval_distance"]["max_dist_cat"],
                len_traj_pred=config["trajectory_eval_len_traj_pred"],
                traj_stride=config["traj_stride"], 
                context_size=config["trajectory_eval_context_size"],
                normalize=config["normalize"],
                transform=transform,
                predefined_index=predefined_index,
                traj_names="rollout_traj_names.txt"
            )
    
    return dataset


#################################################################################
#                             规划评估器类                                         #
#################################################################################

class WM_Planning_Evaluator:
    """
    世界模型规划评估器
    
    使用 CEM 优化算法，通过世界模型进行目标导向的导航规划。
    
    核心思想:
    1. 采样多个候选动作
    2. 使用 NWM 模拟执行每个动作的结果
    3. 计算预测图像与目标图像的相似度 (LPIPS)
    4. 保留最佳动作，更新采样分布
    5. 重复直到收敛
    
    属性:
        model: CDiT 模型
        diffusion: 扩散过程
        vae: VAE 编码器/解码器
        loss_fn: LPIPS 感知损失函数
        num_samples: 每次采样的动作数量
        topk: 保留的最佳动作数量
        opt_steps: CEM 优化迭代次数
    """
    
    def __init__(self, args):
        """
        初始化评估器
        
        参数:
            args: 命令行参数
        """
        super().__init__()  
        self.args = args
        self.exp = args.exp
        
        # 初始化分布式环境
        _, _, device, _ = dist.init_distributed()
        self.device = torch.device(device)
        
        num_tasks = dist.get_world_size()
        global_rank = dist.get_rank()
        
        # ========== 加载配置 ==========
        self.exp_eval = self.exp
        self.get_eval_name()

        with open("config/eval_config.yaml", "r") as f:
            default_config = yaml.safe_load(f)
        self.config = default_config

        with open(self.exp_eval, "r") as f:
            user_config = yaml.safe_load(f)
        self.config.update(user_config)

        latent_size = self.config['image_size'] // 8
        self.latent_size = self.config['image_size'] // 8
        self.num_cond = self.config['eval_context_size']
        
        # ========== 设置输出目录 ==========
        if self.args.save_preds:
            exp_name = os.path.basename(self.args.exp).split('.')[0]
            self.args.save_output_dir = os.path.join(args.output_dir, exp_name)
            os.makedirs(self.args.save_output_dir, exist_ok=True)
                
        # ========== 加载数据集 ==========
        self.dataset_names = self.args.datasets.split(',')
        self.datasets = {}
        for dataset_name in self.dataset_names:
            dataset_val = get_dataset_eval(self.config, dataset_name, predefined_index=True)
            
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                        'This will slightly alter validation results as extra duplicate entries are added to achieve '
                        'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=False)

            curr_data_loader = torch.utils.data.DataLoader(
                                dataset_val, sampler=sampler_val,
                                batch_size=self.args.batch_size,
                                num_workers=self.args.num_workers,
                                pin_memory=True,
                                drop_last=False
                            )
            self.datasets[dataset_name] = curr_data_loader
        
        # ========== 加载模型 ==========
        print("loading")
        model = CDiT_models[self.config['model']](
            context_size=self.num_cond,
            input_size=latent_size,
        )

        # 加载检查点（使用 EMA 权重）
        ckp = torch.load(f'{self.config["results_dir"]}/{self.config["run_name"]}/checkpoints/{args.ckp}.pth.tar', map_location='cpu', weights_only=False)
        model.load_state_dict(ckp["ema"], strict=True)
        model.eval()
        model.to(self.device)
        self.model = torch.compile(model)  # 加速推理
        
        # 创建扩散过程和 VAE
        self.diffusion = create_diffusion(str(250))  # 250 步采样
        self.vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-ema").to(device)
        
        # DDP 包装
        self.model = torch.nn.parallel.DistributedDataParallel(self.model, device_ids=[self.device], find_unused_parameters=False)
        self.model_without_ddp = self.model.module
         
        # ========== CEM 优化参数 ==========
        self.loss_fn = lpips.LPIPS(net='alex').to(self.device)  # LPIPS 感知损失
        self.mode = 'cem'  # 使用 CEM 优化
        self.num_samples = self.args.num_samples  # 采样数量
        self.topk = self.args.topk                # 保留的最佳样本数
        self.opt_steps = self.args.opt_steps      # 优化迭代次数
        self.num_repeat_eval = self.args.num_repeat_eval  # 每个动作重复评估次数
        self.action_dim = 3  # 动作维度: (delta_x, delta_y, delta_yaw)

    def init_mu_sigma(self, obs_0, traj_len):
        """
        初始化 CEM 的均值和标准差
        
        使用数据集特定的超参数初始化采样分布
        
        参数:
            obs_0: 初始观察图像 [B, ...]
            traj_len: 轨迹长度（未使用）
        
        返回:
            mu: 动作均值 [B, action_dim]
            sigma: 动作标准差 [B, action_dim]
        """
        n_evals = obs_0.shape[0]
        mu = torch.zeros(n_evals, self.action_dim) 
        mu[:, ] = torch.tensor(data_hyperparams[self.args.datasets]['mu'])
        sigma = torch.ones([n_evals, self.action_dim])
        sigma[:, ] = torch.tensor(data_hyperparams[self.args.datasets]['var_scale']) 
        return mu, sigma
        
    def generate_actions(self, dataset_save_output_dir, dataset_name, idxs, obs_image, goal_image, gt_actions, len_traj_pred):
        """
        使用 CEM 优化生成动作序列
        
        CEM (Cross-Entropy Method) 流程:
        1. 初始化高斯采样分布 N(mu, sigma)
        2. 采样 num_samples 个动作
        3. 使用世界模型模拟每个动作
        4. 计算预测结果与目标的 LPIPS 距离
        5. 选择 top-k 个最佳动作
        6. 更新 mu 和 sigma 为 top-k 的均值和标准差
        7. 重复 opt_steps 次
        
        参数:
            dataset_save_output_dir: 输出目录
            dataset_name: 数据集名称
            idxs: 样本索引
            obs_image: 观察图像 [B, T, C, H, W]
            goal_image: 目标图像 [B, 1, C, H, W]
            gt_actions: 真实动作（用于可视化对比）
            len_traj_pred: 轨迹预测长度
        
        返回:
            pred_actions: 预测的动作序列 [B, T, 2]
            pred_yaw: 预测的朝向 [B]
        """
        idx_string = "_".join(map(str, idxs.flatten().int().tolist())) 
        image_plot_dir = os.path.join(dataset_save_output_dir, 'plots')
        os.makedirs(image_plot_dir, exist_ok=True)
        
        n_evals = obs_image.shape[0]
        mu, sigma = self.init_mu_sigma(obs_image, len_traj_pred)
        mu, sigma = mu.to(self.device), sigma.to(self.device)

        for i in range(self.opt_steps):
            losses = []
            for traj in range(n_evals):
                traj_id = int(idxs.flatten()[traj].item())
                sample = (torch.randn(self.num_samples, self.action_dim).to(self.device) * sigma[traj] + mu[traj])
                single_delta = sample[:, :2]
                deltas = single_delta.unsqueeze(1).repeat(1, len_traj_pred, 1)
                unnorm_deltas = unnormalize_data(deltas, ACTION_STATS_TORCH)
                delta_yaw = calculate_delta_yaw(unnorm_deltas)
                deltas = torch.cat((deltas, delta_yaw.to(deltas.device)), dim=-1)
                deltas[:, -1, -1] += sample[:, -1] * np.pi

                cur_obs_image = obs_image[traj].unsqueeze(0).repeat(self.num_samples, 1, 1, 1, 1) 
                cur_goal_image = goal_image[traj].unsqueeze(0).repeat(self.args.num_samples, 1, 1, 1, 1).squeeze(1)
                
                # WM is stochastic, so we can repeat the evaluation of each trajectory and average to reduce variance
                if self.num_repeat_eval * self.num_samples > 120:
                    cur_losses = []
                    for r in range(self.num_repeat_eval):
                        preds = self.autoregressive_rollout(cur_obs_image, deltas, self.args.rollout_stride)
                        preds = preds[:, -1] # take the last predicted image
                        loss = self.loss_fn(preds.to(self.device), cur_goal_image.to(self.device)).flatten(0)
                        cur_losses.append(loss)

                    loss = torch.stack(cur_losses).mean(dim=0)
                else:
                    expanded_deltas = deltas.repeat(self.num_repeat_eval, 1, 1) 
                    expanded_obs_image = cur_obs_image.repeat(self.num_repeat_eval, 1, 1, 1, 1) 
                    expanded_goal_image = cur_goal_image.repeat(self.num_repeat_eval, 1, 1, 1) 

                    preds = self.autoregressive_rollout(expanded_obs_image, expanded_deltas, self.args.rollout_stride)
                    preds = preds[:, -1]

                    loss = self.loss_fn(preds.to(self.device), expanded_goal_image.to(self.device)).flatten(0)
                    loss = loss.view(self.num_repeat_eval, -1)
                    loss = loss.mean(dim=0)

                    preds = preds[:self.args.num_samples]

                sorted_idx = torch.argsort(loss)
                topk_idx = sorted_idx[:self.topk]
                topk_action = deltas[topk_idx][:, -1]
                losses.append(loss[topk_idx[0]].item())   
                mu[traj] = topk_action.mean(dim=0)
                sigma[traj] = topk_action.std(dim=0)

                if self.args.plot:
                    self.visualize_trajectories(dataset_name, gt_actions, image_plot_dir, i, traj, traj_id, deltas, cur_obs_image, cur_goal_image, preds, loss, topk_idx)                    
        
        # Final rollout 
        deltas = mu[:, :2]
        deltas = deltas.unsqueeze(1).repeat(1, len_traj_pred, 1)

        # Calculate yaws
        unnorm_deltas = unnormalize_data(deltas, ACTION_STATS_TORCH)
        delta_yaw = calculate_delta_yaw(unnorm_deltas)
        deltas = torch.cat((deltas, delta_yaw.to(deltas.device)), dim=-1)
        deltas[:, -1, -1] += mu[:, -1] * np.pi

        preds = self.autoregressive_rollout(obs_image, deltas, self.args.rollout_stride)
        preds = preds[:, -1] # take the last predicted image

        loss = self.loss_fn(preds.to(self.device), goal_image.squeeze(1).to(self.device)).flatten(0)

        if self.args.save_preds:
            save_planning_pred(dataset_save_output_dir, n_evals, idxs, obs_image, goal_image, preds, deltas, loss, gt_actions)
        
        if self.args.plot:
            img_name = os.path.join(image_plot_dir, f'FINAL_{idx_string}.png')
            plot_batch_final(obs_image[:, -1].to(self.device), preds, goal_image.squeeze(1).to(self.device), idxs, losses, save_path=img_name)

        pred_actions = get_action_torch(deltas[:, :, :2], ACTION_STATS_TORCH)
        pred_yaw = deltas[:, :, -1].sum(1)
        return pred_actions, pred_yaw

    def visualize_trajectories(self, dataset_name, gt_actions, image_plot_dir, i, traj, traj_id, deltas, cur_obs_image, cur_goal_image, preds, loss, topk_idx):
        """
        可视化单个轨迹的预测结果
        
        参数:
            dataset_name: 数据集名称
            gt_actions: 真实动作
            image_plot_dir: 图像保存目录
            i: 当前 CEM 迭代次数
            traj: 轨迹索引
            traj_id: 轨迹 ID
            deltas: 采样的动作增量
            cur_obs_image: 当前观察图像
            cur_goal_image: 目标图像
            preds: 预测图像
            loss: 各样本的损失值
            topk_idx: 最佳样本的索引
        """
        img_for_plotting = torch.cat([cur_goal_image[0:1].to(self.device), preds])
        loss_for_plotting = torch.cat((torch.tensor([0]).to(self.device), loss))
        img_name = os.path.join(image_plot_dir, f'idx{traj_id}_iter{i}.png')
        plot_images_with_losses(img_for_plotting, loss_for_plotting, save_path=img_name)
        plot_name = os.path.join(image_plot_dir, f'idx{traj_id}_iter{i}_trajs.png')
        num_plot = self.args.num_samples
        log_viz_single(
                        dataset_name, 
                        cur_obs_image[0], 
                        cur_goal_image[0], 
                        preds[:num_plot], 
                        deltas[:num_plot], 
                        loss[:num_plot], 
                        topk_idx[0:1], 
                        gt_actions[traj], 
                        ACTION_STATS_TORCH, 
                        plan_iter=i, 
                        output_dir=plot_name
                    )
    
    def autoregressive_rollout(self, obs_image, deltas, rollout_stride):
        """
        自回归滚动预测
        
        逐帧使用世界模型预测未来图像，每一步使用前一步的预测作为输入
        
        参数:
            obs_image: 初始观察图像 [B, T, C, H, W]
            deltas: 动作序列 [B, num_steps, action_dim]
            rollout_stride: 滚动步长
        
        返回:
            preds: 预测的图像序列 [B, num_steps, C, H, W]
        """
        deltas = deltas.unflatten(1, (-1, rollout_stride)).sum(2)
        preds = []
        curr_obs = obs_image.clone().to(self.device)
        
        for i in range(deltas.shape[1]):
            curr_delta = deltas[:, i:i+1]
            all_models = self.model, self.diffusion, self.vae
            x_pred_pixels = model_forward_wrapper(all_models, curr_obs, curr_delta, self.args.rollout_stride, self.latent_size, num_cond=self.num_cond, device=self.device)
            x_pred_pixels = x_pred_pixels.unsqueeze(1)
            
            curr_obs = torch.cat((curr_obs, x_pred_pixels), dim=1) # append current prediction
            curr_obs = curr_obs[:, 1:] # remove first observation
            preds.append(x_pred_pixels)
        
        preds = torch.cat(preds, 1)
        return preds
    
    def get_eval_name(self):
        """
        生成评估名称
        
        用于日志记录和结果保存，包含所有 CEM 参数
        """
        self.eval_name = f'CEM_N{self.args.num_samples}_K{self.args.topk}_RS{self.args.rollout_stride}_rep{self.args.num_repeat_eval}_OPT{self.args.opt_steps}'
        
    def actions_to_traj(self, actions):
        """
        将动作序列转换为 evo 轨迹格式
        
        用于使用 evo 库计算 ATE/RPE 等标准轨迹评估指标
        
        参数:
            actions: 动作序列 [T, 2]
        
        返回:
            traj: PoseTrajectory3D 轨迹对象
        """
        positions_xyz = torch.zeros((actions.shape[0], 3))
        positions_xyz[:, :2] = actions
        orientations_quat_wxyz = torch.zeros((actions.shape[0], 4)) # Define identity quaternion
        orientations_quat_wxyz[:, -1] = 1 # Define identity quaternion
        timestamps = torch.arange(actions.shape[0], dtype=torch.float64)
        traj = PoseTrajectory3D(positions_xyz=positions_xyz, orientations_quat_wxyz=orientations_quat_wxyz, timestamps=timestamps)
        return traj
    
    @torch.no_grad
    def evaluate(self):
        """
        执行规划评估
        
        遍历所有数据集，对每个样本:
        1. 使用 CEM 生成动作序列
        2. 计算 ATE、RPE 等轨迹误差
        3. 计算终点位置和朝向误差
        4. 保存评估结果
        """
        for dataset_name in self.dataset_names:
            metric_logger = dist.MetricLogger(delimiter="  ")
            header = 'Test:'
            eval_save_output_dir = None
            
            if self.args.save_preds:
                dataset_save_output_dir = os.path.join(self.args.save_output_dir, dataset_name)
                os.makedirs(dataset_save_output_dir, exist_ok=True)
                eval_save_output_dir = os.path.join(dataset_save_output_dir, self.eval_name)
                os.makedirs(eval_save_output_dir, exist_ok=True)
            
            curr_data_loader = self.datasets[dataset_name]
            for (idxs, obs_image, goal_image, gt_actions, goal_pos) in metric_logger.log_every(curr_data_loader, 1, header):
                obs_image = obs_image[:, -self.num_cond:]
                with torch.amp.autocast('cuda', enabled=True, dtype=torch.bfloat16):
                    pred_actions, pred_yaw = self.generate_actions(eval_save_output_dir, dataset_name, idxs, obs_image, goal_image, gt_actions, self.config["trajectory_eval_len_traj_pred"])
                for i in range(len(obs_image)):
                    pred_traj_i = self.actions_to_traj(pred_actions[i, :, :2])
                    gt_traj_i = self.actions_to_traj(gt_actions[i, :, :2])
                    
                    ate, rpe_trans, _ = self.eval_metrics(gt_traj_i, pred_traj_i)

                    pred_final_pos = pred_actions[i, -1, :2].to('cpu') # (2,)
                    pred_final_yaw = pred_yaw[i].to('cpu') # 
                    goal_final_pos = goal_pos[i, 0, :2] # (2,)
                    goal_final_yaw = goal_pos[i, 0, -1] # (B,)
                    pos_diff_norm = torch.norm(pred_final_pos - goal_final_pos)
                    yaw_diff = pred_final_yaw - goal_final_yaw  # 
                    yaw_diff_norm = torch.atan2(torch.sin(yaw_diff), torch.cos(yaw_diff)).abs()
                    
                    metric_logger.meters['{}_ate'.format(dataset_name)].update(ate, n=1)
                    metric_logger.meters['{}_rpe_trans'.format(dataset_name)].update(rpe_trans, n=1)
                    metric_logger.meters['{}_pos_diff_norm'.format(dataset_name)].update(pos_diff_norm, n=1)   
                    metric_logger.meters['{}_yaw_diff_norm'.format(dataset_name)].update(yaw_diff_norm, n=1)   
            output_fn = os.path.join(self.args.save_output_dir, f'{dataset_name}_{self.eval_name}.json')
            save_metric_to_disk(metric_logger, output_fn)

        # gather the stats from all processes
        metric_logger.synchronize_between_processes()
            
    def eval_metrics(self, traj_ref, traj_pred):
        """
        计算轨迹评估指标
        
        使用 evo 库计算标准轨迹评估指标
        
        参数:
            traj_ref: 参考轨迹（真实轨迹）
            traj_pred: 预测轨迹
        
        返回:
            ate: 绝对轨迹误差 (RMSE)
            rpe_trans: 相对平移误差 (RMSE)
            rpe_rot: 相对旋转误差 (RMSE，单位：度)
        """
        # 对齐轨迹时间戳
        traj_ref, traj_pred = sync.associate_trajectories(traj_ref, traj_pred)
        
        # 计算 ATE（绝对轨迹误差）
        result = main_ape.ape(traj_ref, traj_pred, est_name='traj',
            pose_relation=PoseRelation.translation_part, align=False, correct_scale=False)
        ate = result.stats['rmse']

        # 计算 RPE 旋转误差
        result = main_rpe.rpe(traj_ref, traj_pred, est_name='traj',
            pose_relation=PoseRelation.rotation_angle_deg, align=False, correct_scale=False,
            delta=1.0, delta_unit=metrics.Unit.frames, rel_delta_tol=0.1)
        rpe_rot = result.stats['rmse']

        # 计算 RPE 平移误差
        result = main_rpe.rpe(traj_ref, traj_pred, est_name='traj',
            pose_relation=PoseRelation.translation_part, align=False, correct_scale=False,
            delta=1.0, delta_unit=metrics.Unit.frames, rel_delta_tol=0.1)
        rpe_trans = result.stats['rmse']

        return ate, rpe_trans, rpe_rot


#################################################################################
#                             主函数入口                                          #
#################################################################################
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # Default Args
    parser.add_argument("--exp", type=str, default=None, help="experiment name")
    parser.add_argument("--ckp", type=str, default='0100000', help="experiment name")

    parser.add_argument("--datasets", type=str, default=None, help="dataset name")
    parser.add_argument("--output_dir", type=str, default=None, help="output dir to save model predictions")
    parser.add_argument('--save_preds', action='store_true', default=False, help='whether to save prediction tensors or not')
    parser.add_argument("--num_workers", type=int, default=8, help="num workers")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    
    # Planning Specific Args
    parser.add_argument("--num_samples", type=int, default=10, help="num nomad samples to predict")
    parser.add_argument("--rollout_stride", type=int, default=1, help="rollout stride")
    parser.add_argument("--topk", type=int, default=5, help="top k samples to take mean and var for CEM")
    parser.add_argument("--opt_steps", type=int, default=15, help="num iterations for CEM")
    parser.add_argument("--num_repeat_eval", type=int, default=1, help="number of evals for one action")
    parser.add_argument('--plot', action='store_true', default=False)
    args = parser.parse_args()
    
    evaluator = WM_Planning_Evaluator(args)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    gpu_id = torch.cuda.current_device()  # Or args.gpu if explicitly set
    evaluator.evaluate()
