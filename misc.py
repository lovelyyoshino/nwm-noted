# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

"""
=============================================================================
NWM 工具函数模块
=============================================================================

本模块提供 NWM 项目中使用的各种工具函数，包括:

1. 数据处理工具:
   - normalize_data / unnormalize_data: 数据归一化
   - get_data_path: 数据文件路径生成
   - get_delta_np: 计算动作增量

2. 坐标变换工具:
   - yaw_rotmat: 生成旋转矩阵
   - angle_difference: 计算角度差
   - to_local_coords: 全局坐标转局部坐标

3. 可视化工具:
   - log_viz_single: 单样本可视化
   - plot_images_and_actions: 绘制图像和轨迹

4. 图像预处理:
   - CenterCropAR: 按宽高比中心裁剪
   - transform: 标准图像预处理流程
   - unnormalize: 图像反归一化

=============================================================================
"""

import yaml
import matplotlib.pyplot as plt
import torch
import numpy as np
import os
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF


# 训练时所有图像都中心裁剪为 4:3 的宽高比
IMAGE_ASPECT_RATIO = (4 / 3)

# 加载数据配置（包含数据集特定参数）
with open("config/data_config.yaml", "r") as f:
    data_config = yaml.safe_load(f)


def get_action_torch(diffusion_output, action_stats):
    """
    将扩散模型输出转换为累积动作
    
    扩散模型预测的是动作增量 (delta)，需要累积得到实际位置
    
    参数:
        diffusion_output: 扩散模型输出 [B, N*2] 或 [B, N, 2]
        action_stats: 动作统计信息（包含 min/max 用于反归一化）
    
    返回:
        actions: 累积动作序列 [B, N, 2]
    """
    ndeltas = diffusion_output
    ndeltas = ndeltas.reshape(ndeltas.shape[0], -1, 2)  # [B, N, 2]
    
    # 反归一化
    ndeltas = unnormalize_data(ndeltas, action_stats)
    
    # 累积求和得到位置
    actions = torch.cumsum(ndeltas, dim=1)
    return actions.to(ndeltas)


def log_viz_single(dataset_name, obs_image, goal_image, preds, deltas, loss, min_idx, actions, action_stats, plan_iter=0, output_dir='plot.png'):
    """
    可视化单个预测样本
    
    参数:
        dataset_name: 数据集名称
        obs_image: 观察图像 [T, C, H, W]
        goal_image: 目标图像 [C, H, W]
        preds: 预测结果
        deltas: 预测的动作增量
        loss: 各样本的损失值
        min_idx: 最小损失的样本索引
        actions: 真实动作 (GT)
        action_stats: 动作统计信息
        plan_iter: 规划迭代次数
        output_dir: 输出文件路径
    """
    # 反归一化图像
    viz_obs_image = unnormalize(obs_image.detach().cpu())[-1]  # 取最后一帧
    viz_goal_image = unnormalize(goal_image.detach().cpu())
    
    deltas = deltas.detach().cpu()
    loss = loss.detach().cpu()
    actions = actions.detach().cpu()
    
    # 将增量转换为累积动作
    pred_actions = get_action_torch(deltas[:, :, :2], action_stats)
    
    # 绘制可视化
    plot_array = plot_images_and_actions(dataset_name, viz_obs_image, viz_goal_image, pred_actions, actions, min_idx, loss=loss)

    plt.imshow(plot_array)
    plt.axis('off')

    # 保存图像
    plt.savefig(output_dir, format='png', dpi=300, bbox_inches='tight')


def plot_images_and_actions(dataset_name, curr_viz_obs_image, curr_viz_goal_image, curr_viz_pred_actions, curr_viz_actions, min_idx, loss):
    """
    绘制观察图像、目标图像和轨迹对比图
    
    创建一个三列的图像：
    1. 当前观察图像（条件图像）
    2. 目标图像
    3. 预测轨迹与真实轨迹对比
    
    参数:
        dataset_name: 数据集名称（用于获取缩放参数）
        curr_viz_obs_image: 观察图像 [C, H, W]
        curr_viz_goal_image: 目标图像 [C, H, W]
        curr_viz_pred_actions: 预测动作 [num_samples, T, 2]
        curr_viz_actions: 真实动作 [T, 2]
        min_idx: 最小损失样本的索引
        loss: 各样本的损失值
    
    返回:
        plot_array: 绘制结果的 numpy 数组
    """
    # 转换为 numpy 格式 [H, W, C]
    curr_viz_obs_image = curr_viz_obs_image.permute(1, 2, 0).cpu().numpy()
    curr_viz_goal_image = curr_viz_goal_image.permute(1, 2, 0).cpu().numpy()

    # 将动作缩放回实际的米制空间
    curr_viz_pred_actions = curr_viz_pred_actions * data_config[dataset_name]['metric_waypoint_spacing']
    curr_viz_actions = curr_viz_actions * data_config[dataset_name]['metric_waypoint_spacing']
    
    # 创建三列子图
    fig, axs = plt.subplots(1, 3, figsize=(9, 3))

    # ========== 第一列：条件图像 ==========
    axs[0].imshow(curr_viz_obs_image)
    axs[0].set_title("Condition Image", fontsize=13)
    axs[0].axis("off")

    # ========== 第二列：目标图像 ==========
    axs[1].imshow(curr_viz_goal_image)
    axs[1].set_title("Goal Image", fontsize=13)
    axs[1].axis("off")

    # ========== 第三列：轨迹对比 ==========
    colors = ['red', 'orange', 'cyan']
    
    # 绘制所有预测样本（除最佳样本外）
    for i in range(1, curr_viz_pred_actions.shape[0]):
        color = colors[(i - 1) % len(colors)]
        label = f"Sample {i} Min Loss" if i == min_idx.item() else f"{i}"

        if i != min_idx.item():
            # 注意: y 轴取负是因为图像坐标系和轨迹坐标系的差异
            axs[2].plot(-curr_viz_pred_actions[i, :, 1], curr_viz_pred_actions[i, :, 0], 
                        color=color, marker="o", markersize=5, label=label)
            # 在轨迹末端标注损失值
            axs[2].text(-curr_viz_pred_actions[i, -1, 1], 
                curr_viz_pred_actions[i, -1, 0], 
                round(loss[i].item(), 3), 
                color='black', 
                fontsize=10, 
                ha='left', va='bottom')

    # 高亮显示最佳预测样本（最小损失）
    axs[2].plot(-curr_viz_pred_actions[min_idx.item(), :, 1], curr_viz_pred_actions[min_idx.item(), :, 0], 
                color='green', marker="o", markersize=5, label=f"{min_idx.item()}")
    axs[2].text(-curr_viz_pred_actions[min_idx.item(), -1, 1], 
        curr_viz_pred_actions[min_idx.item(), -1, 0], 
        round(loss[min_idx.item()].item(), 3), 
        color='black', 
        fontsize=10, 
        ha='left', va='bottom')

    # 绘制真实轨迹 (Ground Truth)
    axs[2].plot(-curr_viz_actions[:, 1], curr_viz_actions[:, 0], color='blue', marker="o", label="GT")

    # 设置标题和标签
    axs[2].set_title("   ", fontsize=13)
    axs[2].set_xlabel("X (m)", fontsize=11)
    axs[2].set_ylabel("Y (m)", fontsize=11)

    # 设置等比例坐标轴
    axs[2].set_aspect('equal', adjustable='box')
    x_min, x_max = axs[2].get_xlim()
    y_min, y_max = axs[2].get_ylim()
    axis_range = max(x_max - x_min, y_max - y_min) / 2
    x_mid = (x_max + x_min) / 2
    y_mid = (y_max + y_min) / 2
    axs[2].set_xlim(x_mid - axis_range, x_mid + axis_range)
    axs[2].set_ylim(y_mid - axis_range, y_mid + axis_range)

    axs[2].legend(loc='lower left', fontsize=10, frameon=True, bbox_to_anchor=(0, 0))
    plt.tight_layout()

    # 将 matplotlib 图像转换为 numpy 数组
    canvas = FigureCanvas(fig)
    canvas.draw()
    plot_array = np.frombuffer(canvas.tostring_rgb(), dtype='uint8')
    plot_array = plot_array.reshape(canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return plot_array


#################################################################################
#                             数据归一化函数                                       #
#################################################################################

def normalize_data(data, stats):
    """
    将数据归一化到 [-1, 1] 范围
    
    两步归一化:
    1. 先归一化到 [0, 1]: (data - min) / (max - min)
    2. 再映射到 [-1, 1]: data * 2 - 1
    
    参数:
        data: 输入数据
        stats: 统计信息字典，包含 'min' 和 'max'
    
    返回:
        ndata: 归一化后的数据
    """
    # 归一化到 [0, 1]
    ndata = (data - stats['min']) / (stats['max'] - stats['min'])
    # 映射到 [-1, 1]
    ndata = ndata * 2 - 1
    return ndata


def unnormalize_data(ndata, stats):
    """
    将归一化数据还原到原始范围
    
    归一化的逆过程:
    1. 从 [-1, 1] 映射到 [0, 1]: (data + 1) / 2
    2. 还原到原始范围: data * (max - min) + min
    
    参数:
        ndata: 归一化数据
        stats: 统计信息字典，包含 'min' 和 'max'
    
    返回:
        data: 原始范围的数据
    """
    ndata = (ndata + 1) / 2
    data = ndata * (stats['max'].to(ndata) - stats['min'].to(ndata)) + stats['min'].to(ndata)
    return data


#################################################################################
#                             文件路径工具                                         #
#################################################################################

def get_data_path(data_folder: str, f: str, time: int, data_type: str = "image"):
    """
    生成数据文件的完整路径
    
    参数:
        data_folder: 数据根目录
        f: 轨迹文件夹名
        time: 时间步
        data_type: 数据类型，默认 "image"
    
    返回:
        完整的文件路径
    
    示例:
        get_data_path("/data", "traj_001", 5, "image")
        -> "/data/traj_001/5.jpg"
    """
    data_ext = {
        "image": ".jpg",
        # 可以添加更多数据类型
    }
    return os.path.join(data_folder, f, f"{str(time)}{data_ext[data_type]}")


#################################################################################
#                             坐标变换工具                                         #
#################################################################################

def yaw_rotmat(yaw: float) -> np.ndarray:
    """
    生成 2D 旋转矩阵（3x3，z 轴旋转）
    
    绕 z 轴旋转 yaw 角度的旋转矩阵
    
    参数:
        yaw: 旋转角度（弧度）
    
    返回:
        旋转矩阵 [3, 3]
        | cos(yaw)  -sin(yaw)  0 |
        | sin(yaw)   cos(yaw)  0 |
        |    0          0      1 |
    """
    return np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
    )


def angle_difference(theta1, theta2):
    """
    计算两个角度之间的差值，结果在 [-pi, pi] 范围内
    
    处理角度环绕问题，例如:
    - angle_difference(350°, 10°) = 20°（而非 -340°）
    
    参数:
        theta1: 起始角度（弧度）
        theta2: 目标角度（弧度）
    
    返回:
        角度差 delta_theta，在 [-pi, pi] 范围内
    """
    delta_theta = theta2 - theta1
    # 将结果限制在 [-pi, pi] 范围内
    delta_theta = delta_theta - 2 * np.pi * np.floor((delta_theta + np.pi) / (2 * np.pi))
    return delta_theta


def get_delta_np(actions):
    """
    计算动作序列的增量（差分）
    
    将绝对动作转换为相邻时间步之间的增量
    
    参数:
        actions: 动作序列 [T, D]
    
    返回:
        delta: 动作增量 [T, D]
            第一个时间步的增量相对于原点 (0, 0, ...)
    
    示例:
        actions = [[1, 0], [3, 1], [6, 3]]
        delta = [[1, 0], [2, 1], [3, 2]]
    """
    # 在开头添加零向量（原点）
    ex_actions = np.concatenate((np.zeros((1, actions.shape[1])), actions), axis=0)
    # 计算差分
    delta = ex_actions[1:] - ex_actions[:-1]
    return delta


def to_local_coords(
    positions: np.ndarray, curr_pos: np.ndarray, curr_yaw: float
) -> np.ndarray:
    """
    将全局坐标转换为局部坐标
    
    以当前位置为原点，当前朝向为 x 轴正方向
    
    参数:
        positions: 要转换的位置 [N, 2] 或 [N, 3]
        curr_pos: 当前位置（新原点）[2] 或 [3]
        curr_yaw: 当前朝向（弧度）
    
    返回:
        局部坐标系下的位置 [N, 2] 或 [N, 3]
    
    计算过程:
    1. 平移：positions - curr_pos（以当前位置为原点）
    2. 旋转：乘以旋转矩阵（以当前朝向为 x 轴）
    """
    rotmat = yaw_rotmat(curr_yaw)
    
    # 根据输入维度选择合适的旋转矩阵
    if positions.shape[-1] == 2:
        rotmat = rotmat[:2, :2]  # 2D 旋转
    elif positions.shape[-1] == 3:
        pass  # 3D 旋转（保持不变）
    else:
        raise ValueError

    # 平移后旋转
    return (positions - curr_pos).dot(rotmat)


def calculate_delta_yaw(unnorm_actions):
    """
    计算轨迹点之间的朝向变化
    
    根据位置序列计算每一步的朝向角，然后计算朝向的增量
    
    参数:
        unnorm_actions: 未归一化的动作 [B, T, 2+]
    
    返回:
        delta_yaw: 朝向增量 [B, T, 1]
    """
    x = unnorm_actions[..., 0]
    y = unnorm_actions[..., 1]
    
    # 计算每个位置指向的方向
    yaw = torch.atan2(y, x).unsqueeze(-1)
    
    # 在开头添加零（初始朝向）
    delta_yaw = torch.cat((torch.zeros(yaw.shape[0], 1, yaw.shape[2]).to(yaw.device), yaw), dim=1)
    
    # 计算朝向增量
    delta_yaw = delta_yaw[:, 1:, :] - delta_yaw[:, :-1, :]
    
    return delta_yaw


#################################################################################
#                             预测结果保存                                         #
#################################################################################

def save_planning_pred(dataset_save_output_dir, B, idxs, obs_image, goal_image, preds, deltas, loss, gt_actions, plan_iter=0):
    """
    保存规划预测结果到磁盘
    
    参数:
        dataset_save_output_dir: 保存目录
        B: 批次大小
        idxs: 样本索引
        obs_image: 观察图像
        goal_image: 目标图像
        preds: 模型预测
        deltas: 预测的动作增量
        loss: 损失值
        gt_actions: 真实动作
        plan_iter: 规划迭代次数
    """
    for batch_idx, idx in enumerate(idxs.flatten()):
        sample_idx = int(idx)
        sample_folder = os.path.join(dataset_save_output_dir, f'id_{sample_idx}')
        os.makedirs(sample_folder, exist_ok=True)
        
        # 组织要保存的数据
        preds_save = {
            'obs_image': obs_image[batch_idx],
            'goal_image': goal_image[batch_idx],
            'nwm_preds': preds[batch_idx],
            'deltas': deltas[batch_idx],
            'loss': loss[batch_idx],
            'gt_actions': gt_actions[batch_idx],
        }
        
        preds_file = os.path.join(sample_folder, f"preds_{plan_iter}.pth")
        torch.save(preds_save, preds_file)

        
#################################################################################
#                             图像预处理                                           #
#################################################################################

class CenterCropAR:
    """
    按指定宽高比中心裁剪图像
    
    根据图像的方向（横向或纵向）进行中心裁剪，
    使得裁剪后的图像满足指定的宽高比
    
    参数:
        ar: 目标宽高比，默认 4/3
    """
    def __init__(self, ar: float = IMAGE_ASPECT_RATIO):
        self.ar = ar

    def __call__(self, img: Image.Image):
        """
        对图像进行中心裁剪
        
        参数:
            img: 输入 PIL 图像
        
        返回:
            裁剪后的图像
        """
        w, h = img.size
        if w > h:
            # 横向图像：保持高度，按比例裁剪宽度
            img = TF.center_crop(img, (h, int(h * self.ar)))
        else:
            # 纵向图像：保持宽度，按比例裁剪高度
            img = TF.center_crop(img, (int(w / self.ar), w))
        return img


# 标准图像预处理流程
# 用于将原始图像转换为模型输入格式
transform = transforms.Compose([
    CenterCropAR(),                     # 1. 按 4:3 比例中心裁剪
    transforms.Resize((224, 224)),      # 2. 缩放到 224x224
    transforms.ToTensor(),              # 3. 转换为张量 [0, 1]
    transforms.Normalize(               # 4. 归一化到 [-1, 1]
        mean=[0.5, 0.5, 0.5], 
        std=[0.5, 0.5, 0.5], 
        inplace=True
    ),
])

# 图像反归一化（用于可视化）
# 将 [-1, 1] 范围的张量转换回 [0, 1]
unnormalize = transforms.Normalize(
    mean=[-0.5 / 0.5, -0.5 / 0.5, -0.5 / 0.5],  # -mean/std
    std=[1 / 0.5, 1 / 0.5, 1 / 0.5]              # 1/std
)
