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
NWM 数据集模块
=============================================================================

概述:
----
本模块定义了用于训练和评估 NWM 模型的数据集类。
数据集主要处理机器人导航场景中的图像序列和轨迹数据。

数据组织结构:
-----------
data_folder/
├── trajectory_1/
│   ├── 0.jpg          # 时间步 0 的图像
│   ├── 1.jpg          # 时间步 1 的图像
│   ├── ...
│   └── traj_data.pkl  # 轨迹元数据（位置、朝向等）
├── trajectory_2/
│   └── ...
└── ...

data_split_folder/
└── traj_names.txt     # 当前数据划分包含的轨迹名称列表

主要类:
------
1. BaseDataset: 基础数据集类，定义通用功能
2. TrainingDataset: 训练数据集，用于模型训练
3. EvalDataset: 评估数据集，用于生成评估
4. TrajectoryEvalDataset: 轨迹评估数据集

核心概念:
--------
- context_size: 上下文帧数量（历史观察）
- goals_per_obs: 每个观察采样的目标数量
- min/max_dist_cat: 目标距离范围（时间步）
- len_traj_pred: 预测轨迹长度

=============================================================================
"""

import numpy as np
import torch
import os
from PIL import Image
from typing import Tuple
import yaml
import pickle
import tqdm
from torch.utils.data import Dataset
from misc import angle_difference, get_data_path, get_delta_np, normalize_data, to_local_coords


class BaseDataset(Dataset):
    """
    基础数据集类
    
    提供所有数据集类共用的功能，包括:
    - 数据索引构建
    - 轨迹数据加载
    - 动作计算
    
    参数:
        data_folder: 数据根目录路径
        data_split_folder: 数据划分配置目录
        dataset_name: 数据集名称（用于查找配置）
        image_size: 图像尺寸 (H, W)
        min_dist_cat: 最小目标距离（时间步）
        max_dist_cat: 最大目标距离（时间步）
        len_traj_pred: 轨迹预测长度
        traj_stride: 轨迹采样步长
        context_size: 上下文帧数量
        transform: 图像预处理变换
        traj_names: 轨迹名称文件名
        normalize: 是否对动作进行归一化
        predefined_index: 预定义索引文件路径（用于可复现评估）
        goals_per_obs: 每个观察采样的目标数量
    """
    def __init__(
        self,
        data_folder: str,
        data_split_folder: str,
        dataset_name: str,
        image_size: Tuple[int, int],
        min_dist_cat: int,
        max_dist_cat: int,
        len_traj_pred: int,
        traj_stride: int, 
        context_size: int,
        transform: object,
        traj_names: str,
        normalize: bool = True,
        predefined_index: list = None,
        goals_per_obs: int = 1,
    ):
        self.data_folder = data_folder
        self.data_split_folder = data_split_folder
        self.dataset_name = dataset_name
        self.goals_per_obs = goals_per_obs

        # ========== 加载轨迹名称列表 ==========
        # traj_names.txt 包含当前数据划分中所有轨迹的名称
        traj_names_file = os.path.join(data_split_folder, traj_names)
        with open(traj_names_file, "r") as f:
            file_lines = f.read()
            self.traj_names = file_lines.split("\n")
        if "" in self.traj_names:
            self.traj_names.remove("")  # 移除空行

        # ========== 基本参数设置 ==========
        self.image_size = image_size
        
        # 目标距离类别（可选择的时间步范围）
        self.distance_categories = list(range(min_dist_cat, max_dist_cat + 1))
        self.min_dist_cat = self.distance_categories[0]
        self.max_dist_cat = self.distance_categories[-1]
        
        self.len_traj_pred = len_traj_pred  # 预测轨迹长度
        self.traj_stride = traj_stride      # 采样步长

        self.context_size = context_size    # 上下文帧数
        self.normalize = normalize          # 是否归一化动作

        # ========== 加载数据配置 ==========
        # data_config.yaml 包含每个数据集的特定配置（如 metric_waypoint_spacing）
        with open("config/data_config.yaml", "r") as f:
            all_data_config = yaml.safe_load(f)

        dataset_names = list(all_data_config.keys())
        dataset_names.sort()
        self.data_config = all_data_config[self.dataset_name]
        self.transform = transform
        
        # 构建数据索引
        self._load_index(predefined_index)
        
        # ========== 动作统计信息（用于归一化）==========
        self.ACTION_STATS = {}
        for key in all_data_config['action_stats']:
            self.ACTION_STATS[key] = np.expand_dims(all_data_config['action_stats'][key], axis=0)

    def _load_index(self, predefined_index) -> None:
        """
        加载或构建数据索引
        
        索引格式: (轨迹名称, 当前时间, 最小目标距离, 最大目标距离)
        
        参数:
            predefined_index: 预定义索引文件路径，用于可复现的评估
        """
        if predefined_index:
            # 使用预定义索引（确保评估可复现）
            print(f"****** Using a predefined evaluation index... {predefined_index}******")
            with open(predefined_index, "rb") as f:
                self.index_to_data = pickle.load(f)
                return
        else:
            # 构建新索引
            print("****** Evaluating from NON PREDEFINED index... ******")
            index_to_data_path = os.path.join(
                self.data_split_folder,
                f"dataset_dist_{self.min_dist_cat}_to_{self.max_dist_cat}_n{self.context_size}_len_traj_pred_{self.len_traj_pred}.pkl",
            )
            
            self.index_to_data, self.goals_index = self._build_index()
            
            # 保存索引以便后续使用
            with open(index_to_data_path, "wb") as f:
                pickle.dump((self.index_to_data, self.goals_index), f)

    def _build_index(self, use_tqdm: bool = False):
        """
        构建数据索引
        
        遍历所有轨迹，生成有效的采样点索引
        
        返回:
            samples_index: 采样点索引列表
                [(轨迹名, 当前时间, 最小目标距离, 最大目标距离), ...]
            goals_index: 目标点索引列表
                [(轨迹名, 时间), ...]
        """
        samples_index = []
        goals_index = []

        for traj_name in tqdm.tqdm(self.traj_names, disable=not use_tqdm, dynamic_ncols=True):
            # 加载轨迹数据
            traj_data = self._get_trajectory(traj_name)
            traj_len = len(traj_data["position"])
            
            # 构建目标索引（轨迹中所有时间点都可作为目标）
            for goal_time in range(0, traj_len):
                goals_index.append((traj_name, goal_time))

            # 构建采样索引
            # begin_time: 需要 context_size 个历史帧
            # end_time: 需要 len_traj_pred 个未来帧用于预测
            begin_time = self.context_size - 1
            end_time = traj_len - self.len_traj_pred
            
            for curr_time in range(begin_time, end_time, self.traj_stride):
                # 计算当前时间点的有效目标距离范围
                max_goal_distance = min(self.max_dist_cat, traj_len - curr_time - 1)
                min_goal_distance = max(self.min_dist_cat, -curr_time)
                samples_index.append((traj_name, curr_time, min_goal_distance, max_goal_distance))

        return samples_index, goals_index
  
    def _get_trajectory(self, trajectory_name):
        """
        加载轨迹数据
        
        参数:
            trajectory_name: 轨迹名称
        
        返回:
            traj_data: 轨迹数据字典，包含:
                - position: 位置序列 [T, 2] 或 [T, 3]
                - yaw: 朝向序列 [T] 或 [T, 1]
        """
        with open(os.path.join(self.data_folder, trajectory_name, "traj_data.pkl"), "rb") as f:
            traj_data = pickle.load(f)
        # 转换为 float 类型
        for k, v in traj_data.items():
            traj_data[k] = v.astype('float')
        return traj_data

    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.index_to_data)

    def _compute_actions(self, traj_data, curr_time, goal_time):
        """
        计算动作（相对位姿变化）
        
        将全局坐标系下的轨迹转换为以当前位置为原点的局部坐标系
        
        参数:
            traj_data: 轨迹数据字典
            curr_time: 当前时间步
            goal_time: 目标时间步（可以是数组）
        
        返回:
            actions: 从当前时间到未来的相对动作 [len_traj_pred, 3]
                - 3 维: (delta_x, delta_y, delta_yaw)
            goal_pos: 目标位置的相对坐标 [num_goals, 3]
        
        坐标变换说明:
        - 以当前位置为原点
        - 以当前朝向为 x 轴正方向
        - 所有位置和朝向都转换到这个局部坐标系
        """
        # 提取轨迹数据
        start_index = curr_time
        end_index = curr_time + self.len_traj_pred + 1
        yaw = traj_data["yaw"][start_index:end_index]
        positions = traj_data["position"][start_index:end_index]
        goal_pos = traj_data["position"][goal_time]
        goal_yaw = traj_data["yaw"][goal_time]

        # 处理 yaw 的维度
        if len(yaw.shape) == 2:
            yaw = yaw.squeeze(1)

        # 验证数据长度
        if yaw.shape != (self.len_traj_pred + 1,):
            raise ValueError("is used?")

        # ========== 坐标转换 ==========
        # 将位置转换到局部坐标系
        waypoints_pos = to_local_coords(positions, positions[0], yaw[0])
        
        # 计算相对朝向变化
        waypoints_yaw = angle_difference(yaw[0], yaw)
        
        # 组合动作: [x, y, yaw]
        actions = np.concatenate([waypoints_pos, waypoints_yaw.reshape(-1, 1)], axis=-1)
        actions = actions[1:]  # 移除当前时刻（动作从下一时刻开始）
        
        # 计算目标位置的相对坐标
        goal_pos = to_local_coords(goal_pos, positions[0], yaw[0])
        goal_yaw = angle_difference(yaw[0], goal_yaw)
        
        # ========== 归一化 ==========
        if self.normalize:
            # 使用数据集特定的 waypoint_spacing 进行归一化
            actions[:, :2] /= self.data_config["metric_waypoint_spacing"]
            goal_pos[:, :2] /= self.data_config["metric_waypoint_spacing"]
        
        goal_pos = np.concatenate([goal_pos, goal_yaw.reshape(-1, 1)], axis=-1)
        return actions, goal_pos    


class TrainingDataset(BaseDataset):
    """
    训练数据集
    
    用于 NWM 模型训练，返回:
    - 上下文图像序列（历史帧）
    - 目标图像（未来帧）
    - 目标位置信息
    - 相对时间
    
    数据采样策略:
    - 每个样本随机采样 goals_per_obs 个目标
    - 目标距离在 [min_dist_cat, max_dist_cat] 范围内随机选择
    """
    def __init__(
        self,
        data_folder: str,
        data_split_folder: str,
        dataset_name: str,
        image_size: Tuple[int, int],
        min_dist_cat: int,
        max_dist_cat: int,
        len_traj_pred: int,
        traj_stride: int, 
        context_size: int,
        transform: object,
        traj_names: str = 'traj_names.txt',
        normalize: bool = True,
        predefined_index: list = None,
        goals_per_obs: int = 1,
    ):
        super().__init__(data_folder, data_split_folder, dataset_name, image_size, min_dist_cat, max_dist_cat,
            len_traj_pred, traj_stride, context_size, transform, traj_names, normalize, predefined_index, goals_per_obs)


    def __getitem__(self, i: int) -> Tuple[torch.Tensor]:
        """
        获取单个训练样本
        
        参数:
            i: 样本索引
        
        返回:
            obs_image: 观察图像序列 [context_size + goals_per_obs, C, H, W]
                - 前 context_size 帧是上下文
                - 后 goals_per_obs 帧是目标
            goal_pos: 目标位置 [goals_per_obs, 3]
            rel_time: 相对时间 [goals_per_obs]
        """
        try:
            # 获取当前样本的索引信息
            f_curr, curr_time, min_goal_dist, max_goal_dist = self.index_to_data[i]
            
            # ========== 随机采样目标 ==========
            # 在有效范围内随机选择 goals_per_obs 个目标距离
            goal_offset = np.random.randint(min_goal_dist, max_goal_dist + 1, size=(self.goals_per_obs))
            goal_time = (curr_time + goal_offset).astype('int')
            
            # 相对时间归一化（除以固定常数 128）
            # TODO: 这个常数应该放到配置文件中
            rel_time = (goal_offset).astype('float') / (128.)

            # ========== 构建图像时间序列 ==========
            # 上下文时间点: [curr_time - context_size + 1, ..., curr_time]
            context_times = list(range(curr_time - self.context_size + 1, curr_time + 1))
            
            # 构建 (轨迹名, 时间) 对
            context = [(f_curr, t) for t in context_times] + [(f_curr, t) for t in goal_time]

            # ========== 加载并预处理图像 ==========
            obs_image = torch.stack([
                self.transform(Image.open(get_data_path(self.data_folder, f, t))) 
                for f, t in context
            ])

            # ========== 加载轨迹数据并计算动作 ==========
            curr_traj_data = self._get_trajectory(f_curr)
            _, goal_pos = self._compute_actions(curr_traj_data, curr_time, goal_time)
            
            # 对目标位置进行额外的归一化
            goal_pos[:, :2] = normalize_data(goal_pos[:, :2], self.ACTION_STATS)

            return (
                torch.as_tensor(obs_image, dtype=torch.float32),
                torch.as_tensor(goal_pos, dtype=torch.float32),
                torch.as_tensor(rel_time, dtype=torch.float32),
            )
        except Exception as e:
            print(f"Exception in {self.dataset_name}", e)
            raise Exception(e)


class EvalDataset(BaseDataset):
    """
    评估数据集
    
    用于评估模型的图像生成质量，返回:
    - 上下文图像序列
    - 未来真实图像序列（用于对比）
    - 动作增量序列
    
    与训练数据集的区别:
    - 返回连续的未来帧序列而非随机采样的目标
    - 用于计算 FID、LPIPS 等指标
    """
    def __init__(
        self,
        data_folder: str,
        data_split_folder: str,
        dataset_name: str,
        image_size: Tuple[int, int],
        min_dist_cat: int,
        max_dist_cat: int,
        len_traj_pred: int,
        traj_stride: int, 
        context_size: int,
        transform: object,
        traj_names: str,
        normalize: bool = True,
        predefined_index: list = None,
        goals_per_obs: int = 1,
    ):
        super().__init__(data_folder, data_split_folder, dataset_name, image_size, min_dist_cat, max_dist_cat,
            len_traj_pred, traj_stride, context_size, transform, traj_names, normalize, predefined_index, goals_per_obs)
  
    def __getitem__(self, i: int) -> Tuple[torch.Tensor]:
        """
        获取单个评估样本
        
        参数:
            i: 样本索引
        
        返回:
            idx: 样本索引 [1]（用于日志记录）
            obs_image: 上下文图像序列 [context_size, C, H, W]
            pred_image: 未来真实图像序列 [len_traj_pred, C, H, W]
            delta: 动作增量序列 [len_traj_pred, 3]
        """
        try:
            f_curr, curr_time, _, _ = self.index_to_data[i]
            
            # 构建时间点序列
            context_times = list(range(curr_time - self.context_size + 1, curr_time + 1))
            pred_times = list(range(curr_time + 1, curr_time + self.len_traj_pred + 1))
            
            context = [(f_curr, t) for t in context_times]
            pred = [(f_curr, t) for t in pred_times]

            # 加载图像
            obs_image = torch.stack([
                self.transform(Image.open(get_data_path(self.data_folder, f, t))) 
                for f, t in context
            ])
            pred_image = torch.stack([
                self.transform(Image.open(get_data_path(self.data_folder, f, t))) 
                for f, t in pred
            ])

            # 计算动作
            curr_traj_data = self._get_trajectory(f_curr)
            actions, _ = self._compute_actions(curr_traj_data, curr_time, np.array([curr_time+1]))  # 目标参数是占位符
            
            # 归一化并计算增量
            actions[:, :2] = normalize_data(actions[:, :2], self.ACTION_STATS)
            delta = get_delta_np(actions)  # 计算相邻时间步之间的差分

            return (
                torch.tensor([i], dtype=torch.float32),  # 索引，用于日志
                torch.as_tensor(obs_image, dtype=torch.float32),
                torch.as_tensor(pred_image, dtype=torch.float32),
                torch.as_tensor(delta, dtype=torch.float32),
            )
        except Exception as e:
            print(f"Exception in {self.dataset_name}", e)
            raise Exception(e)
        

class TrajectoryEvalDataset(BaseDataset):
    """
    轨迹评估数据集
    
    用于评估模型的轨迹规划能力，返回:
    - 上下文图像序列
    - 单个目标图像
    - 完整的动作序列
    - 目标位置信息
    
    与 EvalDataset 的区别:
    - 每次只返回一个目标图像
    - 包含完整的轨迹动作序列
    - 用于评估导航规划性能
    """
    def __init__(
        self,
        data_folder: str,
        data_split_folder: str,
        dataset_name: str,
        image_size: Tuple[int, int],
        min_dist_cat: int,
        max_dist_cat: int,
        len_traj_pred: int,
        traj_stride: int, 
        context_size: int,
        transform: object,
        traj_names: str,
        normalize: bool = True,
        predefined_index: list = None,
        goals_per_obs: int = 1,
    ):
        super().__init__(data_folder, data_split_folder, dataset_name, image_size, min_dist_cat, max_dist_cat,
            len_traj_pred, traj_stride, context_size, transform, traj_names, normalize, predefined_index, goals_per_obs)

   
    def _sample_goal(self, trajectory_name, curr_time, min_goal_dist, max_goal_dist):
        """
        从同一轨迹的未来采样一个目标
        
        参数:
            trajectory_name: 轨迹名称
            curr_time: 当前时间
            min_goal_dist: 最小目标距离
            max_goal_dist: 最大目标距离
        
        返回:
            trajectory_name: 轨迹名称
            goal_time: 目标时间
            goal_is_negative: 是否为负样本（始终为 False）
        """
        goal_offset = np.random.randint(min_goal_dist, max_goal_dist + 1)
        goal_time = curr_time + int(goal_offset)
        return trajectory_name, goal_time, False

    def __getitem__(self, i: int) -> Tuple[torch.Tensor]:
        """
        获取单个轨迹评估样本
        
        参数:
            i: 样本索引
        
        返回:
            idx: 样本索引 [1]
            obs_image: 上下文图像序列 [context_size, C, H, W]
            goal_image: 目标图像 [1, C, H, W]
            actions: 动作序列 [len_traj_pred, 3]
            goal_pos: 目标位置 [1, 3]
        """
        try:
            f_curr, curr_time, min_goal_dist, max_goal_dist = self.index_to_data[i]
            
            # 采样目标
            f_goal, goal_time, _ = self._sample_goal(f_curr, curr_time, min_goal_dist, max_goal_dist)

            # 构建时间点序列
            context_times = list(range(curr_time - self.context_size + 1, curr_time + 1))           
            context = [(f_curr, t) for t in context_times]

            # 加载图像
            obs_image = torch.stack([
                self.transform(Image.open(get_data_path(self.data_folder, f, t))) 
                for f, t in context
            ])
            goal_image = self.transform(
                Image.open(get_data_path(self.data_folder, f_goal, goal_time))
            ).unsqueeze(0)
            
            # 计算动作
            curr_traj_data = self._get_trajectory(f_curr)
            actions, goal_pos = self._compute_actions(curr_traj_data, curr_time, np.array([goal_time]))

            return (
                torch.tensor([i], dtype=torch.float32),  # 索引，用于日志
                torch.as_tensor(obs_image, dtype=torch.float32),
                torch.as_tensor(goal_image, dtype=torch.float32),
                torch.as_tensor(actions, dtype=torch.float32),
                torch.as_tensor(goal_pos, dtype=torch.float32),
            )
        except Exception as e:
            print(f"Exception in {self.dataset_name}", e)
            raise Exception(e)
