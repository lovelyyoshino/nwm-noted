# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
#

"""
=============================================================================
分布式训练工具模块
=============================================================================

本模块提供 PyTorch 分布式训练的工具函数和类，包括:

1. 分布式环境初始化:
   - init_distributed: 初始化分布式训练环境
   - 支持 torchrun、SLURM 和单机模式

2. 分布式工具函数:
   - get_world_size: 获取总进程数
   - get_rank: 获取当前进程编号
   - is_main_process: 判断是否为主进程

3. 训练监控工具:
   - SmoothedValue: 平滑值跟踪器
   - MetricLogger: 指标日志记录器

4. 分布式同步:
   - sync_fid_loss_fns: 跨进程同步 FID 损失函数

分布式训练概念:
--------------
- world_size: 总进程数（通常等于 GPU 数量）
- rank: 当前进程的全局编号 [0, world_size)
- local_rank: 当前进程在本机的编号 [0, 本机GPU数)

=============================================================================
"""

import torch
import torch.distributed as dist
from torcheval.metrics import FrechetInceptionDistance

from collections import defaultdict, deque
import os
import datetime
import builtins
from logging import getLogger
import pickle
import time

logger = getLogger()


#################################################################################
#                             分布式环境检查                                       #
#################################################################################

def is_dist_avail_and_initialized():
    """
    检查分布式环境是否可用且已初始化
    
    返回:
        bool: 如果分布式已初始化则返回 True
    """
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def get_world_size():
    """
    获取分布式训练的总进程数
    
    返回:
        int: 总进程数，如果未初始化则返回 1
    """
    if not is_dist_avail_and_initialized():
        return 1
    return dist.get_world_size()


def get_rank():
    """
    获取当前进程的全局编号
    
    返回:
        int: 当前进程的 rank，如果未初始化则返回 0
    """
    if not is_dist_avail_and_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    """
    判断当前进程是否为主进程（rank 0）
    
    主进程通常负责:
    - 日志输出
    - 模型保存
    - 可视化
    
    返回:
        bool: 如果是主进程则返回 True
    """
    return get_rank() == 0


def setup_for_distributed(is_master):
    """
    设置分布式打印行为
    
    只让主进程（master）打印输出，避免日志混乱
    
    参数:
        is_master: 是否为主进程
    """
    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        # 如果进程数大于 8，强制所有进程都打印（调试用）
        force = force or (get_world_size() > 8)
        if is_master or force:
            # 添加时间戳
            now = datetime.datetime.now().time()
            builtin_print('[{}] '.format(now), end='')
            builtin_print(*args, **kwargs)

    builtins.print = print


#################################################################################
#                             分布式环境初始化                                     #
#################################################################################

def init_distributed(port=37124, rank_and_world_size=(None, None)):
    """
    初始化分布式训练环境
    
    支持三种启动模式:
    1. torchrun: 使用 RANK、WORLD_SIZE、LOCAL_RANK 环境变量
    2. SLURM: 使用 SLURM_PROCID、SLURM_NTASKS 等环境变量
    3. 单机模式: 如果以上都不满足，默认单 GPU 训练
    
    参数:
        port: 通信端口，默认 37124
        rank_and_world_size: 可选的 (rank, world_size) 元组
    
    返回:
        world_size: 总进程数
        rank: 当前进程编号
        gpu: 当前使用的 GPU 编号
        True: 初始化成功标志
    
    使用示例:
        # 使用 torchrun 启动
        torchrun --nproc_per_node=4 train.py
        
        # 使用 SLURM 启动
        srun -n 8 python train.py
    """
    rank, world_size = rank_and_world_size
    dist_url = 'env://'
    
    # 设置通信端口
    os.environ['MASTER_PORT'] = os.environ.get('MASTER_PORT', str(port))
    print("Using port", os.environ['MASTER_PORT'])

    # ========== 方式 1: torchrun 启动 ==========
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        try:
            rank = int(os.environ["RANK"])         # 全局 rank
            world_size = int(os.environ["WORLD_SIZE"])  # 总进程数
            gpu = int(os.environ["LOCAL_RANK"])    # 本机 GPU 编号
        except Exception:
            logger.info('torchrun env vars not sets')

    # ========== 方式 2: SLURM 启动 ==========
    elif "SLURM_PROCID" in os.environ:
        try:
            world_size = int(os.environ['SLURM_NTASKS'])
            rank = int(os.environ['SLURM_PROCID'])
            gpu = rank % torch.cuda.device_count()  # 循环分配 GPU
            
            # 设置主节点地址
            if 'HOSTNAME' in os.environ:
                os.environ['MASTER_ADDR'] = os.environ['HOSTNAME']
            else:
                os.environ['MASTER_ADDR'] = '127.0.0.1'
        except Exception:
            logger.info('SLURM vars not set')
    
    # ========== 方式 3: 单机模式 ==========
    else:
        rank = 0
        world_size = 1
        gpu = 0
        os.environ['MASTER_ADDR'] = '127.0.0.1'

    # 设置当前进程使用的 GPU
    torch.cuda.set_device(gpu)

    # 初始化进程组
    # backend='nccl': 使用 NVIDIA NCCL 后端，针对 GPU 通信优化
    torch.distributed.init_process_group(
        backend='nccl',
        world_size=world_size,
        rank=rank,
        init_method=dist_url
    )

    # setup_for_distributed(rank == 0)  # 可选：设置只有主进程打印
    return world_size, rank, gpu, True


#################################################################################
#                             平滑值跟踪器                                         #
#################################################################################

class SmoothedValue(object):
    """
    平滑值跟踪器
    
    跟踪一系列值，提供滑动窗口平滑值和全局平均值
    用于监控训练过程中的损失、准确率等指标
    
    参数:
        window_size: 滑动窗口大小，默认 20
        fmt: 输出格式字符串
    
    属性:
        median: 滑动窗口中的中位数
        avg: 滑动窗口中的平均值
        global_avg: 全局平均值
        max: 滑动窗口中的最大值
        value: 最新值
    """

    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)  # 滑动窗口
        self.total = 0.0   # 累积总和
        self.count = 0     # 累积计数
        self.fmt = fmt

    def update(self, value, n=1):
        """
        更新跟踪值
        
        参数:
            value: 新值
            n: 样本数量（用于加权）
        """
        self.deque.append(value)
        self.count += n
        self.total += value * n

    def synchronize_between_processes(self):
        """
        跨进程同步统计信息
        
        警告: 不同步滑动窗口 (deque)，只同步全局累积值
        """
        if not is_dist_avail_and_initialized():
            return
        # 创建包含 count 和 total 的张量
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        dist.barrier()  # 等待所有进程
        dist.all_reduce(t)  # 全局归约
        t = t.tolist()
        self.count = int(t[0])
        self.total = t[1]

    @property
    def median(self):
        """滑动窗口中位数"""
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        """滑动窗口平均值"""
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        """全局平均值"""
        return self.total / self.count

    @property
    def max(self):
        """滑动窗口最大值"""
        return max(self.deque)

    @property
    def value(self):
        """最新值"""
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median,
            avg=self.avg,
            global_avg=self.global_avg,
            max=self.max,
            value=self.value)


#################################################################################
#                             指标日志记录器                                       #
#################################################################################

class MetricLogger(object):
    """
    指标日志记录器
    
    管理多个 SmoothedValue 指标，提供统一的更新和输出接口
    
    参数:
        delimiter: 输出时指标之间的分隔符
    
    使用示例:
        metric_logger = MetricLogger()
        for batch in loader:
            loss = train_step(batch)
            metric_logger.update(loss=loss.item(), lr=optimizer.lr)
        print(metric_logger)
    """
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)  # 指标字典
        self.delimiter = delimiter

    def update(self, **kwargs):
        """
        更新指标值
        
        参数:
            **kwargs: 指标名称和值的键值对
        """
        for k, v in kwargs.items():
            if v is None:
                continue
            if isinstance(v, torch.Tensor):
                v = v.item()
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, attr):
        """允许通过属性访问指标"""
        if attr in self.meters:
            return self.meters[attr]
        if attr in self.__dict__:
            return self.__dict__[attr]
        raise AttributeError("'{}' object has no attribute '{}'".format(
            type(self).__name__, attr))

    def __str__(self):
        """格式化输出所有指标"""
        loss_str = []
        for name, meter in self.meters.items():
            loss_str.append(
                "{}: {}".format(name, str(meter))
            )
        return self.delimiter.join(loss_str)

    def synchronize_between_processes(self):
        """跨进程同步所有指标"""
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        """添加自定义指标"""
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        """
        带日志的迭代器
        
        每隔 print_freq 步打印一次训练状态
        
        参数:
            iterable: 数据迭代器
            print_freq: 打印频率
            header: 日志头部信息
        
        生成:
            迭代器中的每个元素
        """
        i = 0
        if not header:
            header = ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')   # 迭代时间
        data_time = SmoothedValue(fmt='{avg:.4f}')   # 数据加载时间
        
        # 格式化字符串
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        log_msg = [
            header,
            '[{0' + space_fmt + '}/{1}]',
            'eta: {eta}',
            '{meters}',
            'time: {time}',
            'data: {data}'
        ]
        if torch.cuda.is_available():
            log_msg.append('max mem: {memory:.0f}')
        log_msg = self.delimiter.join(log_msg)
        MB = 1024.0 * 1024.0
        
        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            
            if i % print_freq == 0 or i == len(iterable) - 1:
                # 计算预计剩余时间
                eta_seconds = iter_time.global_avg * (len(iterable) - i)
                eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
                
                if torch.cuda.is_available():
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time),
                        memory=torch.cuda.max_memory_allocated() / MB))
                else:
                    print(log_msg.format(
                        i, len(iterable), eta=eta_string,
                        meters=str(self),
                        time=str(iter_time), data=str(data_time)))
            i += 1
            end = time.time()
            
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('{} Total time: {} ({:.4f} s / it)'.format(
            header, total_time_str, total_time / len(iterable)))
        self.update(total_time=total_time)


#################################################################################
#                             FID 同步工具                                         #
#################################################################################

def sync_fid_loss_fns(fid_loss_fn, device="cuda"):
    """
    跨进程同步 FID 损失函数指标
    
    FID (Frechet Inception Distance) 需要收集所有进程的特征统计信息
    才能计算最终的 FID 分数
    
    参数:
        fid_loss_fn: 本地 FID 损失函数字典
            格式: {时间秒数: FrechetInceptionDistance 对象}
        device: 计算设备
    
    返回:
        final_fid_loss_fn: 合并后的 FID 损失函数字典
    """
    if not is_dist_avail_and_initialized():
        return fid_loss_fn

    # 序列化本地 FID 指标
    serialized_fid_loss_fn = pickle.dumps(fid_loss_fn)
    gathered_fid_loss_fn = [None] * dist.get_world_size()

    dist.barrier()  # 同步所有进程

    # 收集所有进程的 FID 指标
    dist.all_gather_object(gathered_fid_loss_fn, serialized_fid_loss_fn)
    
    # 创建新的 FID 指标对象（用于合并）
    final_fid_loss_fn = {
        1: FrechetInceptionDistance(feature_dim=2048).to(device),
        2: FrechetInceptionDistance(feature_dim=2048).to(device),
        4: FrechetInceptionDistance(feature_dim=2048).to(device),
        8: FrechetInceptionDistance(feature_dim=2048).to(device),
        16: FrechetInceptionDistance(feature_dim=2048).to(device),
    }

    # 合并所有进程的 FID 统计信息
    for serialized_fid_loss_fn in gathered_fid_loss_fn:
        curr_fid_loss_fn = pickle.loads(serialized_fid_loss_fn)
        for sec in [1, 2, 4, 8, 16]:
            sec_fid_loss_fn = curr_fid_loss_fn[sec]
            final_fid_loss_fn[sec].merge_state([sec_fid_loss_fn])
    
    return final_fid_loss_fn
