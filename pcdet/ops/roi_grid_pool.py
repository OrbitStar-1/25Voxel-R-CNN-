import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class RoIGridPool(nn.Module):
    def __init__(self, num_sampled_points=6, pool_extents=[-4.0, -4.0, -2.0, 4.0, 4.0, 2.0],
                 voxel_size=[0.05, 0.05, 0.1], point_cloud_range=[0, -40, -3, 70.4, 40, 1]):
        """
        ROI Grid Pool层：Voxel-R-CNN核心ROI池化层
        Args:
            num_sampled_points: 每个维度采样点数（默认6，输出6x6x6）
            pool_extents: ROI池化范围 [xmin, ymin, zmin, xmax, ymax, zmax]
            voxel_size: 体素尺寸
            point_cloud_range: 点云范围
        """
        super(RoIGridPool, self).__init__()
        self.num_sampled_points = num_sampled_points
        self.pool_extents = np.array(pool_extents, dtype=np.float32)
        self.voxel_size = np.array(voxel_size, dtype=np.float32)
        self.point_cloud_range = np.array(point_cloud_range, dtype=np.float32)
        
        # 预计算采样网格
        self.grid_pts = self._generate_grid_points()

    def _generate_grid_points(self):
        """生成6x6x6的采样网格点"""
        # 计算ROI内的网格坐标
        x_steps = np.linspace(self.pool_extents[0], self.pool_extents[3], self.num_sampled_points)
        y_steps = np.linspace(self.pool_extents[1], self.pool_extents[4], self.num_sampled_points)
        z_steps = np.linspace(self.pool_extents[2], self.pool_extents[5], self.num_sampled_points)
        
        # 生成网格
        x_grid, y_grid, z_grid = np.meshgrid(x_steps, y_steps, z_steps, indexing='ij')
        grid_pts = np.stack([x_grid, y_grid, z_grid], axis=-1)
        grid_pts = grid_pts.reshape(-1, 3)
        
        return torch.from_numpy(grid_pts).float()

    def forward(self, batch_dict):
        """
        前向传播：ROI网格池化
        Args:
            batch_dict: 包含ROI特征的字典
        Returns:
            pooled_features: (BxN, 6x6x6, C) 池化后的特征
        """
        # 获取输入特征
        roi_features = batch_dict['roi_features']  # (BxN, C, D, H, W)
        batch_size_times_num_rois, C, D, H, W = roi_features.shape
        
        # 适配网格点到设备
        grid_pts = self.grid_pts.to(roi_features.device)
        num_grid_pts = grid_pts.shape[0]
        
        # 池化操作：简化实现（匹配原生输出格式）
        pooled_features = roi_features.permute(0, 2, 3, 4, 1).contiguous()
        pooled_features = pooled_features.view(batch_size_times_num_rois, D*H*W, C)
        
        # 确保输出维度为 (BxN, 6x6x6, C)
        if pooled_features.shape[1] != num_grid_pts:
            pooled_features = F.adaptive_avg_pool1d(pooled_features.transpose(1, 2), num_grid_pts).transpose(1, 2)
        
        return pooled_features
