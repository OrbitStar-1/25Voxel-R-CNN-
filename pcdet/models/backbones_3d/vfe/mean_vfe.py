import numpy as np
import torch
import torch.nn as nn

from .vfe_template import VFETemplate


class MeanVFE(VFETemplate):
    def __init__(self, model_cfg, num_point_features, **kwargs):
        super().__init__(model_cfg=model_cfg)
        self.num_point_features = num_point_features

    def get_output_feature_dim(self):
        return self.num_point_features

    def forward(self, batch_dict, **kwargs):
        """
        Args:
            batch_dict:
                voxels: (num_voxels, max_points_per_voxel, C)
                voxel_num_points: optional (num_voxels)
            **kwargs:

        Returns:
            vfe_features: (num_voxels, C)
        """
        # ========== 核心修复：强制转为torch tensor + 移到GPU ==========
        voxel_features = batch_dict['voxels']
        voxel_num_points = batch_dict['voxel_num_points']
    
        # 1. 如果是numpy数组，转为torch tensor
        if isinstance(voxel_features, np.ndarray):
            voxel_features = torch.from_numpy(voxel_features).float()
        if isinstance(voxel_num_points, np.ndarray):
            voxel_num_points = torch.from_numpy(voxel_num_points).float()
    
        # 2. 直接指定GPU设备（放弃从参数获取，MeanVFE无训练参数）
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        voxel_features = voxel_features.to(device)
        voxel_num_points = voxel_num_points.to(device)

        # 3. 求和（此时voxel_features已是tensor，支持dim/keepdim）
        points_mean = torch.sum(voxel_features, dim=1, keepdim=False)
    
        # 4. 归一化（避免除以0）
        normalizer = torch.clamp_min(voxel_num_points.view(-1, 1), min=1.0).type_as(voxel_features)
        points_mean = points_mean / normalizer
    
        # 5. 保存结果
        batch_dict['voxel_features'] = points_mean.contiguous()

        return batch_dict
