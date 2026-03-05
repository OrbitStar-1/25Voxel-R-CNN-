import torch
import torch.nn as nn


class HeightCompression(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES

    def forward(self, batch_dict):
        """
        Args:
             batch_dict:
                 encoded_spconv_tensor: sparse tensor from spconv backbone
        Returns:
            batch_dict:
                spatial_features: BEV feature map (batch_size, C, H, W)
        """
        encoded_spconv_tensor = batch_dict['encoded_spconv_tensor']
    
        # ========== 手动实现稀疏张量转稠密（适配所有spconv版本） ==========
        # 1. 获取稀疏张量的核心信息
        features = encoded_spconv_tensor.features  # (N, C) 特征值
        indices = encoded_spconv_tensor.indices    # (N, 4) 坐标 [batch_idx, x, y, z]
        spatial_shape = encoded_spconv_tensor.spatial_shape  # (H, W, D)
        batch_size = encoded_spconv_tensor.batch_size
    
        # 2. 创建稠密张量（初始化全零）
        C = features.shape[1]  # 原始32通道
        dense_tensor = torch.zeros(
            (batch_size, C, spatial_shape[0], spatial_shape[1], spatial_shape[2]),
            device=features.device, dtype=features.dtype
        )
    
        # 3. 手动填充稀疏特征到稠密张量
        batch_idx = indices[:, 0].long()
        x_idx = indices[:, 1].long()
        y_idx = indices[:, 2].long()
        z_idx = indices[:, 3].long()
        dense_tensor[batch_idx, :, x_idx, y_idx, z_idx] = features
        
        N, C, D, H, W = dense_tensor.shape
        spatial_features = dense_tensor.view(N, C * D, H, W)  # 32*40=1280通道

        # 3. 新增1x1卷积，将1280通道映射到256通道（不影响checkpoint）
        if not hasattr(self, 'channel_mapper'):
            self.channel_mapper = nn.Conv2d(C * D, 256, 1, 1, 0).to(features.device)
        spatial_features = self.channel_mapper(spatial_features)
        spatial_features = spatial_features[:, :256, :, :]

        assert spatial_features.shape[1] == 256, f"通道数错误：{spatial_features.shape[1]} ≠ 256"

        # 5. 保存结果
        batch_dict['spatial_features'] = spatial_features
        batch_dict['spatial_features_stride'] = 8
        return batch_dict
