import torch
import torch.nn as nn
import torchsparse
import torchsparse.nn as spnn
from torchsparse import SparseTensor

class VoxelBackBone8x(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.input_channels = input_channels
        self.grid_size = grid_size  # [x, y, z] 顺序

        # 定义各层输出通道数（与原 spconv 版本一致）
        self.num_point_features = {
            'x_conv1': 16,
            'x_conv2': 32,
            'x_conv3': 64,
            'x_conv4': 64,
        }

        # 输入层
        self.conv_input = nn.Sequential(
            spnn.Conv3d(input_channels, 16, kernel_size=3, stride=1),
            spnn.BatchNorm(16),
            spnn.ReLU(True),
        )

        # conv1 (子流形卷积，stride=1)
        self.conv1 = nn.Sequential(
            spnn.Conv3d(16, 16, kernel_size=3, stride=1),
            spnn.BatchNorm(16),
            spnn.ReLU(True),
        )

        # conv2 (下采样，stride=2)
        self.conv2 = nn.Sequential(
            spnn.Conv3d(16, 32, kernel_size=3, stride=2),
            spnn.BatchNorm(32),
            spnn.ReLU(True),
            spnn.Conv3d(32, 32, kernel_size=3, stride=1),
            spnn.BatchNorm(32),
            spnn.ReLU(True),
            spnn.Conv3d(32, 32, kernel_size=3, stride=1),
            spnn.BatchNorm(32),
            spnn.ReLU(True),
        )

        # conv3 (下采样)
        self.conv3 = nn.Sequential(
            spnn.Conv3d(32, 64, kernel_size=3, stride=2),
            spnn.BatchNorm(64),
            spnn.ReLU(True),
            spnn.Conv3d(64, 64, kernel_size=3, stride=1),
            spnn.BatchNorm(64),
            spnn.ReLU(True),
            spnn.Conv3d(64, 64, kernel_size=3, stride=1),
            spnn.BatchNorm(64),
            spnn.ReLU(True),
        )

        # conv4 (下采样)
        self.conv4 = nn.Sequential(
            spnn.Conv3d(64, 64, kernel_size=3, stride=2, padding=(0,1,1)),
            spnn.BatchNorm(64),
            spnn.ReLU(True),
            spnn.Conv3d(64, 64, kernel_size=3, stride=1),
            spnn.BatchNorm(64),
            spnn.ReLU(True),
            spnn.Conv3d(64, 64, kernel_size=3, stride=1),
            spnn.BatchNorm(64),
            spnn.ReLU(True),
        )

        # 输出层（压缩到 BEV）
        self.conv_out = nn.Sequential(
            spnn.Conv3d(64, 128, kernel_size=(3,1,1), stride=(2,1,1), padding=0),
            spnn.BatchNorm(128),
            spnn.ReLU(True),
        )

    def forward(self, batch_dict):
        voxel_features = batch_dict['voxel_features']  # (N, C)
        voxel_coords = batch_dict['voxel_coords']      # (N, 4) [batch, x, y, z]
        batch_size = batch_dict['batch_size']

        # 转换为 torchsparse SparseTensor
        # 注意：TorchSparse 要求坐标顺序为 (batch, x, y, z)，类型为 int
        coords = voxel_coords.int().contiguous()
        feats = voxel_features.float().contiguous()
        input_tensor = SparseTensor(coords=coords, feats=feats)

        # 逐层前向
        x = self.conv_input(input_tensor)
        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        x_conv3 = self.conv3(x_conv2)
        x_conv4 = self.conv4(x_conv3)

        # 输出层
        out = self.conv_out(x_conv4)

        # 将输出转换为项目期望的格式（保持与原有代码兼容）
        # 对于后续的 map_to_bev 和 dense head，通常需要稠密 BEV 特征图
        # 因此我们需要将稀疏特征转换为稠密 BEV 特征图（这里简化处理）
        # 实际项目中可能需要通过 height_compression 模块处理
        batch_dict.update({
            'encoded_spconv_tensor': out,          # 保留字段名，实际为 SparseTensor
            'encoded_spconv_tensor_stride': 8
        })
        batch_dict.update({
            'multi_scale_3d_features': {
                'x_conv1': x_conv1,
                'x_conv2': x_conv2,
                'x_conv3': x_conv3,
                'x_conv4': x_conv4,
            },
            'multi_scale_3d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
            }
        })
        # 保存 grid_size 供后续使用
        batch_dict['grid_size'] = self.grid_size

        return batch_dict
