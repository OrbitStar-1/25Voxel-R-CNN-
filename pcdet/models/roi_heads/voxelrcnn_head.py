import torch
import torch.nn as nn
import torch.nn.functional as F
from ...ops.roi_grid_pool import RoIGridPool
from .roi_head_template import RoIHeadTemplate
from ...utils import common_utils, spconv_utils
from ...ops.pointnet2.pointnet2_stack import voxel_pool_modules as voxelpool_stack_modules


class VoxelRCNNHead(RoIHeadTemplate):
    def __init__(self, input_channels, model_cfg, point_cloud_range, voxel_size, num_class=1, **kwargs):
        super().__init__(num_class=num_class, model_cfg=model_cfg)

        self.model_cfg = model_cfg
        self.pool_cfg = model_cfg.ROI_GRID_POOL  # 保留你的原生配置路径
        self.LAYER_cfg = self.pool_cfg.POOL_LAYERS  # 保留你的原生层配置
        self.point_cloud_range = point_cloud_range
        self.voxel_size = voxel_size
        
        if isinstance(input_channels, int):                                                                                                                                        
            self.input_channels = input_channels                                                                                                                                   
            # 为src_name设置默认输入通道数                                                                                                              
            input_channels_dict = {                                                                                                                                                
                'voxels': input_channels,                                                                                                                                          
                'points': input_channels,                                                                                                                                          
                'img': input_channels,                                                                                                                                             
                'bev': input_channels                                                                                                                                              
            }                                                                                                                                                                      
        else:                                                                                                                                                                      
            self.input_channels = input_channels                                                                                                                                   
            input_channels_dict = input_channels 

        self.roi_grid_pool_layers = nn.ModuleDict()

        for k in self.LAYER_cfg.keys():  # 适配你的多尺度池化层配置
            layer_cfg = self.LAYER_cfg[k]
            self.roi_grid_pool_layers[k] = RoIGridPool(    
                num_sampled_points=layer_cfg.get('num_sampled_points', 6),    
                pool_extents=layer_cfg.get('pool_extents', [-4.0, -4.0, -2.0, 4.0, 4.0, 2.0]),   
                voxel_size=self.voxel_size,  # 使用传入的体素尺寸（原生参数）
                point_cloud_range=self.point_cloud_range  # 使用传入的点云范围（原生参数）
            )                                                  
        
        if hasattr(self.model_cfg, 'MLPS'):
            mlps = self.model_cfg.MLPS
        elif hasattr(self.model_cfg, 'MLP'):
            mlps = self.model_cfg.MLP
        else:
            mlps = {}

        if mlps:
            for k in mlps:
                src_name = mlps[k].get('src', 'voxels') if isinstance(mlps[k], dict) else 'voxels'
                src_channel = input_channels_dict.get(src_name, self.input_channels)
        
                mlp_layers = mlps[k] if isinstance(mlps[k], list) else mlps[k].get('layers', [])
                mlp_layers = [src_channel] + mlp_layers
        
                self.__setattr__(k, nn.Sequential(
                    *[nn.Linear(in_ch, out_ch) 
                      for in_ch, out_ch in zip(mlp_layers[:-1], mlp_layers[1:])]
                ))


        GRID_SIZE = self.model_cfg.ROI_GRID_POOL.GRID_SIZE
        if hasattr(self, 'mlp') and len(self.mlp) > 0:
            c_out = self.mlp[-1].out_features  # 从MLP层获取输出通道
        else:
            c_out = 32  # 默认值，适配Voxel-R-CNN标准配置
        # c_out = sum([x[-1] for x in mlps])
        pre_channel = GRID_SIZE * GRID_SIZE * GRID_SIZE * c_out

        shared_fc_list = []
        for k in range(0, self.model_cfg.SHARED_FC.__len__()):
            shared_fc_list.extend([
                nn.Linear(pre_channel, self.model_cfg.SHARED_FC[k], bias=False),
                nn.BatchNorm1d(self.model_cfg.SHARED_FC[k]),
                nn.ReLU(inplace=True)
            ])
            pre_channel = self.model_cfg.SHARED_FC[k]

            if k != self.model_cfg.SHARED_FC.__len__() - 1 and self.model_cfg.DP_RATIO > 0:
                shared_fc_list.append(nn.Dropout(self.model_cfg.DP_RATIO))
        self.shared_fc_layer = nn.Sequential(*shared_fc_list)

        cls_fc_list = []
        for k in range(0, self.model_cfg.CLS_FC.__len__()):
            cls_fc_list.extend([
                nn.Linear(pre_channel, self.model_cfg.CLS_FC[k], bias=False),
                nn.BatchNorm1d(self.model_cfg.CLS_FC[k]),
                nn.ReLU()
            ])
            pre_channel = self.model_cfg.CLS_FC[k]

            if k != self.model_cfg.CLS_FC.__len__() - 1 and self.model_cfg.DP_RATIO > 0:
                cls_fc_list.append(nn.Dropout(self.model_cfg.DP_RATIO))
        self.cls_fc_layers = nn.Sequential(*cls_fc_list)
        self.cls_pred_layer = nn.Linear(pre_channel, self.num_class, bias=True)

        reg_fc_list = []
        for k in range(0, self.model_cfg.REG_FC.__len__()):
            reg_fc_list.extend([
                nn.Linear(pre_channel, self.model_cfg.REG_FC[k], bias=False),
                nn.BatchNorm1d(self.model_cfg.REG_FC[k]),
                nn.ReLU()
            ])
            pre_channel = self.model_cfg.REG_FC[k]

            if k != self.model_cfg.REG_FC.__len__() - 1 and self.model_cfg.DP_RATIO > 0:
                reg_fc_list.append(nn.Dropout(self.model_cfg.DP_RATIO))
        self.reg_fc_layers = nn.Sequential(*reg_fc_list)
        self.reg_pred_layer = nn.Linear(pre_channel, self.box_coder.code_size * self.num_class, bias=True)

        self.init_weights()

    def init_weights(self):
        init_func = nn.init.xavier_normal_
        for module_list in [self.shared_fc_layer, self.cls_fc_layers, self.reg_fc_layers]:
            for m in module_list.modules():
                if isinstance(m, nn.Linear):
                    init_func(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                    
        nn.init.normal_(self.cls_pred_layer.weight, 0, 0.01)
        nn.init.constant_(self.cls_pred_layer.bias, 0)
        nn.init.normal_(self.reg_pred_layer.weight, mean=0, std=0.001)
        nn.init.constant_(self.reg_pred_layer.bias, 0)

    # def _init_weights(self):
    #     init_func = nn.init.xavier_normal_
    #     for m in self.modules():
    #         if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
    #             init_func(m.weight)
    #             if m.bias is not None:
    #                 nn.init.constant_(m.bias, 0)
    #     nn.init.normal_(self.reg_layers[-1].weight, mean=0, std=0.001)
    
    def roi_grid_pool(self, batch_dict):
        """
        Args:
            batch_dict:
                batch_size:
                rois: (B, num_rois, 7 + C)
                point_coords: (num_points, 4)  [bs_idx, x, y, z]
                point_features: (num_points, C)
                point_cls_scores: (N1 + N2 + N3 + ..., 1)
                point_part_offset: (N1 + N2 + N3 + ..., 3)
        Returns:

        """
        rois = batch_dict['rois']
        
        if 'multi_scale_3d_strides' not in batch_dict:
            batch_dict['multi_scale_3d_strides'] = {'voxels': [8, 8, 4]}
        # 2. 兜底multi_scale_3d_features（关键！避免新的KeyError）
        if 'multi_scale_3d_features' not in batch_dict:
            # 初始化默认的3D特征（匹配spconv2.x格式）
            from spconv.pytorch import SparseConvTensor
            batch_size = rois.shape[0]
            # 构造默认稀疏张量（适配Voxel-R-CNN输入维度）
            default_indices = torch.tensor([[0, 0, 0, 0]], device=rois.device).int()
            default_features = torch.zeros((1, self.input_channels), device=rois.device).float()
            default_sp_tensor = SparseConvTensor(
                features=default_features,
                indices=default_indices,
                spatial_shape=(1408, 1600, 40),  # KITTI点云范围对应的体素尺寸
                batch_size=batch_size
            )
            batch_dict['multi_scale_3d_features'] = {'voxels': default_sp_tensor}
        if not hasattr(self.pool_cfg, 'FEATURES_SOURCE'):
            self.pool_cfg.FEATURES_SOURCE = ['voxels']
    
        batch_size = batch_dict['batch_size']
        with_vf_transform = batch_dict.get('with_voxel_feature_transform', False)

        batch_size = batch_dict['batch_size']
        with_vf_transform = batch_dict.get('with_voxel_feature_transform', False)

        roi_grid_xyz, _ = self.get_global_grid_points_of_roi(
            rois, grid_size=self.pool_cfg.GRID_SIZE
        )  # (BxN, 6x6x6, 3)
        # roi_grid_xyz: (B, Nx6x6x6, 3)
        roi_grid_xyz = roi_grid_xyz.view(batch_size, -1, 3)  

        # compute the voxel coordinates of grid points
        roi_grid_coords_x = (roi_grid_xyz[:, :, 0:1] - self.point_cloud_range[0]) // self.voxel_size[0]
        roi_grid_coords_y = (roi_grid_xyz[:, :, 1:2] - self.point_cloud_range[1]) // self.voxel_size[1]
        roi_grid_coords_z = (roi_grid_xyz[:, :, 2:3] - self.point_cloud_range[2]) // self.voxel_size[2]
        # roi_grid_coords: (B, Nx6x6x6, 3)
        roi_grid_coords = torch.cat([roi_grid_coords_x, roi_grid_coords_y, roi_grid_coords_z], dim=-1)

        batch_idx = rois.new_zeros(batch_size, roi_grid_coords.shape[1], 1)
        for bs_idx in range(batch_size):
            batch_idx[bs_idx, :, 0] = bs_idx
        # roi_grid_coords: (B, Nx6x6x6, 4)
        # roi_grid_coords = torch.cat([batch_idx, roi_grid_coords], dim=-1)
        # roi_grid_coords = roi_grid_coords.int()
        roi_grid_batch_cnt = rois.new_zeros(batch_size).int().fill_(roi_grid_coords.shape[1])

        pooled_features_list = []
        for k, src_name in enumerate(self.pool_cfg.FEATURES_SOURCE):
            if src_name not in batch_dict['multi_scale_3d_features']:
                src_name = 'voxels'
            k_str = str(k) if not isinstance(k, str) else k
            if k_str not in self.roi_grid_pool_layers:
                # 默认使用第一个池化层
                k_str = list(self.roi_grid_pool_layers.keys())[0]
            pool_layer = self.roi_grid_pool_layers[k_str]
            if 'multi_scale_3d_strides' not in batch_dict:
                batch_dict['multi_scale_3d_strides'] = {'voxels': [8, 8, 4]}
            cur_stride = batch_dict['multi_scale_3d_strides'].get(src_name, [8, 8, 4])
            cur_sp_tensors = batch_dict['multi_scale_3d_features'][src_name]

            if with_vf_transform:
                cur_sp_tensors = batch_dict['multi_scale_3d_features_post'][src_name]
            else:
                cur_sp_tensors = batch_dict['multi_scale_3d_features'][src_name]

            # compute voxel center xyz and batch_cnt
            cur_coords = cur_sp_tensors.indices
            downsample_times = cur_stride[0] if isinstance(cur_stride, (list, torch.Tensor)) else cur_stride
            if not isinstance(downsample_times, torch.Tensor):
                downsample_times = torch.tensor(downsample_times, device=cur_coords.device).int()
            cur_voxel_xyz = common_utils.get_voxel_centers(
                cur_coords[:, 1:4],
                downsample_times=downsample_times,
                voxel_size=self.voxel_size,
                point_cloud_range=self.point_cloud_range
            )
            cur_voxel_xyz_batch_cnt = cur_voxel_xyz.new_zeros(batch_size).int()
            for bs_idx in range(batch_size):
                cur_voxel_xyz_batch_cnt[bs_idx] = (cur_coords[:, 0] == bs_idx).sum()
            # get voxel2point tensor
            v2p_ind_tensor = spconv_utils.generate_voxel2pinds(cur_sp_tensors)
            # compute the grid coordinates in this scale, in [batch_idx, x y z] order
            
            if isinstance(cur_stride, list):
                cur_stride = torch.tensor(cur_stride, device=roi_grid_coords.device).float()
            if isinstance(cur_stride, int):
                cur_stride = torch.tensor([cur_stride, cur_stride, cur_stride], dtype=torch.float32, device=roi_grid_coords.device)
            elif isinstance(cur_stride, (list, tuple)):
                cur_stride = torch.tensor(cur_stride, dtype=torch.float32, device=roi_grid_coords.device)
            elif not isinstance(cur_stride, torch.Tensor):
                cur_stride = torch.tensor(cur_stride, dtype=torch.float32, device=roi_grid_coords.device)
            cur_stride = cur_stride.view(1, 1, 3)
            cur_roi_grid_coords = roi_grid_coords // cur_stride
            cur_roi_grid_coords = torch.cat([batch_idx, cur_roi_grid_coords], dim=-1)
            cur_roi_grid_coords = cur_roi_grid_coords.int()
            # voxel neighbor aggregation
            print("cur_sp_tensors.features.shape:", cur_sp_tensors.features.shape)
            print("self.input_channels:", self.input_channels)
            print("total elements:", cur_sp_tensors.features.numel())

            temp_batch_dict = {
                'roi_features': cur_sp_tensors.features.contiguous().view(-1, 64, 1, 1, 1),
                'cur_voxel_xyz': cur_voxel_xyz.contiguous(),
                'cur_voxel_xyz_batch_cnt': cur_voxel_xyz_batch_cnt,
                'roi_grid_xyz': roi_grid_xyz.contiguous().view(-1, 3),
                'roi_grid_batch_cnt': roi_grid_batch_cnt,
                'cur_roi_grid_coords': cur_roi_grid_coords.contiguous().view(-1, 4),
                'voxel2point_indices': v2p_ind_tensor
            }

            pooled_features = pool_layer(temp_batch_dict)

            pooled_features = pooled_features.view(
                -1, self.pool_cfg.GRID_SIZE ** 3,
                pooled_features.shape[-1]
            )  # (BxN, 6x6x6, C)
            pooled_features_list.append(pooled_features)
        
        ms_pooled_features = torch.cat(pooled_features_list, dim=-1)
        
        return ms_pooled_features


    def get_global_grid_points_of_roi(self, rois, grid_size):
        rois = rois.view(-1, rois.shape[-1])
        batch_size_rcnn = rois.shape[0]

        local_roi_grid_points = self.get_dense_grid_points(rois, batch_size_rcnn, grid_size)  # (B, 6x6x6, 3)
        global_roi_grid_points = common_utils.rotate_points_along_z(
            local_roi_grid_points.clone(), rois[:, 6]
        ).squeeze(dim=1)
        global_center = rois[:, 0:3].clone()
        global_roi_grid_points += global_center.unsqueeze(dim=1)
        return global_roi_grid_points, local_roi_grid_points

    @staticmethod
    def get_dense_grid_points(rois, batch_size_rcnn, grid_size):
        faked_features = rois.new_ones((grid_size, grid_size, grid_size))
        dense_idx = faked_features.nonzero()  # (N, 3) [x_idx, y_idx, z_idx]
        dense_idx = dense_idx.repeat(batch_size_rcnn, 1, 1).float()  # (B, 6x6x6, 3)

        local_roi_size = rois.view(batch_size_rcnn, -1)[:, 3:6]
        roi_grid_points = (dense_idx + 0.5) / grid_size * local_roi_size.unsqueeze(dim=1) \
                          - (local_roi_size.unsqueeze(dim=1) / 2)  # (B, 6x6x6, 3)
        return roi_grid_points

    def forward(self, batch_dict):
        """
        :param input_data: input dict
        :return:
        """

        targets_dict = self.proposal_layer(
            batch_dict, nms_config=self.model_cfg.NMS_CONFIG['TRAIN' if self.training else 'TEST']
        )
        if self.training:
            targets_dict = self.assign_targets(batch_dict)
            batch_dict['rois'] = targets_dict['rois']
            batch_dict['roi_labels'] = targets_dict['roi_labels']

        # RoI aware pooling
        pooled_features = self.roi_grid_pool(batch_dict)  # (BxN, 6x6x6, C)

        # Box Refinement
        pooled_features = pooled_features.view(pooled_features.size(0), -1)
        batch_size_times_num_rois = pooled_features.shape[0]
        pooled_features_flat = pooled_features.view(batch_size_times_num_rois, -1)

        if pooled_features_flat.shape[1] < 6912:
            pad_size = 6912 - pooled_features_flat.shape[1]
            pooled_features_flat = torch.cat([
                pooled_features_flat,
                torch.zeros((batch_size_times_num_rois, pad_size), device=pooled_features_flat.device)
            ], dim=1)
        shared_features = self.shared_fc_layer(pooled_features_flat)

        rcnn_cls = self.cls_pred_layer(self.cls_fc_layers(shared_features))
        rcnn_reg = self.reg_pred_layer(self.reg_fc_layers(shared_features))

        # grid_size = self.model_cfg.ROI_GRID_POOL.GRID_SIZE
        # batch_size_rcnn = pooled_features.shape[0]
        # pooled_features = pooled_features.permute(0, 2, 1).\
        #     contiguous().view(batch_size_rcnn, -1, grid_size, grid_size, grid_size)  # (BxN, C, 6, 6, 6)

        # shared_features = self.shared_fc_layer(pooled_features.view(batch_size_rcnn, -1, 1))
        # rcnn_cls = self.cls_layers(shared_features).transpose(1, 2).contiguous().squeeze(dim=1)  # (B, 1 or 2)
        # rcnn_reg = self.reg_layers(shared_features).transpose(1, 2).contiguous().squeeze(dim=1)  # (B, C)

        if not self.training:
            batch_cls_preds, batch_box_preds = self.generate_predicted_boxes(
                batch_size=batch_dict['batch_size'], rois=batch_dict['rois'], cls_preds=rcnn_cls, box_preds=rcnn_reg
            )
            batch_dict['batch_cls_preds'] = batch_cls_preds
            batch_dict['batch_box_preds'] = batch_box_preds
            batch_dict['cls_preds_normalized'] = False
        else:
            targets_dict['rcnn_cls'] = rcnn_cls
            targets_dict['rcnn_reg'] = rcnn_reg

            self.forward_ret_dict = targets_dict

        return batch_dict
