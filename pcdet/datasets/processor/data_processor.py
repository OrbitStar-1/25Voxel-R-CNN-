from functools import partial

import numpy as np
from functools import partial

from ...utils import box_utils, common_utils


class DataProcessor(object):
    def __init__(self, processor_configs, point_cloud_range=None, voxel_size=None, training=True):
        from functools import partial  # 确保partial已导入
        self.processor_configs = processor_configs
        # 核心：保存全局配置为实例属性
        self.point_cloud_range = point_cloud_range
        self.voxel_size = voxel_size
        self.training = training
        self.data_processor_queue = []
        
        for cur_cfg in processor_configs:
            cur_processor = getattr(self, cur_cfg.NAME)(config=cur_cfg)
            self.data_processor_queue.append(cur_processor)

    def mask_points_and_boxes_outside_range(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.mask_points_and_boxes_outside_range, config=config)
        mask = common_utils.mask_points_by_range(data_dict['points'], self.point_cloud_range)
        data_dict['points'] = data_dict['points'][mask]
        if data_dict.get('gt_boxes', None) is not None and config.REMOVE_OUTSIDE_BOXES and self.training:
            mask = box_utils.mask_boxes_outside_range_numpy(
                data_dict['gt_boxes'], self.point_cloud_range, min_num_corners=config.get('min_num_corners', 1)
            )
            data_dict['gt_boxes'] = data_dict['gt_boxes'][mask]
        return data_dict

    def shuffle_points(self, data_dict=None, config=None):
        if data_dict is None:
            from functools import partial
            return partial(self.shuffle_points, config=config)
        else:
            mode = data_dict.get('mode', 'test')
            if config.SHUFFLE_ENABLED[mode]:
                points = data_dict['points']
                shuffle_idx = np.random.permutation(points.shape[0])
                data_dict['points'] = points[shuffle_idx]
            return data_dict

    def transform_points_to_voxels(self, data_dict=None, config=None):
        if data_dict is None:
            from functools import partial
            return partial(self.transform_points_to_voxels, config=config)
        else:
            import numpy as np
            import torch
            from spconv.pytorch.utils import PointToVoxel

            points = data_dict['points']
            if points is None:
                data_dict['voxels'] = None
                data_dict['voxel_coords'] = None
                data_dict['voxel_num_points'] = None
                return data_dict

            # 安全获取 mode
            mode = data_dict.get('mode', 'test')

            # 兼容读取配置
            def get_config_value(cfg, keys, default):
                if hasattr(cfg, 'DATA_CONFIG') and hasattr(cfg.DATA_CONFIG, keys[0]):
                    return getattr(cfg.DATA_CONFIG, keys[0])
                for key in keys:
                    if hasattr(cfg, key):
                        return getattr(cfg, key)
                return default


            # 从配置中读取参数（兼容原配置格式）
            voxel_size = config.voxel_size if hasattr(config, 'voxel_size') else config.VOXEL_SIZE
            max_num_points_per_voxel = config.max_points_per_voxel if hasattr(config, 'max_points_per_voxel') else config.MAX_POINTS_PER_VOXEL
            max_num_voxels_key = config.max_number_of_voxels if hasattr(config, 'max_number_of_voxels') else config.MAX_NUMBER_OF_VOXELS
            mode = data_dict.get('mode', 'test')
            max_num_voxels = max_num_voxels_key[mode] if isinstance(max_num_voxels_key, dict) else 40000

            # 全局点云范围从实例属性取（不再从config取）
            point_cloud_range = self.point_cloud_range

            # spconv 2.x 官方体素生成器（核心！替换废弃的generate_voxels）
            voxel_generator = PointToVoxel(
                vsize_xyz=voxel_size,
                coors_range_xyz=point_cloud_range,
                num_point_features=points.shape[1],
                max_num_voxels=max_num_voxels,
                max_num_points_per_voxel=max_num_points_per_voxel
            )

            # 转换为tensor（spconv 2.x要求输入tensor）
            points_th = torch.from_numpy(points).float()
            voxels_th, coords_th, num_points_per_voxel_th = voxel_generator(
                points_th, empty_mean=True
            )

            # 转换回numpy，保持和原代码输出格式一致
            data_dict['voxels'] = voxels_th.numpy()
            coords_np = coords_th.numpy()

            spatial_coords = coords_np[:, -3:]  # 取最后三列，假设是 z,y,x
            batch_idx = np.zeros((coords_np.shape[0], 1), dtype=np.int32)
            data_dict['voxel_coords'] = np.concatenate([batch_idx, spatial_coords], axis=1)
            print(f"[DEBUG] final voxel_coords shape: {data_dict['voxel_coords'].shape}")
            data_dict['voxel_num_points'] = num_points_per_voxel_th.numpy()
            
            return data_dict

    def sample_points(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.sample_points, config=config)

        num_points = config.NUM_POINTS[self.mode]
        if num_points == -1:
            return data_dict

        points = data_dict['points']
        if num_points < len(points):
            pts_depth = np.linalg.norm(points[:, 0:3], axis=1)
            pts_near_flag = pts_depth < 40.0
            far_idxs_choice = np.where(pts_near_flag == 0)[0]
            near_idxs = np.where(pts_near_flag == 1)[0]
            near_idxs_choice = np.random.choice(near_idxs, num_points - len(far_idxs_choice), replace=False)
            choice = []
            if num_points > len(far_idxs_choice):
                near_idxs_choice = np.random.choice(near_idxs, num_points - len(far_idxs_choice), replace=False)
                choice = np.concatenate((near_idxs_choice, far_idxs_choice), axis=0) \
                    if len(far_idxs_choice) > 0 else near_idxs_choice
            else: 
                choice = np.arange(0, len(points), dtype=np.int32)
                choice = np.random.choice(choice, num_points, replace=False)
            np.random.shuffle(choice)
        else:
            choice = np.arange(0, len(points), dtype=np.int32)
            if num_points > len(points):
                extra_choice = np.random.choice(choice, num_points - len(points), replace=False)
                choice = np.concatenate((choice, extra_choice), axis=0)
            np.random.shuffle(choice)
        data_dict['points'] = points[choice]
        return data_dict

    def forward(self, data_dict):
        """
        Args:
            data_dict:
                points: (N, 3 + C_in)
                gt_boxes: optional, (N, 7 + C) [x, y, z, dx, dy, dz, heading, ...]
                gt_names: optional, (N), string
                ...

        Returns:
        """

        for cur_processor in self.data_processor_queue:
            data_dict = cur_processor(data_dict=data_dict)

        return data_dict
