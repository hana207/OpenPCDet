import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PISFusion(nn.Module):
    def __init__(self, model_cfg, lidar_channels, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.lidar_channels = lidar_channels
        self.img_channels = int(self.model_cfg.get('IMAGE_FEAT_CHANNELS', 32))
        self.out_channels = int(self.model_cfg.get('OUT_CHANNELS', lidar_channels))
        self.sample_z = float(self.model_cfg.get('SAMPLE_Z', 0.0))
        self.num_bev_features = self.out_channels
        self.log_shapes = self.model_cfg.get('LOG_SHAPES', False)
        self._shape_logged = False

        point_cloud_range = self.model_cfg.get(
            'POINT_CLOUD_RANGE', [0, -39.68, -3, 69.12, 39.68, 1]
        )
        voxel_size = self.model_cfg.get('VOXEL_SIZE', [0.16, 0.16, 4])
        self.point_cloud_range = np.asarray(point_cloud_range, dtype=np.float32)
        self.voxel_size = np.asarray(voxel_size, dtype=np.float32)

        nx = int(round((self.point_cloud_range[3] - self.point_cloud_range[0]) / self.voxel_size[0]))
        ny = int(round((self.point_cloud_range[4] - self.point_cloud_range[1]) / self.voxel_size[1]))
        bev_xyz = self._build_bev_xyz(ny, nx)
        self.register_buffer('bev_xyz_flat', torch.from_numpy(bev_xyz), persistent=False)

        self.image_backbone = nn.Sequential(
            nn.Conv2d(3, self.img_channels // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.img_channels // 2, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.img_channels // 2, self.img_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.img_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
        )
        self.lidar_proj = nn.Conv2d(lidar_channels, self.out_channels, kernel_size=1)
        self.image_proj = nn.Conv2d(self.img_channels, self.out_channels, kernel_size=1)
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(self.out_channels * 2, self.out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.out_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.tensor(float(self.model_cfg.get('ALPHA_INIT', 0.1))))

    def _build_bev_xyz(self, height, width):
        x_min, y_min = self.point_cloud_range[0], self.point_cloud_range[1]
        voxel_x, voxel_y = self.voxel_size[0], self.voxel_size[1]
        xs = x_min + (np.arange(width, dtype=np.float32) + 0.5) * voxel_x
        ys = y_min + (np.arange(height, dtype=np.float32) + 0.5) * voxel_y
        grid_y, grid_x = np.meshgrid(ys, xs, indexing='ij')
        grid_z = np.full_like(grid_x, self.sample_z, dtype=np.float32)
        return np.stack([grid_x, grid_y, grid_z], axis=-1).reshape(-1, 3).astype(np.float32)

    @staticmethod
    def _to_numpy_image_shape(image_shape):
        if torch.is_tensor(image_shape):
            return image_shape.detach().cpu().numpy()
        return np.asarray(image_shape)

    def _make_sampling_grid(self, batch_dict, height_bev, width_bev, image_height, image_width, device, dtype):
        calibs = batch_dict['calib']
        image_shape = self._to_numpy_image_shape(batch_dict['image_shape'])
        expected_num = height_bev * width_bev

        if self.bev_xyz_flat.shape[0] == expected_num:
            bev_xyz_np = self.bev_xyz_flat.detach().cpu().numpy()
        else:
            bev_xyz_np = self._build_bev_xyz(height_bev, width_bev)

        grids, masks, uv_list, depth_list = [], [], [], []
        for batch_idx, calib in enumerate(calibs):
            uv, depth = calib.lidar_to_img(bev_xyz_np)
            ori_h, ori_w = image_shape[batch_idx][:2].astype(np.float32)
            valid = (
                (depth > 0)
                & (uv[:, 0] >= 0) & (uv[:, 0] < ori_w)
                & (uv[:, 1] >= 0) & (uv[:, 1] < ori_h)
            )

            grid_x = 2.0 * (uv[:, 0] / max(float(image_width - 1), 1.0)) - 1.0
            grid_y = 2.0 * (uv[:, 1] / max(float(image_height - 1), 1.0)) - 1.0
            grid = np.stack([grid_x, grid_y], axis=-1).reshape(height_bev, width_bev, 2).astype(np.float32)
            mask = valid.reshape(1, height_bev, width_bev).astype(np.float32)

            grids.append(grid)
            masks.append(mask)
            uv_list.append(uv)
            depth_list.append(depth)

        grid = torch.as_tensor(np.stack(grids, axis=0), device=device, dtype=dtype)
        valid_mask = torch.as_tensor(np.stack(masks, axis=0), device=device, dtype=dtype)
        valid_ratio = valid_mask.mean()
        return grid, valid_mask, valid_ratio, np.stack(uv_list, axis=0), np.stack(depth_list, axis=0)

    def forward(self, batch_dict):
        lidar_bev = batch_dict['spatial_features']
        images = batch_dict['images']
        img_raw = self.image_backbone(images)

        batch_size, _, height_bev, width_bev = lidar_bev.shape
        _, _, image_height, image_width = images.shape
        grid, valid_mask, valid_ratio, uv_np, depth_np = self._make_sampling_grid(
            batch_dict, height_bev, width_bev, image_height, image_width,
            img_raw.device, img_raw.dtype
        )

        img_sampled = F.grid_sample(
            img_raw, grid, mode='bilinear', padding_mode='zeros', align_corners=False
        )
        img_sampled = img_sampled * valid_mask

        lidar_proj = self.lidar_proj(lidar_bev)
        image_proj = self.image_proj(img_sampled)
        fused_residual = self.fuse_conv(torch.cat([lidar_proj, image_proj], dim=1))
        fused_bev = lidar_proj + self.alpha * fused_residual

        if self.log_shapes and not self._shape_logged:
            print(
                'PISFusion shapes: '
                f"F_lidar={tuple(lidar_bev.shape)}, "
                f"images={tuple(images.shape)}, "
                f"F_img_raw={tuple(img_raw.shape)}, "
                f"bev_xyz_flat={tuple(self.bev_xyz_flat.shape)}, "
                f"uv={tuple(uv_np.shape)}, "
                f"depth={tuple(depth_np.shape)}, "
                f"grid={tuple(grid.shape)}, "
                f"valid_mask={tuple(valid_mask.shape)}, "
                f"valid_ratio={valid_ratio.detach().item():.6f}, "
                f"F_img_sampled={tuple(img_sampled.shape)}, "
                f"F_l={tuple(lidar_proj.shape)}, "
                f"F_i={tuple(image_proj.shape)}, "
                f"F_fuse={tuple(fused_bev.shape)}, "
                f"alpha={self.alpha.detach().item():.6f}"
            )
            self._shape_logged = True

        batch_dict['spatial_features_img_sampled'] = img_sampled
        batch_dict['spatial_features_lidar_proj'] = lidar_proj
        batch_dict['spatial_features_img_proj'] = image_proj
        batch_dict['spatial_features_pis_valid_mask'] = valid_mask
        batch_dict['spatial_features'] = fused_bev
        return batch_dict
