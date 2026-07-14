import torch
import torch.nn as nn
import torch.nn.functional as F


class BEVConcatFusion(nn.Module):
    def __init__(self, model_cfg, lidar_channels, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.lidar_channels = lidar_channels
        self.img_channels = self.model_cfg.get('IMG_CHANNELS', 32)
        self.num_bev_features = lidar_channels
        self.log_shapes = self.model_cfg.get('LOG_SHAPES', False)
        self._shape_logged = False

        self.image_backbone = nn.Sequential(
            nn.Conv2d(3, self.img_channels // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.img_channels // 2, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.img_channels // 2, self.img_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.img_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
        )
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(lidar_channels + self.img_channels, lidar_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(lidar_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
        )

    def forward(self, batch_dict):
        lidar_bev = batch_dict['spatial_features']
        images = batch_dict['images']

        img_raw = self.image_backbone(images)
        img_bev = F.interpolate(
            img_raw, size=lidar_bev.shape[-2:], mode=self.model_cfg.get('INTERPOLATE_MODE', 'bilinear'),
            align_corners=False
        )
        cat_bev = torch.cat([lidar_bev, img_bev], dim=1)
        fused_bev = self.fuse_conv(cat_bev)

        if self.log_shapes and not self._shape_logged:
            print(
                'BEVConcatFusion shapes: '
                f"images={tuple(images.shape)}, "
                f"lidar_bev={tuple(lidar_bev.shape)}, "
                f"img_raw={tuple(img_raw.shape)}, "
                f"img_bev={tuple(img_bev.shape)}, "
                f"cat_bev={tuple(cat_bev.shape)}, "
                f"fused_bev={tuple(fused_bev.shape)}"
            )
            self._shape_logged = True

        batch_dict['spatial_features_img'] = img_bev
        batch_dict['spatial_features_fusion_cat'] = cat_bev
        batch_dict['spatial_features'] = fused_bev
        return batch_dict
