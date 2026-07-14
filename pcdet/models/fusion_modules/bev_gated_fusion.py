import torch
import torch.nn as nn
import torch.nn.functional as F


class BEVGatedFusion(nn.Module):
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
        self.lidar_proj = nn.Conv2d(lidar_channels, lidar_channels, kernel_size=1)
        self.image_proj = nn.Conv2d(self.img_channels, lidar_channels, kernel_size=1)
        self.gate_conv = nn.Conv2d(lidar_channels * 2, lidar_channels, kernel_size=1)

    def forward(self, batch_dict):
        lidar_bev = batch_dict['spatial_features']
        images = batch_dict['images']

        img_raw = self.image_backbone(images)
        img_bev = F.interpolate(
            img_raw, size=lidar_bev.shape[-2:],
            mode=self.model_cfg.get('INTERPOLATE_MODE', 'bilinear'),
            align_corners=False
        )
        lidar_proj = self.lidar_proj(lidar_bev)
        image_proj = self.image_proj(img_bev)
        gate = torch.sigmoid(self.gate_conv(torch.cat([lidar_proj, image_proj], dim=1)))
        fused_bev = gate * lidar_proj + (1.0 - gate) * image_proj

        if self.log_shapes and not self._shape_logged:
            gate_detached = gate.detach()
            print(
                'BEVGatedFusion shapes: '
                f"images={tuple(images.shape)}, "
                f"lidar_bev={tuple(lidar_bev.shape)}, "
                f"img_raw={tuple(img_raw.shape)}, "
                f"img_bev={tuple(img_bev.shape)}, "
                f"lidar_proj={tuple(lidar_proj.shape)}, "
                f"image_proj={tuple(image_proj.shape)}, "
                f"gate={tuple(gate.shape)}, "
                f"gate_min={gate_detached.min().item():.6f}, "
                f"gate_max={gate_detached.max().item():.6f}, "
                f"gate_mean={gate_detached.mean().item():.6f}, "
                f"fused_bev={tuple(fused_bev.shape)}"
            )
            self._shape_logged = True

        batch_dict['spatial_features_img'] = img_bev
        batch_dict['spatial_features_lidar_proj'] = lidar_proj
        batch_dict['spatial_features_img_proj'] = image_proj
        batch_dict['spatial_features_fusion_gate'] = gate
        batch_dict['spatial_features'] = fused_bev
        return batch_dict
