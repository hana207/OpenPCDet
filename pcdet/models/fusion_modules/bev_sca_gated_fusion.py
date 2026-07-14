import torch
import torch.nn as nn
import torch.nn.functional as F


class BEVSCAGatedFusion(nn.Module):
    def __init__(self, model_cfg, lidar_channels, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.lidar_channels = lidar_channels
        self.img_channels = self.model_cfg.get('IMG_CHANNELS', 32)
        self.num_bev_features = lidar_channels
        self.log_shapes = self.model_cfg.get('LOG_SHAPES', False)
        self._shape_logged = False

        reduction_ratio = max(int(self.model_cfg.get('CHANNEL_REDUCTION', 4)), 1)
        channel_mid = max(lidar_channels // reduction_ratio, 1)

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

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )
        self.channel_attention = nn.Sequential(
            nn.Conv2d(lidar_channels * 2, channel_mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel_mid, lidar_channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.residual_img_proj = nn.Conv2d(lidar_channels, lidar_channels, kernel_size=1)
        self.residual_gate = nn.Sequential(
            nn.Conv2d(lidar_channels * 2, lidar_channels, kernel_size=1),
            nn.Sigmoid(),
        )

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
        cat_bev = torch.cat([lidar_proj, image_proj], dim=1)

        spatial_avg = torch.mean(cat_bev, dim=1, keepdim=True)
        spatial_max = torch.max(cat_bev, dim=1, keepdim=True)[0]
        spatial_att = self.spatial_attention(torch.cat([spatial_avg, spatial_max], dim=1))

        channel_context = F.adaptive_avg_pool2d(cat_bev, output_size=1)
        channel_att = self.channel_attention(channel_context)

        image_att = spatial_att * channel_att * image_proj
        image_res = self.residual_img_proj(image_att)
        residual_gate = self.residual_gate(torch.cat([lidar_proj, image_res], dim=1))
        fused_bev = lidar_proj + residual_gate * image_res

        if self.log_shapes and not self._shape_logged:
            spatial_detached = spatial_att.detach()
            channel_detached = channel_att.detach()
            gate_detached = residual_gate.detach()
            print(
                'BEVSCAGatedFusion shapes: '
                f"images={tuple(images.shape)}, "
                f"lidar_bev={tuple(lidar_bev.shape)}, "
                f"img_raw={tuple(img_raw.shape)}, "
                f"img_bev={tuple(img_bev.shape)}, "
                f"lidar_proj={tuple(lidar_proj.shape)}, "
                f"image_proj={tuple(image_proj.shape)}, "
                f"cat_bev={tuple(cat_bev.shape)}, "
                f"spatial_att={tuple(spatial_att.shape)}, "
                f"spatial_min={spatial_detached.min().item():.6f}, "
                f"spatial_max={spatial_detached.max().item():.6f}, "
                f"spatial_mean={spatial_detached.mean().item():.6f}, "
                f"channel_att={tuple(channel_att.shape)}, "
                f"channel_min={channel_detached.min().item():.6f}, "
                f"channel_max={channel_detached.max().item():.6f}, "
                f"channel_mean={channel_detached.mean().item():.6f}, "
                f"image_att={tuple(image_att.shape)}, "
                f"image_res={tuple(image_res.shape)}, "
                f"residual_gate={tuple(residual_gate.shape)}, "
                f"gate_min={gate_detached.min().item():.6f}, "
                f"gate_max={gate_detached.max().item():.6f}, "
                f"gate_mean={gate_detached.mean().item():.6f}, "
                f"fused_bev={tuple(fused_bev.shape)}"
            )
            self._shape_logged = True

        batch_dict['spatial_features_img'] = img_bev
        batch_dict['spatial_features_lidar_proj'] = lidar_proj
        batch_dict['spatial_features_img_proj'] = image_proj
        batch_dict['spatial_features_fusion_cat'] = cat_bev
        batch_dict['spatial_features_spatial_att'] = spatial_att
        batch_dict['spatial_features_channel_att'] = channel_att
        batch_dict['spatial_features_img_att'] = image_att
        batch_dict['spatial_features_img_res'] = image_res
        batch_dict['spatial_features_residual_gate'] = residual_gate
        batch_dict['spatial_features'] = fused_bev
        return batch_dict
