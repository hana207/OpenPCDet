import torch
import torch.nn as nn
import torch.nn.functional as F


class BEVCrossAttentionFusion(nn.Module):
    def __init__(self, model_cfg, lidar_channels, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.lidar_channels = lidar_channels
        self.img_channels = self.model_cfg.get('IMG_CHANNELS', 32)
        self.embed_dim = int(self.model_cfg.get('EMBED_DIM', lidar_channels))
        self.num_heads = int(self.model_cfg.get('NUM_HEADS', 4))
        self.attn_stride = int(self.model_cfg.get('ATTN_STRIDE', 16))
        self.num_bev_features = lidar_channels
        self.log_shapes = self.model_cfg.get('LOG_SHAPES', False)
        self._shape_logged = False

        assert self.embed_dim % self.num_heads == 0, 'EMBED_DIM must be divisible by NUM_HEADS'
        assert self.attn_stride > 0, 'ATTN_STRIDE must be positive'

        self.image_backbone = nn.Sequential(
            nn.Conv2d(3, self.img_channels // 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.img_channels // 2, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.img_channels // 2, self.img_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.img_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
        )

        self.lidar_proj = nn.Conv2d(lidar_channels, self.embed_dim, kernel_size=1)
        self.image_proj = nn.Conv2d(self.img_channels, self.embed_dim, kernel_size=1)
        self.q_proj = nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=1)
        self.k_proj = nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=1)
        self.v_proj = nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=1)

        self.ln_q = nn.LayerNorm(self.embed_dim)
        self.ln_k = nn.LayerNorm(self.embed_dim)
        self.ln_v = nn.LayerNorm(self.embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            batch_first=True
        )
        self.out_proj = nn.Conv2d(self.embed_dim, lidar_channels, kernel_size=1)
        self.alpha = nn.Parameter(torch.tensor(float(self.model_cfg.get('ALPHA_INIT', 0.1))))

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

        lidar_ds = F.avg_pool2d(lidar_proj, kernel_size=self.attn_stride, stride=self.attn_stride)
        image_ds = F.avg_pool2d(image_proj, kernel_size=self.attn_stride, stride=self.attn_stride)

        q_map = self.q_proj(lidar_ds)
        k_map = self.k_proj(image_ds)
        v_map = self.v_proj(image_ds)

        batch_size, channels, height_ds, width_ds = q_map.shape
        q = q_map.flatten(2).transpose(1, 2)
        k = k_map.flatten(2).transpose(1, 2)
        v = v_map.flatten(2).transpose(1, 2)

        q = self.ln_q(q)
        k = self.ln_k(k)
        v = self.ln_v(v)

        attn_out, _ = self.cross_attn(q, k, v, need_weights=False)
        attn_ds = attn_out.transpose(1, 2).reshape(batch_size, channels, height_ds, width_ds)
        attn_up = F.interpolate(
            attn_ds, size=lidar_proj.shape[-2:],
            mode=self.model_cfg.get('INTERPOLATE_MODE', 'bilinear'),
            align_corners=False
        )
        attn_res = self.out_proj(attn_up)
        fused_bev = lidar_proj + self.alpha * attn_res

        if self.log_shapes and not self._shape_logged:
            attn_res_detached = attn_res.detach()
            fused_detached = fused_bev.detach()
            print(
                'BEVCrossAttentionFusion shapes: '
                f"images={tuple(images.shape)}, "
                f"lidar_bev={tuple(lidar_bev.shape)}, "
                f"img_raw={tuple(img_raw.shape)}, "
                f"img_bev={tuple(img_bev.shape)}, "
                f"lidar_proj={tuple(lidar_proj.shape)}, "
                f"image_proj={tuple(image_proj.shape)}, "
                f"lidar_ds={tuple(lidar_ds.shape)}, "
                f"image_ds={tuple(image_ds.shape)}, "
                f"q={tuple(q.shape)}, "
                f"k={tuple(k.shape)}, "
                f"v={tuple(v.shape)}, "
                f"attn_out={tuple(attn_out.shape)}, "
                f"attn_ds={tuple(attn_ds.shape)}, "
                f"attn_up={tuple(attn_up.shape)}, "
                f"attn_res={tuple(attn_res.shape)}, "
                f"alpha={self.alpha.detach().item():.6f}, "
                f"attn_res_min={attn_res_detached.min().item():.6f}, "
                f"attn_res_max={attn_res_detached.max().item():.6f}, "
                f"attn_res_mean={attn_res_detached.mean().item():.6f}, "
                f"fused_bev={tuple(fused_bev.shape)}, "
                f"fused_min={fused_detached.min().item():.6f}, "
                f"fused_max={fused_detached.max().item():.6f}, "
                f"fused_mean={fused_detached.mean().item():.6f}"
            )
            self._shape_logged = True

        batch_dict['spatial_features_img'] = img_bev
        batch_dict['spatial_features_lidar_proj'] = lidar_proj
        batch_dict['spatial_features_img_proj'] = image_proj
        batch_dict['spatial_features_lidar_ds'] = lidar_ds
        batch_dict['spatial_features_img_ds'] = image_ds
        batch_dict['spatial_features_cross_attn'] = attn_ds
        batch_dict['spatial_features_cross_attn_up'] = attn_up
        batch_dict['spatial_features_cross_attn_res'] = attn_res
        batch_dict['spatial_features'] = fused_bev
        return batch_dict
