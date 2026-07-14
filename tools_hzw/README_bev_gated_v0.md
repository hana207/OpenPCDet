# BEV Gated Fusion v0

## Design

The module keeps the BEV Concat v0 image branch and fusion position:

`PillarVFE -> PointPillarScatter -> BEVGatedFusion -> BaseBEVBackbone -> DenseHead`

Given LiDAR BEV features with 64 channels and resized image BEV features with
32 channels, separate 1x1 convolutions project both inputs to 64 channels. A
sigmoid gate is predicted from their 128-channel concatenation:

`F_fuse = W * F_lidar_proj + (1 - W) * F_img_proj`

This version contains no attention, transformer, multiscale fusion,
PointPainting, or point-level RGB concatenation.

## Files

- `pcdet/models/fusion_modules/bev_gated_fusion.py`: gated fusion module.
- `pcdet/models/fusion_modules/__init__.py`: module registration.
- `tools/cfgs/kitti_models/pointpillar_bev_gated_v0.yaml`: independent config.

The original PointPillars and BEV Concat v0 configs and outputs are unchanged.
Raw points remain four-dimensional, ground-truth sampling remains enabled, and
`USE_ROAD_PLANE` is false.

## One-epoch smoke test

From `/mnt/d/hzw/OpenPCDet-clean/tools`:

```bash
/home/hzw/miniconda3/envs/openpcdet/bin/python train.py \
  --cfg_file cfgs/kitti_models/pointpillar_bev_gated_v0.yaml \
  --batch_size 2 \
  --epochs 1 \
  --workers 4 \
  --extra_tag pointpillar_bev_gated_v0_smoke_1ep
```

The run starts from scratch: do not pass `--ckpt` or `--pretrained_model`.

## Rollback

Remove the gated config, module, and this document, then remove the
`BEVGatedFusion` import and registry entry from
`pcdet/models/fusion_modules/__init__.py`. No baseline or Concat v0 artifact
needs to be changed.
