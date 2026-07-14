# BEV Concat Fusion v0

## Goal

This experiment is the minimal BEV feature-level fusion baseline for the paper route:

PointPillars baseline -> PointPillars + BEV Concat Fusion -> BEV Gated Fusion -> BEV Attention Fusion.

It is not PointPainting and not point-level RGB concatenation. Raw LiDAR points remain `[x, y, z, intensity]`.

## Fusion Position

The fusion module is inserted after `PointPillarScatter` and before `BaseBEVBackbone`:

`PillarVFE -> PointPillarScatter -> BEVConcatFusion -> BaseBEVBackbone -> DenseHead`

`PointPillarScatter` writes LiDAR BEV features to `batch_dict['spatial_features']`.
`BaseBEVBackbone` reads `batch_dict['spatial_features']`.

## Implementation

New config:

- `/mnt/d/hzw/OpenPCDet-clean/tools/cfgs/kitti_models/pointpillar_bev_concat_v0.yaml`

New fusion module:

- `/mnt/d/hzw/OpenPCDet-clean/pcdet/models/fusion_modules/bev_concat_fusion.py`
- `/mnt/d/hzw/OpenPCDet-clean/pcdet/models/fusion_modules/__init__.py`

Detector topology update:

- `/mnt/d/hzw/OpenPCDet-clean/pcdet/models/detectors/detector3d_template.py`

The config enables images through:

```yaml
DATA_CONFIG:
    GET_ITEM_LIST: ['points', 'images']
```

The fusion module uses a small CNN image branch, resizes the image feature to the BEV grid, concatenates it with LiDAR BEV, then applies a 1x1 convolution back to the original LiDAR BEV channel count:

```text
F_lidar: [B, 64, H_bev, W_bev]
F_img:   [B, 32, H_bev, W_bev]
F_cat:   [B, 96, H_bev, W_bev]
F_fuse:  [B, 64, H_bev, W_bev]
```

No attention, gate, dropout, ResNet, Transformer, semantic segmentation, or image pretraining is used.

## Ground Truth Sampling

BEV fusion keeps raw point features at 4 dimensions, so the original KITTI gt database remains compatible. Because this KITTI copy has no `training/planes`, the config sets:

```yaml
USE_ROAD_PLANE: False
NUM_POINT_FEATURES: 4
```

No KITTI infos or gt database are regenerated.

## Smoke Test Command

Run from WSL Ubuntu bash:

```bash
cd /mnt/d/hzw/OpenPCDet-clean/tools
export CUDA_HOME=/usr/local/cuda-11.7
export PATH=/usr/local/cuda-11.7/bin:/home/hzw/miniconda3/envs/openpcdet/bin:/home/hzw/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib
export LD_LIBRARY_PATH=/usr/local/cuda-11.7/lib64:/home/hzw/miniconda3/envs/openpcdet/lib/python3.8/site-packages/torch/lib:/home/hzw/miniconda3/envs/openpcdet/lib:/usr/lib/wsl/lib
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export NUMBA_FORCE_CUDA_CC=8.6
export NUMBA_CUDA_DEFAULT_PTX_CC=8.6

/home/hzw/miniconda3/envs/openpcdet/bin/python train.py \
  --cfg_file cfgs/kitti_models/pointpillar_bev_concat_v0.yaml \
  --batch_size 2 \
  --epochs 1 \
  --workers 4 \
  --extra_tag pointpillar_bev_concat_v0_smoke_1ep
```

For this smoke stage, AP evaluation should be skipped or stopped after training, because the goal is only to validate forward, backward, optimizer step, loss, and checkpoint saving.

## Rollback

To return to the original PointPillars baseline, use:

```bash
cd /mnt/d/hzw/OpenPCDet-clean/tools
/home/hzw/miniconda3/envs/openpcdet/bin/python train.py \
  --cfg_file cfgs/kitti_models/pointpillar.yaml \
  --batch_size 2 \
  --workers 4 \
  --extra_tag <baseline_tag>
```

The original `pointpillar.yaml`, baseline checkpoints, KITTI infos, and gt database are not modified by this experiment.
