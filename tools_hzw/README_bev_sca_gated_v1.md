# BEV-SCA-Gated Fusion v1

## Goal

BEV-SCA-Gated v1 extends BEV-SCA v0 with a residual gate. The fusion position is unchanged:

PillarVFE -> PointPillarScatter -> BEV-SCA-Gated Fusion -> BaseBEVBackbone -> DenseHead

The module keeps the BEV feature contract unchanged:

- Input LiDAR BEV: `[B, 64, 496, 432]`
- Image BEV branch: `[B, 32, 496, 432]`
- Output fused BEV: `[B, 64, 496, 432]`

## Design

BEV-SCA v0 selects image BEV features with spatial and channel attention, which helped Pedestrian in the current experiments. BEV Gated v0 adaptively controls LiDAR/Image feature weighting, which helped Cyclist. BEV-SCA-Gated v1 combines both ideas: first select image features with spatial-channel attention, then use a residual gate to control how strongly the image residual is injected into the LiDAR BEV feature.

The core fusion path is:

1. Project LiDAR BEV and image BEV features to 64 channels.
2. Build spatial attention `A_s` from channel average/max maps of concatenated features.
3. Build channel attention `A_c` from global average pooled concatenated features.
4. Compute attended image feature: `F_i_att = A_s * A_c * F_i`.
5. Project the attended image feature to residual image feature `F_img_res`.
6. Compute residual gate `G = sigmoid(conv1x1(concat(F_l, F_img_res)))`.
7. Fuse with `F_fuse = F_l + G * F_img_res`.

## Files

Added:

- `pcdet/models/fusion_modules/bev_sca_gated_fusion.py`
- `tools/cfgs/kitti_models/pointpillar_bev_sca_gated_v1.yaml`
- `tools_hzw/README_bev_sca_gated_v1.md`

Modified:

- `pcdet/models/fusion_modules/__init__.py`

Unchanged by design:

- `tools/cfgs/kitti_models/pointpillar.yaml`
- `tools/cfgs/kitti_models/pointpillar_bev_concat_v0.yaml`
- `tools/cfgs/kitti_models/pointpillar_bev_gated_v0.yaml`
- `tools/cfgs/kitti_models/pointpillar_bev_sca_v0.yaml`

## Training Command

Smoke test:

```bash
cd /mnt/d/hzw/OpenPCDet-clean/tools

export CUDA_HOME=/usr/local/cuda-11.7
export PATH=/usr/local/cuda-11.7/bin:/home/hzw/miniconda3/envs/openpcdet/bin:/home/hzw/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib
export LD_LIBRARY_PATH=/usr/local/cuda-11.7/lib64:/home/hzw/miniconda3/envs/openpcdet/lib/python3.8/site-packages/torch/lib:/home/hzw/miniconda3/envs/openpcdet/lib:/usr/lib/wsl/lib
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export NUMBA_FORCE_CUDA_CC=8.6
export NUMBA_CUDA_DEFAULT_PTX_CC=8.6

/home/hzw/miniconda3/envs/openpcdet/bin/python train.py \
  --cfg_file cfgs/kitti_models/pointpillar_bev_sca_gated_v1.yaml \
  --batch_size 2 \
  --epochs 1 \
  --workers 4 \
  --extra_tag pointpillar_bev_sca_gated_v1_smoke_1ep
```

## Rollback

To disable BEV-SCA-Gated v1, use any previous config such as `pointpillar.yaml` or `pointpillar_bev_sca_v0.yaml`. The original baseline, Concat, Gated, and SCA configs and outputs are not overwritten.
