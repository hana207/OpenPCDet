# BEV Cross-Attention Fusion v0

## Purpose

BEV-CAF v0 is a lightweight cross-modal BEV fusion module for PointPillars. LiDAR BEV features are used as Query, and image BEV features are used as Key and Value. The goal is to let LiDAR BEV selectively query useful image information without changing the baseline PointPillars data, voxel, anchor, or detection head pipeline.

## Fusion Position

The module is inserted at the same position as the existing BEV Concat, Gated, SCA, and SCA-Gated modules:

PillarVFE -> PointPillarScatter -> `spatial_features` -> BEV-CAF v0 -> BaseBEVBackbone -> DenseHead.

## Formula

Given LiDAR BEV feature `F_lidar` and image BEV feature `F_img_bev`:

1. `F_l = Conv1x1(F_lidar)`
2. `F_i = Conv1x1(F_img_bev)`
3. Downsample both with `avg_pool2d` using `ATTN_STRIDE=16`
4. `Q = LayerNorm(flatten(Conv1x1(F_l_ds)))`
5. `K = LayerNorm(flatten(Conv1x1(F_i_ds)))`
6. `V = LayerNorm(flatten(Conv1x1(F_i_ds)))`
7. `A = MultiHeadAttention(Q, K, V)`
8. Upsample `A` back to the original BEV size
9. `F_fuse = F_l + alpha * Conv1x1(A_up)`

The initial alpha is `0.1` to avoid disturbing the LiDAR BEV branch too strongly at the start of training.

## Why Stride 16

The full BEV map is `496 x 432`, which would create `214272` tokens and an impossible global attention matrix. With `ATTN_STRIDE=16`, the downsampled BEV map is `31 x 27`, so the attention token count is `837`. This is small enough for a first smoke test on the RTX 3060 Ti.

## Memory Risk

The main risk is CUDA OOM from MultiheadAttention. The current v0 uses `need_weights=False`, `num_heads=4`, and stride 16. If this still OOMs, the next conservative fallback is reducing `NUM_HEADS` from 4 to 2. Do not switch to stride 8 as the default.

## Changed Files

- Added `pcdet/models/fusion_modules/bev_cross_attention_fusion.py`
- Added `tools/cfgs/kitti_models/pointpillar_bev_cross_attention_v0.yaml`
- Added `tools_hzw/README_bev_cross_attention_v0.md`
- Updated `pcdet/models/fusion_modules/__init__.py` to register `BEVCrossAttentionFusion`

## Smoke Test

```bash
cd /mnt/d/hzw/OpenPCDet-clean/tools

export CUDA_HOME=/usr/local/cuda-11.7
export PATH=/usr/local/cuda-11.7/bin:/home/hzw/miniconda3/envs/openpcdet/bin:/home/hzw/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib
export LD_LIBRARY_PATH=/usr/local/cuda-11.7/lib64:/home/hzw/miniconda3/envs/openpcdet/lib/python3.8/site-packages/torch/lib:/home/hzw/miniconda3/envs/openpcdet/lib:/usr/lib/wsl/lib
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export NUMBA_FORCE_CUDA_CC=8.6
export NUMBA_CUDA_DEFAULT_PTX_CC=8.6

/home/hzw/miniconda3/envs/openpcdet/bin/python train.py \
  --cfg_file cfgs/kitti_models/pointpillar_bev_cross_attention_v0.yaml \
  --batch_size 2 \
  --epochs 1 \
  --workers 4 \
  --extra_tag pointpillar_bev_cross_attention_v0_smoke_1ep \
  2>&1 | tee /mnt/d/hzw/OpenPCDet-clean/logs_hzw/pointpillar_bev_cross_attention_v0_smoke_1ep_train_console.txt
```

## Rollback

To rollback this module without affecting existing experiments, stop using `pointpillar_bev_cross_attention_v0.yaml`, remove the new module/config/README, and remove `BEVCrossAttentionFusion` from `pcdet/models/fusion_modules/__init__.py`. Existing baseline, concat, gated, SCA, and SCA-Gated configs and outputs are not modified.
