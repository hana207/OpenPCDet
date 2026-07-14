# BEV-SCA Fusion v0

## Goal

BEV-SCA Fusion is the main BEV-level spatial-channel attention fusion module. It keeps the PointPillars LiDAR path unchanged, extracts a lightweight image BEV feature from KITTI `image_2`, selects useful image features with spatial and channel attention, and injects them into the LiDAR BEV feature with a residual branch.

## Insertion Point

The module is inserted at the same position as BEV Concat v0 and BEV Gated v0:

`PillarVFE -> PointPillarScatter -> spatial_features -> BEV-SCA Fusion -> BaseBEVBackbone -> DenseHead`

The insertion is controlled by `MODEL.FUSION`. The original `pointpillar.yaml` does not define `FUSION`, so the original PointPillars path is not changed.

## Files

- `pcdet/models/fusion_modules/bev_sca_fusion.py`: implements `BEVSCAFusion`.
- `pcdet/models/fusion_modules/__init__.py`: registers `BEVSCAFusion`.
- `tools/cfgs/kitti_models/pointpillar_bev_sca_v0.yaml`: PointPillars + BEV-SCA config.

## Module Design

- `F_lidar`: `batch_dict['spatial_features']`, shape `[B, 64, H, W]`.
- Image branch: small CNN, shape `[B, 32, H_img, W_img]`, resized to `[B, 32, H, W]`.
- `F_l = Conv1x1(F_lidar)`, shape `[B, 64, H, W]`.
- `F_i = Conv1x1(F_img_bev)`, shape `[B, 64, H, W]`.
- `F_cat = Concat(F_l, F_i)`, shape `[B, 128, H, W]`.
- Spatial attention: channel average/max pooling plus `7x7 Conv + Sigmoid`, shape `[B, 1, H, W]`.
- Channel attention: GAP plus `1x1 Conv -> ReLU -> 1x1 Conv -> Sigmoid`, shape `[B, 64, 1, 1]`.
- Attended image feature: `F_i_att = A_s * A_c * F_i`.
- Residual fusion: `F_fuse = F_l + Conv1x1(F_i_att)`, shape `[B, 64, H, W]`.

## Training Command

```bash
cd /mnt/d/hzw/OpenPCDet-clean/tools

export CUDA_HOME=/usr/local/cuda-11.7
export PATH=/usr/local/cuda-11.7/bin:/home/hzw/miniconda3/envs/openpcdet/bin:/home/hzw/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib
export LD_LIBRARY_PATH=/usr/local/cuda-11.7/lib64:/home/hzw/miniconda3/envs/openpcdet/lib/python3.8/site-packages/torch/lib:/home/hzw/miniconda3/envs/openpcdet/lib:/usr/lib/wsl/lib
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export NUMBA_FORCE_CUDA_CC=8.6
export NUMBA_CUDA_DEFAULT_PTX_CC=8.6

/home/hzw/miniconda3/envs/openpcdet/bin/python train.py \
  --cfg_file cfgs/kitti_models/pointpillar_bev_sca_v0.yaml \
  --batch_size 2 \
  --epochs 1 \
  --workers 4 \
  --extra_tag pointpillar_bev_sca_v0_smoke_1ep \
  2>&1 | tee /mnt/d/hzw/OpenPCDet-clean/logs_hzw/pointpillar_bev_sca_v0_smoke_1ep_train_console.txt
```

## Rollback

Remove `FUSION` from the SCA config or use the original `pointpillar.yaml`. To fully remove this experiment, delete `bev_sca_fusion.py`, remove `BEVSCAFusion` from `fusion_modules/__init__.py`, and stop using `pointpillar_bev_sca_v0.yaml`.
