# PIS-Fusion v0

PIS-Fusion v0 means Pillar-Level Image Feature Sampling Fusion. It keeps the PointPillars LiDAR path unchanged through VFE and scatter, then samples image features onto the BEV pillar grid before `BaseBEVBackbone`.

## Scope

- Module: `pcdet/models/fusion_modules/pis_fusion.py`
- Config: `tools/cfgs/kitti_models/pointpillar_pis_fusion_v0.yaml`
- Registry: `pcdet/models/fusion_modules/__init__.py`
- No changes to the original `pointpillar.yaml` or existing Concat, Gated, SCA, SCA-Gated, and CAF configs.

## Fusion Design

1. Read `batch_dict['spatial_features']` as LiDAR BEV features with shape `[B, 64, 496, 432]`.
2. Read `batch_dict['images']` as padded RGB images with shape `[B, 3, H_pad, W_pad]`.
3. Use the same lightweight CNN image branch as the BEV fusion baselines to produce image features.
4. Build BEV pillar centers from KITTI point cloud range and voxel size.
5. Project each BEV center into the image plane with KITTI calibration.
6. Use `grid_sample` to sample image features at the projected coordinates.
7. Fuse by residual injection:

```text
F_l = lidar_proj(F_lidar)
F_i = image_proj(F_img_sampled)
F_fuse = F_l + alpha * fuse_conv(cat(F_l, F_i))
```

## Augmentation Rule

Geometry-changing data augmentations are disabled because this v0 module projects fixed BEV pillar centers into the original camera image:

- `gt_sampling`
- `random_world_flip`
- `random_world_rotation`
- `random_world_scaling`

`USE_ROAD_PLANE` remains `False`. Raw point features remain 4D, and the existing KITTI infos and gt database are not regenerated.

## Smoke Test Command

```bash
cd /mnt/d/hzw/OpenPCDet-clean/tools
export CUDA_HOME=/usr/local/cuda-11.7
export PATH=/usr/local/cuda-11.7/bin:/home/hzw/miniconda3/envs/openpcdet/bin:/home/hzw/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib
export LD_LIBRARY_PATH=/usr/local/cuda-11.7/lib64:/home/hzw/miniconda3/envs/openpcdet/lib/python3.8/site-packages/torch/lib:/home/hzw/miniconda3/envs/openpcdet/lib:/usr/lib/wsl/lib
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export NUMBA_FORCE_CUDA_CC=8.6
export NUMBA_CUDA_DEFAULT_PTX_CC=8.6

/home/hzw/miniconda3/envs/openpcdet/bin/python train.py \
  --cfg_file cfgs/kitti_models/pointpillar_pis_fusion_v0.yaml \
  --batch_size 2 \
  --epochs 1 \
  --workers 4 \
  --extra_tag pointpillar_pis_fusion_v0_smoke_1ep \
  --num_epochs_to_eval 0
```

Console log:

`/mnt/d/hzw/OpenPCDet-clean/logs_hzw/pointpillar_pis_fusion_v0_smoke_1ep_train_console.txt`

## Rollback

Remove `PISFusion` from `pcdet/models/fusion_modules/__init__.py` and stop using `pointpillar_pis_fusion_v0.yaml`. Existing baseline and previous fusion outputs are independent and do not need to be touched.
