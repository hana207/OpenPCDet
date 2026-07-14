# Plain Fusion v0

## Goal

Plain Fusion v0 is the minimal point-level RGB concatenation baseline for KITTI PointPillars.

Raw point feature:

```text
[x, y, z, intensity]
```

Fused point feature:

```text
[x, y, z, intensity, r, g, b]
```

The RGB values are read from KITTI `image_2` after projecting LiDAR points to the image plane with KITTI calibration. Valid RGB values are normalized to `[0, 1]`; points outside the image receive `[0, 0, 0]`.

## Files

Added:

- `/mnt/d/hzw/OpenPCDet-clean/tools/cfgs/kitti_models/pointpillar_rgb_plain_nogt.yaml`
- `/mnt/d/hzw/OpenPCDet-clean/tools_hzw/README_plain_fusion_v0.md`

Modified:

- `/mnt/d/hzw/OpenPCDet-clean/pcdet/datasets/kitti/kitti_dataset.py`

## Dataset Change

`KittiDataset.append_rgb_to_points` appends per-point RGB when the dataset config has:

```yaml
APPEND_RGB_TO_POINTS: True
```

The method:

1. Loads `image_2`.
2. Projects LiDAR XYZ to image coordinates with `calib.lidar_to_img`.
3. Reads RGB for projected points inside image bounds and with non-negative depth.
4. Sets outside-image RGB to zero.
5. Concatenates RGB to the original 4D point features.

## Config Change

`pointpillar_rgb_plain_nogt.yaml` is based on PointPillars KITTI config and changes:

```yaml
APPEND_RGB_TO_POINTS: True
POINT_FEATURE_ENCODING:
    used_feature_list: ['x', 'y', 'z', 'intensity', 'r', 'g', 'b']
    src_feature_list: ['x', 'y', 'z', 'intensity', 'r', 'g', 'b']
```

`gt_sampling` is disabled in this config because the existing gt database contains 4D points, while Plain Fusion points are 7D.

## Smoke Command

```bash
cd /mnt/d/hzw/OpenPCDet-clean/tools

export CUDA_HOME=/usr/local/cuda-11.7
export PATH=/usr/local/cuda-11.7/bin:/home/hzw/miniconda3/envs/openpcdet/bin:/home/hzw/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib
export LD_LIBRARY_PATH=/usr/local/cuda-11.7/lib64:/home/hzw/miniconda3/envs/openpcdet/lib/python3.8/site-packages/torch/lib:/home/hzw/miniconda3/envs/openpcdet/lib:/usr/lib/wsl/lib
export NUMBA_CUDA_USE_NVIDIA_BINDING=1
export NUMBA_FORCE_CUDA_CC=8.6
export NUMBA_CUDA_DEFAULT_PTX_CC=8.6

/home/hzw/miniconda3/envs/openpcdet/bin/python -c 'import sys, runpy; import llvmlite.binding as llvm; llvm.initialize(); llvm.initialize_all_targets(); llvm.initialize_all_asmprinters(); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' \
  train.py \
  --cfg_file cfgs/kitti_models/pointpillar_rgb_plain_nogt.yaml \
  --batch_size 2 \
  --epochs 1 \
  --workers 4 \
  --extra_tag pointpillar_rgb_plain_nogt_smoke_1ep \
  2>&1 | tee /mnt/d/hzw/OpenPCDet-clean/logs_hzw/pointpillar_rgb_plain_nogt_smoke_1ep_train_console.txt
```

OpenPCDet `train.py` enters its built-in evaluation after training. For this smoke stage, training completed and the eval process was stopped before AP output.

## Rollback

To disable Plain Fusion without deleting outputs:

1. Use the original config: `/mnt/d/hzw/OpenPCDet-clean/tools/cfgs/kitti_models/pointpillar.yaml`.
2. Do not set `APPEND_RGB_TO_POINTS`.
3. The added dataset branch is inactive unless `APPEND_RGB_TO_POINTS: True`.
