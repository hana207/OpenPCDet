# PointPainting-lite / Oracle Semantic Painted PointPillars

This experiment adds oracle semantic scores to KITTI LiDAR points while keeping the original PointPillars data augmentation path.

## Point Format

Painted point clouds are stored as float32 `.bin` files with shape `[N, 8]`:

```text
[x, y, z, intensity, car_score, ped_score, cyc_score, fg_score]
```

The oracle v0 painter projects LiDAR points into KITTI image coordinates and uses `label_2` 2D boxes:

- `Car` sets `car_score = 1`
- `Pedestrian` sets `ped_score = 1`
- `Cyclist` sets `cyc_score = 1`
- `fg_score = max(car_score, ped_score, cyc_score)`

`DontCare`, `Van`, `Truck`, and `Person_sitting` are ignored in v0.

## Files

New files:

- `tools_hzw/paint_kitti_points_lite.py`
- `tools/cfgs/dataset_configs/kitti_dataset_painted_lite.yaml`
- `tools/cfgs/kitti_models/pointpillar_painted_lite_oracle.yaml`
- `tools_hzw/README_pointpainting_lite.md`

Minimal modified file:

- `pcdet/datasets/kitti/kitti_dataset.py`

The original `pointpillar.yaml`, `kitti_dataset.yaml`, KITTI infos, `gt_database`, and `training/velodyne` are not modified.

## Generate Painted Points

```bash
python tools_hzw/paint_kitti_points_lite.py \
  --kitti_root /mnt/d/hzw/SFA3D-master/dataset/kitti \
  --split all_training \
  --out_dir /mnt/d/hzw/SFA3D-master/dataset/kitti/training/velodyne_painted_lite
```

The OpenPCDet dataset config reads:

```yaml
LIDAR_DIR: velodyne_painted_lite
LIDAR_POINT_DIM: 8
```

If `data/kitti/training` contains linked KITTI subdirectories, create a link for `velodyne_painted_lite` instead of copying KITTI data.

## Generate Painted Infos And GT Database

```bash
python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos \
  tools/cfgs/dataset_configs/kitti_dataset_painted_lite.yaml
```

Expected painted-only outputs:

- `data/kitti/kitti_infos_train_painted_lite.pkl`
- `data/kitti/kitti_infos_val_painted_lite.pkl`
- `data/kitti/kitti_infos_trainval_painted_lite.pkl`
- `data/kitti/kitti_dbinfos_train_painted_lite.pkl`
- `data/kitti/gt_database_painted_lite/`

The painted config sets `SKIP_TEST_INFO: True`, so it does not overwrite the original `kitti_infos_test.pkl`.

## Training Config

Use:

```bash
tools/cfgs/kitti_models/pointpillar_painted_lite_oracle.yaml
```

This is still plain PointPillars. It has no image branch, BEV fusion, or SCA module. The only change is that the point feature input is 8D and `gt_sampling.NUM_POINT_FEATURES` is set to `8`.

This oracle variant is for pipeline validation and semantic upper-bound checking only. It should not be reported as a fair deployable image-semantic method.
