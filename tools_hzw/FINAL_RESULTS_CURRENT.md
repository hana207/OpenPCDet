# Current Final Experiment Results

Date: 2026-07-13

Scope: This document freezes the current completed KITTI val results for PointPillars baseline and the BEV fusion variants. It is a record only. No new training, evaluation, model-code change, config change, info generation, or output deletion was performed for this document.

## Experiment Setting

- Dataset: KITTI, OpenPCDet train/val split
- Train samples: 3712
- Val samples: 3769
- Detector: PointPillars
- Training style for listed final models: from scratch
- Metric used for the main table: KITTI val `AP_R40 3D Moderate`
- Project root: `/mnt/d/hzw/OpenPCDet-clean`

## Final Main Table: AP_R40 3D Moderate

| Method | Final checkpoint | Car | Pedestrian | Cyclist | Mean | Main note |
|---|---:|---:|---:|---:|---:|---|
| PointPillars baseline | epoch80 | 75.4114 | 45.0693 | 61.8798 | 60.7868 | LiDAR-only baseline |
| BEV Concat Fusion v0 | epoch80 | 75.8921 | 43.4681 | 59.4626 | 59.6076 | Simple BEV feature concatenation |
| BEV Gated Fusion v0 | epoch80 | 75.4770 | 44.5543 | 63.9416 | 61.3243 | Best Cyclist result among current methods |
| BEV-SCA Fusion v0 | epoch75 | 75.8379 | 47.8874 | 60.2062 | 61.3105 | Best Pedestrian result; current main-method candidate |
| BEV-SCA-Gated Fusion v1 | epoch80 | 75.4255 | 46.0762 | 60.7075 | 60.7364 | Residual gate extension; no extra overall gain |

## Final Checkpoints, Eval Logs, And Result Paths

### 1. PointPillars Baseline

- Checkpoint: `/mnt/d/hzw/OpenPCDet-clean/output/kitti_models/pointpillar/baseline_80ep_train3712_from_scratch_run2/ckpt/checkpoint_epoch_80.pth`
- Eval log: `/mnt/d/hzw/OpenPCDet-clean/logs_hzw/pointpillar_baseline_80ep_eval_console.txt`
- Eval result directory: `/mnt/d/hzw/OpenPCDet-clean/output/kitti_models/pointpillar/baseline_80ep_train3712_from_scratch_run2_eval_epoch80/eval/epoch_80/val/default`
- AP_R40 3D Moderate: Car 75.4114, Pedestrian 45.0693, Cyclist 61.8798, Mean 60.7868

### 2. BEV Concat Fusion v0

- Checkpoint: `/mnt/d/hzw/OpenPCDet-clean/output/kitti_models/pointpillar_bev_concat_v0/pointpillar_bev_concat_v0_80ep_from_scratch/ckpt/checkpoint_epoch_80.pth`
- Eval log: `/mnt/d/hzw/OpenPCDet-clean/logs_hzw/pointpillar_bev_concat_v0_80ep_eval_console.txt`
- Eval result directory: `/mnt/d/hzw/OpenPCDet-clean/output/kitti_models/pointpillar_bev_concat_v0/default/eval/epoch_80/val/default`
- AP_R40 3D Moderate: Car 75.8921, Pedestrian 43.4681, Cyclist 59.4626, Mean 59.6076
- Additional checked checkpoint: epoch75 eval log `/mnt/d/hzw/OpenPCDet-clean/logs_hzw/pointpillar_bev_concat_v0_80ep_eval_epoch75_console.txt`

### 3. BEV Gated Fusion v0

- Checkpoint: `/mnt/d/hzw/OpenPCDet-clean/output/kitti_models/pointpillar_bev_gated_v0/pointpillar_bev_gated_v0_80ep_from_scratch/ckpt/checkpoint_epoch_80.pth`
- Eval log: `/mnt/d/hzw/OpenPCDet-clean/logs_hzw/pointpillar_bev_gated_v0_80ep_eval_console.txt`
- Eval result directory: `/mnt/d/hzw/OpenPCDet-clean/output/kitti_models/pointpillar_bev_gated_v0/pointpillar_bev_gated_v0_80ep_from_scratch/eval/epoch_80/val/default`
- AP_R40 3D Moderate: Car 75.4770, Pedestrian 44.5543, Cyclist 63.9416, Mean 61.3243

### 4. BEV-SCA Fusion v0

- Final adopted checkpoint: epoch75
- Checkpoint: `/mnt/d/hzw/OpenPCDet-clean/output/kitti_models/pointpillar_bev_sca_v0/pointpillar_bev_sca_v0_80ep_from_scratch/ckpt/checkpoint_epoch_75.pth`
- Eval log: `/mnt/d/hzw/OpenPCDet-clean/logs_hzw/pointpillar_bev_sca_v0_epoch75_eval_console.txt`
- Eval result directory: `/mnt/d/hzw/OpenPCDet-clean/output/kitti_models/pointpillar_bev_sca_v0/pointpillar_bev_sca_v0_80ep_eval_epoch75/eval/epoch_75/val/default`
- AP_R40 3D Moderate: Car 75.8379, Pedestrian 47.8874, Cyclist 60.2062, Mean 61.3105
- Selection note: BEV-SCA v0 epoch75 is the best checkpoint for this method by the three-class mean of AP_R40 3D Moderate on the validation set.

#### BEV-SCA v0 Epoch Comparison

| Epoch | Car | Pedestrian | Cyclist | Mean |
|---:|---:|---:|---:|---:|
| 20 | 75.7626 | 42.5783 | 58.2543 | 58.8651 |
| 60 | 72.2894 | 42.4880 | 58.6124 | 57.7966 |
| 70 | 75.5395 | 46.9965 | 60.3534 | 60.9631 |
| 75 | 75.8379 | 47.8874 | 60.2062 | 61.3105 |
| 80 | 75.3536 | 47.1398 | 59.3092 | 60.6009 |

### 5. BEV-SCA-Gated Fusion v1

- Final adopted checkpoint: epoch80
- Checkpoint: `/mnt/d/hzw/OpenPCDet-clean/output/kitti_models/pointpillar_bev_sca_gated_v1/pointpillar_bev_sca_gated_v1_80ep_from_scratch_run2/ckpt/checkpoint_epoch_80.pth`
- Eval log: `/mnt/d/hzw/OpenPCDet-clean/logs_hzw/pointpillar_bev_sca_gated_v1_80ep_eval_epoch80_console.txt`
- Eval result directory: `/mnt/d/hzw/OpenPCDet-clean/output/kitti_models/pointpillar_bev_sca_gated_v1/default/eval/epoch_80/val/default`
- AP_R40 3D Moderate: Car 75.4255, Pedestrian 46.0762, Cyclist 60.7075, Mean 60.7364
- Interpretation note: BEV-SCA-Gated v1 adds a residual gate on top of BEV-SCA v0, but the current validation results do not exceed BEV-SCA v0 or BEV Gated v0 overall. It should be treated as an extension/ablation rather than the current main method.

#### BEV-SCA-Gated v1 Epoch Comparison

| Epoch | Car | Pedestrian | Cyclist | Mean |
|---:|---:|---:|---:|---:|
| 60 | 71.0275 | 39.0400 | 57.1269 | 55.7315 |
| 70 | 75.1232 | 46.8442 | 57.8797 | 59.9490 |
| 75 | 75.2981 | 46.0094 | 60.4444 | 60.5840 |
| 80 | 75.4255 | 46.0762 | 60.7075 | 60.7364 |

## Current Conclusions

1. BEV Concat Fusion v0 obtains a relatively good Car result, but Pedestrian and Cyclist decrease compared with the baseline. This suggests that simple BEV concatenation can introduce image noise and alignment error.
2. BEV Gated Fusion v0 obtains the best Cyclist result, with AP_R40 3D Moderate of 63.9416. This suggests that gated fusion has useful adaptive modality weighting for cyclist targets.
3. BEV-SCA Fusion v0 obtains the best Pedestrian result, with AP_R40 3D Moderate of 47.8874. Compared with the PointPillars baseline Pedestrian result of 45.0693, this is a +2.8181 AP improvement.
4. BEV-SCA Fusion v0 has a three-class mean of 61.3105, which is essentially tied with BEV Gated Fusion v0 at 61.3243. The gap is only 0.0138 AP.
5. BEV-SCA-Gated Fusion v1 does not provide additional overall improvement in the current experiments. It is better positioned as an extension ablation, not as the final main method.
6. The current main-method candidate is BEV-SCA Fusion v0 at epoch75.

## Notes On BEV-CAF v0

BEV Cross-Attention Fusion v0 was explored after the five methods above. Its debug20 result did not meet the preset continuation criterion, so it is not included in the final main table above. It should not be treated as a final result at this stage.

## Next Improvement Directions

The next stage will study the ideas behind Res2Net + PointPillars. The plan is not to copy that method directly, but to borrow useful design directions:

1. Move the fusion position earlier.
   - Current fusion is after Scatter in BEV space.
   - Next direction: explore Pillar/VFE-stage fusion.

2. Strengthen the image feature branch.
   - Current image branch is a small CNN.
   - Next direction: replace or extend it with ResNet18-FPN or ResNet34-FPN.

3. Improve image-LiDAR alignment.
   - Current alignment is simple resize in BEV space.
   - Next direction: use KITTI calibration-based projection and `grid_sample` image feature sampling.

Tentative new module name:

- Pillar-Level Image Feature Sampling Fusion
- Short name: PIS-Fusion

This document only records the direction. No PIS-Fusion implementation is included here.
