#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pcdet.utils import calibration_kitti, object3d_kitti  # noqa: E402


CLASS_TO_SCORE_COLUMN = {
    'Car': 0,
    'Pedestrian': 1,
    'Cyclist': 2,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate oracle PointPainting-lite KITTI point clouds with 8 float32 features.'
    )
    parser.add_argument(
        '--kitti_root',
        type=Path,
        default=Path('/mnt/d/hzw/SFA3D-master/dataset/kitti'),
        help='KITTI root containing training/{velodyne,calib,label_2,image_2}.',
    )
    parser.add_argument(
        '--split',
        type=str,
        default='all_training',
        help='ImageSets split name, or all_training to process every training/velodyne bin.',
    )
    parser.add_argument(
        '--out_dir',
        type=Path,
        default=Path('/mnt/d/hzw/SFA3D-master/dataset/kitti/training/velodyne_painted_lite'),
        help='Output directory for painted .bin files.',
    )
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing painted .bin files.')
    return parser.parse_args()


def resolve_path(path):
    path = Path(path)
    if path.exists():
        return path
    path_str = str(path).replace('\\', '/')
    if path_str.startswith('/mnt/'):
        drive = path_str[5:6].upper()
        rest = path_str[6:].lstrip('/').replace('/', '\\')
        win_path = Path(f'{drive}:\\{rest}')
        if win_path.exists() or win_path.parent.exists():
            return win_path
    return path


def get_sample_ids(kitti_root, split):
    if split == 'all_training':
        velodyne_dir = kitti_root / 'training' / 'velodyne'
        return sorted(p.stem for p in velodyne_dir.glob('*.bin'))

    split_file = kitti_root / 'ImageSets' / f'{split}.txt'
    if not split_file.exists():
        raise FileNotFoundError(f'Split file not found: {split_file}')
    return [line.strip() for line in split_file.read_text().splitlines() if line.strip()]


def read_image_shape(image_path):
    with Image.open(image_path) as image:
        width, height = image.size
    return height, width


def paint_one_sample(sample_id, training_dir, out_dir, overwrite=False):
    out_path = out_dir / f'{sample_id}.bin'
    if out_path.exists() and not overwrite:
        painted = np.fromfile(str(out_path), dtype=np.float32).reshape(-1, 8)
        stats = collect_stats(painted)
        stats['skipped_existing'] = 1
        return stats

    lidar_path = training_dir / 'velodyne' / f'{sample_id}.bin'
    calib_path = training_dir / 'calib' / f'{sample_id}.txt'
    label_path = training_dir / 'label_2' / f'{sample_id}.txt'
    image_path = training_dir / 'image_2' / f'{sample_id}.png'

    points = np.fromfile(str(lidar_path), dtype=np.float32).reshape(-1, 4)
    scores = np.zeros((points.shape[0], 4), dtype=np.float32)

    calib = calibration_kitti.Calibration(calib_path)
    pts_img, pts_depth = calib.lidar_to_img(points[:, :3])
    img_h, img_w = read_image_shape(image_path)
    valid = (
        (pts_depth >= 0)
        & (pts_img[:, 0] >= 0)
        & (pts_img[:, 0] < img_w)
        & (pts_img[:, 1] >= 0)
        & (pts_img[:, 1] < img_h)
    )

    for obj in object3d_kitti.get_objects_from_label(label_path):
        score_col = CLASS_TO_SCORE_COLUMN.get(obj.cls_type)
        if score_col is None:
            continue
        x1, y1, x2, y2 = obj.box2d
        in_box = (
            valid
            & (pts_img[:, 0] >= x1)
            & (pts_img[:, 0] <= x2)
            & (pts_img[:, 1] >= y1)
            & (pts_img[:, 1] <= y2)
        )
        scores[in_box, score_col] = 1.0

    scores[:, 3] = scores[:, :3].max(axis=1)
    painted = np.concatenate([points, scores], axis=1).astype(np.float32, copy=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    painted.tofile(str(out_path))
    stats = collect_stats(painted)
    stats['skipped_existing'] = 0
    return stats


def collect_stats(painted):
    finite = np.isfinite(painted).all()
    nonzero = painted[:, 4:8] > 0
    return {
        'num_points': int(painted.shape[0]),
        'shape_ok': int(painted.ndim == 2 and painted.shape[1] == 8),
        'empty': int(painted.shape[0] == 0),
        'finite': int(finite),
        'car_nonzero': int(nonzero[:, 0].sum()),
        'ped_nonzero': int(nonzero[:, 1].sum()),
        'cyc_nonzero': int(nonzero[:, 2].sum()),
        'fg_nonzero': int(nonzero[:, 3].sum()),
    }


def main():
    args = parse_args()
    kitti_root = resolve_path(args.kitti_root)
    out_dir = resolve_path(args.out_dir)
    training_dir = kitti_root / 'training'
    sample_ids = get_sample_ids(kitti_root, args.split)

    totals = {
        'num_points': 0,
        'shape_ok': 0,
        'empty': 0,
        'finite': 0,
        'car_nonzero': 0,
        'ped_nonzero': 0,
        'cyc_nonzero': 0,
        'fg_nonzero': 0,
        'skipped_existing': 0,
    }

    for idx, sample_id in enumerate(sample_ids, start=1):
        stats = paint_one_sample(sample_id, training_dir, out_dir, overwrite=args.overwrite)
        for key in totals:
            totals[key] += stats[key]
        if idx % 500 == 0 or idx == len(sample_ids):
            print(f'Processed {idx}/{len(sample_ids)} samples')

    bin_count = len(list(out_dir.glob('*.bin')))
    num_points = max(totals['num_points'], 1)
    print('--------------- PointPainting-lite summary ---------------')
    print(f'Processed samples: {len(sample_ids)}')
    print(f'Painted bin count: {bin_count}')
    print(f'All processed bins are [N,8]: {totals["shape_ok"] == len(sample_ids)}')
    print(f'Average painted fg ratio: {totals["fg_nonzero"] / num_points:.6f}')
    print(f'car nonzero ratio: {totals["car_nonzero"] / num_points:.6f}')
    print(f'ped nonzero ratio: {totals["ped_nonzero"] / num_points:.6f}')
    print(f'cyc nonzero ratio: {totals["cyc_nonzero"] / num_points:.6f}')
    print(f'fg nonzero ratio: {totals["fg_nonzero"] / num_points:.6f}')
    print(f'Empty files among processed samples: {totals["empty"]}')
    print(f'Bins with finite values: {totals["finite"]}/{len(sample_ids)}')
    print(f'Skipped existing bins: {totals["skipped_existing"]}')
    print(f'Output directory: {out_dir}')


if __name__ == '__main__':
    main()
