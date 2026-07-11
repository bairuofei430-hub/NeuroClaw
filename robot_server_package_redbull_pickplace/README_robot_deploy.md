# Red Bull Can Pick-Place Deployment

This package is for the robot server. It runs YOLO on the G1 left-hand RGB-D camera, filters abnormal boxes, maps selected detections to `base_link`, and builds:

```python
pick_pose  = [x, y, z, qx, qy, qz, qw]
place_pose = [x, y, z, qx, qy, qz, qw]
```

These two poses are passed to `pickplace/pickplace/pick_place_api.py::pick_and_place()`.

## Contents

- `robot_vision_pickplace.py`: live robot pipeline, default dry-run.
- `map_yolo_to_pickplace.py`: offline mapping from saved RGB-D summary to pick/place poses.
- `infer_yolo_redbull_rgbd.py`: offline YOLO + depth test on recorded folders.
- `runs/redbull_yolo/yolo11n_all_cans/weights/best.pt`: trained YOLO weight.
- `pickplace_mapping.example.json`: mapping template for real robot execution.
- `pickplace_mapping.gray8_debug.json`: offline debug only; do not use for real execution.
- `pickplace/pickplace/pick_place_api.py`: existing end-effector pick/place API.

## Install

Use the robot server Python environment where `galbot_sdk` is available.

```bash
cd robot_server_package_redbull_pickplace
python -m pip install -r requirements_robot.txt
```

If `torch` is not already installed, `ultralytics` will install a CPU build by default. For GPU, install the CUDA-compatible PyTorch build first, then install the requirements.

## Required Calibration

Before real execution, edit `pickplace_mapping.example.json`.

Required fields:

- `intrinsics.fx/fy/cx/cy`: left-hand RGB-D camera intrinsics.
- `camera_to_base`: 4x4 transform from `left_arm_camera_color_optical_frame` to `base_link`.
- `tcp_orientation_xyzw`: desired end-effector quaternion.
- `pick_tcp_offset_base`: TCP offset from detected can center for grasping.
- `place_tcp_offset_base`: TCP offset from desired placed can center.
- `workspace_limits_base`: safety limits in `base_link`.

Do not execute with the identity `camera_to_base` placeholder.

## Dry Run

This reads live RGB-D, detects cans, filters boxes, maps `pick-id` and `support-id`, and writes `live_pickplace_request.json`. It does not move the robot.

```bash
python robot_vision_pickplace.py \
  --mapping pickplace_mapping.example.json \
  --pick-id 1 \
  --support-id 2 \
  --output live_pickplace_request.json
```

Check the generated JSON carefully, especially `pick_pose` and `place_pose`.

## Execute

Only after calibration and dry-run validation:

```bash
python robot_vision_pickplace.py \
  --mapping pickplace_mapping.example.json \
  --pick-id 1 \
  --support-id 2 \
  --output live_pickplace_request.json \
  --execute
```

## Box Filtering

Default filtering keeps stable can boxes and rejects obvious abnormal candidates:

- YOLO candidate threshold: `--conf 0.25`
- accepted min confidence: `--filter-min-conf 0.45`
- width/height/area/aspect limits
- metric depth range: `--min-depth-z 0.20 --max-depth-z 1.50`

Tune these arguments on the robot if boxes are too strict or too loose.

## Offline Test

For a recorded RGB-D folder:

```bash
python infer_yolo_redbull_rgbd.py \
  --record-dir record_20260711_171516 \
  --output-dir yolo_rgbd_test \
  --conf 0.25 \
  --filter-min-conf 0.45
```

Then inspect:

- `yolo_rgbd_test/contact_sheet.jpg`
- `yolo_rgbd_test/detections.csv`
- `yolo_rgbd_test/summary.json`
