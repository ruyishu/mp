# MARS Single-H20 Reproduction Results

| Time | Method / Model | Dataset | Step | Official Acc (%) | Official mIoU | All-Sample Acc (%) | All-Sample mIoU | Time (min) |
|---|---|---|---|---|---|---|---|---|
| 2026-11-27 01:05:50 | `Base_Qwen2.5-VL-3B` | `ocrvqa` | 0 | 65.75 | - | - | - | 2.0 |
| 2026-11-27 01:07:51 | `Base_Qwen2.5-VL-3B` | `nuscenes` | 0 | 61.00 | - | - | - | 2.0 |
| 2026-11-27 01:09:21 | `Base_Qwen2.5-VL-3B` | `spatialqa` | 0 | 76.25 | - | - | - | 1.5 |
| 2026-11-27 01:38:21 | `Base_Qwen2.5-VL-3B` | `llvip` | 0 | - | - | 45.68 | 0.4646 | 29.0 |
| 2026-11-27 06:18:44 | `mars_dapo_ocrvqa` | `ocrvqa` | step_74 (106m) | 97.26 | - | - | - | 2.3 |
| 2026-11-27 12:35:10 | `mars_dapo_nuscenes` | `nuscenes` | step_25 | 59.00 | - | - | - | 0.2 |
