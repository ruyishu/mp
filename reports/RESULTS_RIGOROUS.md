# Rigorous & De-leaked MARS Baseline Results (Qwen2.5-VL-3B-Instruct)

| Time | Method | Dataset | Step | Union (%) | Multi (%) | Per-Source Mono (%) | Grounding mIoU (Union / Multi) | Time (min) |
|---|---|---|---|---|---|---|---|---|
| 2026-11-27 13:07:42 | `Base_Qwen2.5-VL-3B` | `ocrvqa` | 0 | **93.15** | **65.75** | 83.6 / 76.7 | - | 1.8 |
| 2026-11-27 13:09:30 | `Base_Qwen2.5-VL-3B` | `spatialqa` | 0 | **83.75** | **75.00** | 73.8 / 50.0 | - | 1.8 |
| 2026-11-27 13:22:30 | `Base_Qwen2.5-VL-3B` | `nuscenes` | 0 | **86.00** | **78.00** | 45.0 / 47.0 / 49.0 / 38.0 / 40.0 / 43.0 | - | 13.0 |
| 2026-11-27 14:39:43 | `Base_Qwen2.5-VL-3B` | `llvip` | 0 | **62.17** | **45.42** | 46.3 / 48.9 | 56.04 / 46.38 | 77.2 |
| 2026-11-27 16:20:19 | `vanilla_dapo_ocrvqa` | `ocrvqa` | step_70 (97m) | **98.63** | **95.89** | 93.2 / 90.4 | - | 2.6 |
| 2026-11-27 17:35:45 | `mars_dapo_ocrvqa` | `ocrvqa` | step_40 (72m) | **95.89** | **94.52** | 89.0 / 82.2 | - | 2.4 |
| 2026-11-27 23:22:02 | `vanilla_dapo_spatialqa` | `spatialqa` | step_50 (256m) | **83.75** | **67.50** | 72.5 / 57.5 | - | 2.4 |
| 2026-11-28 03:55:52 | `mars_dapo_spatialqa` | `spatialqa` | step_50 (270m) | **72.50** | **61.25** | 63.8 / 55.0 | - | 2.8 |
| 2026-11-28 07:38:07 | `vanilla_dapo_nuscenes` | `nuscenes` | step_8 (208m) | **87.00** | **75.00** | 51.0 / 49.0 / 53.0 / 40.0 / 43.0 / 44.0 | - | 12.8 |
| 2026-11-28 10:47:07 | `mars_dapo_nuscenes` | `nuscenes` | step_8 (173m) | **89.00** | **76.00** | 52.0 / 49.0 / 55.0 / 42.0 / 45.0 / 42.0 | - | 14.4 |
