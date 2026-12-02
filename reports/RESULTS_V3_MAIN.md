# MVC-RL (v3) Main Results — Table 1 Unified Leaderboard (Qwen2.5-VL-3B)

> Pre-completed baselines from v2 (`Base`, `CoT_SFT`, `Vanilla`, `MARS`, `Hard Max`, `ASTERISM`, and `v2-Sym-EMA` ablation) are imported automatically for zero-waste side-by-side comparison.

| Time | Method | Mode | Benchmark | Step | Union (%) | Multi (%) | Per-Source Mono (%) | mIoU (U / M) | Note |
|---|---|---|---|---|---:|---:|---|---|---|
| 2026-11-29 22:21:21 | `Base_Qwen2.5-VL-3B` | `base` | `spatialqa` | 0 | **83.75** | **75.00** | 73.8 / 50.0 | - | reused |
| 2026-11-29 22:21:21 | `Base_Qwen2.5-VL-3B` | `base` | `nuscenes` | 0 | **86.00** | **78.00** | 45.0 / 47.0 / 49.0 / 38.0 / 40.0 / 43.0 | - | reused |
| 2026-11-29 22:21:21 | `Base_Qwen2.5-VL-3B` | `base` | `ocrvqa_100` | 0 | **88.00** | **64.00** | 64.0 / 75.0 | - | reused |
| 2026-11-29 22:21:21 | `Base_Qwen2.5-VL-3B` | `base` | `ocrvqa_73` | 0 | **93.15** | **65.75** | 83.6 / 76.7 | - | reused |
| 2026-11-29 22:21:21 | `Base_Qwen2.5-VL-3B` | `base` | `llvip` | 0 | **62.17** | **45.42** | 46.3 / 48.9 | 56.04 / 46.38 | reused |
| 2026-11-29 22:21:21 | `CoT_SFT` | `sft` | `spatialqa` | 2ep | **82.50** | **75.00** | 76.2 / 48.8 | - | reused |
| 2026-11-29 22:21:21 | `CoT_SFT` | `sft` | `nuscenes` | 2ep | **87.00** | **80.00** | 53.0 / 51.0 / 52.0 / 41.0 / 45.0 / 42.0 | - | reused |
| 2026-11-29 22:21:21 | `CoT_SFT` | `sft` | `ocrvqa_100` | 2ep | **85.00** | **70.00** | 62.0 / 69.0 | - | reused |
| 2026-11-29 22:21:21 | `CoT_SFT` | `sft` | `ocrvqa_73` | 2ep | **91.78** | **64.38** | 80.8 / 74.0 | - | reused |
| 2026-11-29 22:21:21 | `vanilla_dapo_spatialqa` | `none` | `spatialqa` | step_32 | **77.50** | **75.00** | 75.0 / 47.5 | - | reused-v2 |
| 2026-11-29 22:21:21 | `mars_mean_spatialqa` | `mean` | `spatialqa` | step_32 | **80.00** | **77.50** | 78.8 / 53.8 | - | reused-v2 |
| 2026-11-29 22:21:21 | `anchor_max_spatialqa` | `max` | `spatialqa` | step_32 | **78.75** | **77.50** | 76.2 / 52.5 | - | reused-v2 |
| 2026-11-29 22:21:21 | `asterism_spatialqa` | `asterism` | `spatialqa` | step_32 | **81.25** | **75.00** | 75.0 / 52.5 | - | reused-v2 |
| 2026-11-29 22:21:21 | `sym_ema_v2_spatialqa` | `sym_ablation` | `spatialqa` | step_32 | **82.50** | **72.50** | 80.0 / 55.0 | - | ablation(no-mask) |
| 2026-11-29 22:21:21 | `vanilla_dapo_ocrvqa` | `none` | `ocrvqa_100` | step_32 | **84.00** | **84.00** | 64.0 / 75.0 | - | reused-v2 |
| 2026-11-29 22:21:22 | `vanilla_dapo_ocrvqa` | `none` | `ocrvqa_73` | step_32 | **95.89** | **87.67** | 89.0 / 83.6 | - | reused-v2 |
| 2026-11-29 22:21:22 | `mars_mean_ocrvqa` | `mean` | `ocrvqa_100` | step_32 | **85.00** | **82.00** | 65.0 / 77.0 | - | reused-v2 |
| 2026-11-29 22:21:22 | `mars_mean_ocrvqa` | `mean` | `ocrvqa_73` | step_32 | **97.26** | **87.67** | 89.0 / 86.3 | - | reused-v2 |
| 2026-11-29 22:21:22 | `anchor_max_ocrvqa` | `max` | `ocrvqa_100` | step_32 | **83.00** | **75.00** | 64.0 / 74.0 | - | reused-v2 |
| 2026-11-29 22:21:22 | `anchor_max_ocrvqa` | `max` | `ocrvqa_73` | step_32 | **95.89** | **83.56** | 87.7 / 83.6 | - | reused-v2 |
| 2026-11-29 22:21:22 | `asterism_ocrvqa` | `asterism` | `ocrvqa_100` | step_32 | **83.00** | **79.00** | 65.0 / 74.0 | - | reused-v2 |
| 2026-11-29 22:21:22 | `asterism_ocrvqa` | `asterism` | `ocrvqa_73` | step_32 | **95.89** | **80.82** | 89.0 / 83.6 | - | reused-v2 |
| 2026-11-29 22:21:22 | `sym_ema_v2_ocrvqa` | `sym_ablation` | `ocrvqa_100` | step_32 | **83.00** | **82.00** | 67.0 / 72.0 | - | ablation(no-mask) |
| 2026-11-29 22:21:22 | `sym_ema_v2_ocrvqa` | `sym_ablation` | `ocrvqa_73` | step_32 | **95.89** | **89.04** | 91.8 / 80.8 | - | ablation(no-mask) |
| 2026-11-29 22:21:22 | `vanilla_dapo_nuscenes` | `none` | `nuscenes` | step_16 | **89.00** | **79.00** | 52.0 / 51.0 / 57.0 / 45.0 / 45.0 / 48.0 | - | reused-v2 |
| 2026-11-29 22:21:22 | `mars_mean_nuscenes` | `mean` | `nuscenes` | step_16 | **88.00** | **80.00** | 53.0 / 51.0 / 58.0 / 44.0 / 44.0 / 46.0 | - | reused-v2 |
| 2026-11-29 22:21:22 | `anchor_max_nuscenes` | `max` | `nuscenes` | step_16 | **89.00** | **82.00** | 53.0 / 53.0 / 53.0 / 43.0 / 46.0 / 42.0 | - | reused-v2 |
| 2026-11-29 22:21:22 | `asterism_nuscenes` | `asterism` | `nuscenes` | step_16 | **88.00** | **81.00** | 49.0 / 50.0 / 54.0 / 42.0 / 46.0 / 42.0 | - | reused-v2 |
| 2026-11-29 22:21:22 | `sym_ema_v2_nuscenes` | `sym_ablation` | `nuscenes` | step_8 | **87.00** | **81.00** | 51.0 / 51.0 / 53.0 / 42.0 / 45.0 / 45.0 | - | ablation(no-mask) |
| 2026-11-29 23:52:07 | `mvc_rl_v3_spatialqa` | `mvc` | `spatialqa` | step_24 (86m) | **80.00** | **72.50** | 76.2 / 50.0 | - | 2.8m |
| 2026-11-30 01:01:33 | `mvc_rl_v3_ocrvqa` | `mvc` | `ocrvqa_100` | step_32 (60m) | **85.00** | **83.00** | 67.0 / 78.0 | - | 2.7m |
| 2026-11-30 01:03:23 | `mvc_rl_v3_ocrvqa` | `mvc` | `ocrvqa_73` | step_32 (60m) | **97.26** | **86.30** | 90.4 / 87.7 | - | 1.8m |
| 2026-11-30 04:08:38 | `mvc_rl_v3_nuscenes` | `mvc` | `nuscenes` | step_16 (171m) | **89.00** | **82.00** | 53.0 / 52.0 / 56.0 / 43.0 / 46.0 / 44.0 | - | 13.7m |
| 2026-11-30 11:13:14 | `CoT_SFT_Native` | `sft` | `llvip` | 1ep | **-** | **40.28** | - | - / 42.86 | native-1280x1024 |
| 2026-11-30 12:57:49 | `mvc_corl_v4_spatialqa` | `mvc_corl` | `spatialqa` | step_28 (101m) | **75.00** | **70.00** | 75.0 / 48.8 | - | 3.0m |
| 2026-11-30 14:08:34 | `mvc_corl_v4_ocrvqa` | `mvc_corl` | `ocrvqa_100` | step_32 (61m) | **83.00** | **80.00** | 65.0 / 75.0 | - | 2.8m |
| 2026-11-30 14:10:24 | `mvc_corl_v4_ocrvqa` | `mvc_corl` | `ocrvqa_73` | step_32 (61m) | **95.89** | **84.93** | 89.0 / 84.9 | - | 1.8m |
| 2026-11-30 20:57:34 | `imvc_push_spatialqa` | `mvc+imvc_waste` | `spatialqa` | step_24 (110m) | **78.75** | **76.25** | 77.5 / 52.5 | - | gamma=0.01,eta=0.002 |
