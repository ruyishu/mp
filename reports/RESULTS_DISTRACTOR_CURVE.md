# Anti-Distractor View Scaling Curve on SpatialQA (Multi-Source Accuracy %)

| Time | Method | Anchor Mode | V=2 (0 Corrupt) | V=3 (+1 Corrupt) | V=4 (+2 Corrupt) | V=6 (+4 Corrupt) | Drop (V2->V6) |
|---|---|---|---|---|---|---|---|
| 2026-11-28 13:13:38 | `Base_Qwen2.5-VL-3B` | `base` | **75.00** | **77.50** | **78.75** | **77.50** | +2.50 |
| 2026-11-28 14:51:49 | `CoT_SFT` | `sft` | **75.00** | **71.25** | **75.00** | **75.00** | +0.00 |
| 2026-11-28 20:00:49 | `vanilla_dapo_spatialqa` | `none` | **75.00** | **76.25** | **75.00** | **73.75** | -1.25 |
| 2026-11-28 21:42:24 | `mars_mean_spatialqa` | `mean` | **77.50** | **77.50** | **73.75** | **77.50** | +0.00 |
| 2026-11-28 23:25:18 | `anchor_max_spatialqa` | `max` | **77.50** | **77.50** | **76.25** | **76.25** | -1.25 |
| 2026-11-29 01:07:13 | `asterism_spatialqa` | `asterism` | **75.00** | **75.00** | **75.00** | **76.25** | +1.25 |
| 2026-11-29 02:52:58 | `ema_ours_spatialqa` | `evidential` | **72.50** | **76.25** | **76.25** | **77.50** | +5.00 |
