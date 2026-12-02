# IMVC-BiCo Overnight Master Report (Updated 2026-12-01 09:42:23)

**Circuit Breaker Status**: `STOPPED_EARLY | nuS_clean=+1.00, nuS_deg=+1.34, HayAvg_vs_MARS=+6.00, HayAvg_vs_PAPO=-1.67, V8_vs_MARS=+10.00, OOD_vs_MARS=-1.46`


## Phase 1: Natural 6-Camera nuScenes (Clean + 50% Camera Degradation)

| Method | Clean Multi (%) | Clean Union (%) | Gaussian Noise | Motion Blur | Black Occlusion | Corrupt Avg |
|---|---:|---:|---:|---:|---:|---:|
| `Vanilla_DAPO` | **79.00** | **89.00** | **69.00** | **72.00** | **65.00** | **68.67** |
| `MARS_Mean` | **80.00** | **88.00** | **67.00** | **71.00** | **64.00** | **67.33** |
| `MVC_RL_v3 (Scalar)` | **82.00** | **89.00** | **69.00** | **72.00** | **64.00** | **68.33** |
| `IMVC_BiCo (Ours)` | **81.00** | **88.00** | **69.00** | **72.00** | **65.00** | **68.67** |

## Phase 2 & 3: Unlabeled Incomplete & Distracted Multi-View RL (V=4, 32 Steps)

| Experiment | V=2 | V=4 (+2) | V=6 (+4) | V=8 (+6) | Haystack Avg (V4/6/8) | MUIRBench | BLINK | Mantis | MMStar | OOD Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `noisy_v4_vanilla` | **74.00** | **62.00** | **50.00** | **50.00** | **54.00** | **33.67** | **51.04** | **60.37** | **56.00** | **50.27** |
| `noisy_v4_mars` | **76.00** | **57.00** | **45.00** | **49.00** | **50.33** | **33.17** | **51.64** | **65.90** | **55.40** | **51.53** |
| `noisy_v4_papo_all` | **78.00** | **69.00** | **52.00** | **53.00** | **58.00** | **32.63** | **50.43** | **59.91** | **54.20** | **49.29** |
| `noisy_v4_imvc_bico` | **76.00** | **57.00** | **53.00** | **59.00** | **56.33** | **32.43** | **48.60** | **64.06** | **55.20** | **50.07** |
