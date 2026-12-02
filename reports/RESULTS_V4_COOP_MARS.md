# Coop-MARS v4.2 (Parameter-Free SoftAvg) — Full Experimental Report
- **Last Updated (CST)**: `2026-12-02 12:16:54`
- **Completed Checkpoints**: `9` (`cot_sft_zero_rl, ocrvqa_s2027_mars_uniform, ocrvqa_s2027_v4_coop_mars, ocrvqa_s2027_v4_solo_mars, ocrvqa_s42_grpo, ocrvqa_s42_mars_uniform, ocrvqa_s42_v4_coop_mars, ocrvqa_s42_v4_coop_mars_shuffled, ocrvqa_s42_v4_solo_mars`)

## 1. Stage 1: Out-of-Sample Unseen Dev Probe (`ocrvqa[800:844]`, Zero Leakage)
- **Gate Verdict**: **`GO_COOP_MARS`** (`['All 5 Coop-MARS gate checks passed at 95% CI > 0.']`)
- **Part A Exact-16 Spearman**: `Coop = 0.8615` vs `Solo = 0.7441` | Switch Flip Acc: `Coop = 100.0%`, `Solo = 100.0%`

| Perturbation (n=44 unseen) | MARS | Solo | Solo-Shuf | **Coop (SoftAvg)** | Coop-Shuf | Exact-16 | MARS - Coop 95% CI | Shuf - Coop 95% CI |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `plus_black` | `0.2177` | `0.0645` | `0.2704` | **`0.0791`** | `0.3051` | `0.0831` | `[+0.0715, +0.2030]` | `[+0.1545, +0.3025]` |
| `plus_decoy` | `0.2043` | `0.1071` | `0.2382` | **`0.0887`** | `0.2551` | `0.0966` | `[+0.0526, +0.1804]` | `[+0.0945, +0.2409]` |

## 2. Main OCR-VQA Controlled 24-Step RL Duel (Seeds 42 & 2027, Unchanged Single-Pass Inference)

| Arm | Steps | Haystack 2v | Haystack 4v | Haystack 6v | Haystack 8v | Haystack Avg | NuScenes Corrupt Avg | SpatialQA Corrupt Avg | General OOD Avg | Step(s) / Sub(s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `cot_sft_zero_rl` | 0 | 66.00 | 43.00 | 35.00 | 37.00 | **45.25** | 67.67 | 65.83 | **51.22** | `0.0s / 0.0s` |
| `ocrvqa_s42_grpo` | 24 | 70.00 | 57.00 | 48.00 | 42.00 | **54.25** | 68.00 | 65.83 | **50.46** | `161.8s / 0.0s` |
| `ocrvqa_s42_mars_uniform` | 24 | 71.00 | 61.00 | 50.00 | 43.00 | **56.25** | 68.00 | 66.25 | **50.16** | `159.2s / 0.0s` |
| `ocrvqa_s42_v4_solo_mars` | 24 | 71.00 | 56.00 | 47.00 | 54.00 | **57.00** | 68.00 | 68.33 | **50.17** | `206.8s / 49.7s` |
| `ocrvqa_s42_v4_coop_mars` | 24 | 75.00 | 56.00 | 51.00 | 50.00 | **58.00** | 68.67 | 67.08 | **49.95** | `258.3s / 100.2s` |
| `ocrvqa_s42_v4_coop_mars_shuffled` | 24 | 70.00 | 55.00 | 49.00 | 43.00 | **54.25** | 67.67 | 64.17 | **50.36** | `258.4s / 99.2s` |
| `ocrvqa_s2027_mars_uniform` | 24 | 71.00 | 58.00 | 50.00 | 43.00 | **55.50** | 67.33 | 65.00 | **50.09** | `163.4s / 0.0s` |
| `ocrvqa_s2027_v4_solo_mars` | 24 | 74.00 | 64.00 | 51.00 | 50.00 | **59.75** | 68.33 | 68.33 | **50.56** | `211.4s / 51.2s` |
| `ocrvqa_s2027_v4_coop_mars` | 24 | 76.00 | 53.00 | 45.00 | 43.00 | **54.25** | 68.00 | 65.42 | **50.72** | `264.2s / 103.4s` |

### 2-Seed Summary (`Seed 42` & `Seed 2027`, Mean ± Std)

| Method | Haystack Avg (Mean ± Std) | NuScenes Corrupt Avg | General OOD Avg |
|---|---|---|---|
| **Uniform MARS** | `55.88 ± 0.38` | `67.66 ± 0.34` | `50.12 ± 0.03` |
| **Solo-MARS** | `58.38 ± 1.38` | `68.16 ± 0.16` | `50.37 ± 0.20` |
| **Coop-MARS (SoftAvg)** | `56.12 ± 1.88` | `68.34 ± 0.34` | `50.34 ± 0.38` |
