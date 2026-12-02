# MVC-RL (v3) Master Exam Summary (Updated 2026-11-30 17:40:16)


## Table 2: Zero-Shot General Multi-Image & Single-Image Benchmarks

| Method | MUIRBench (1,126) | BLINK (Multi) | Mantis-Eval (217) | MMStar (500) | Overall Avg |
|---|---:|---:|---:|---:|---:|
| `Base_Qwen2.5-VL-3B` | - | - | - | - | - |
| `Vanilla_DAPO` | - | - | - | - | - |
| `MARS_Mean` | - | **48.60** | **59.91** | **25.60** | **44.70** |

## Figure 2a: Controlled Haystack Scaling on OCR-VQA_100 (V=2 -> 4 -> 6 -> 8)

| Method | V=2 | V=4 (+2) | V=6 (+4) | V=8 (+6) | Drop (V8-V2) |
|---|---:|---:|---:|---:|---:|
| `Base_Qwen2.5-VL-3B` | **68.00** | **44.00** | **42.00** | **37.00** | -31.00 |
| `Vanilla_DAPO` | **77.00** | **62.00** | **53.00** | **53.00** | -24.00 |
| `MARS_Mean` | **74.00** | **62.00** | **50.00** | **41.00** | -33.00 |

## Figure 2b: Physical Sensor Degradation on nuScenes (50% Cameras Corrupted)

| Method | Clean | Gaussian Noise | Motion Blur | Black Occlusion | Corrupt Avg |
|---|---:|---:|---:|---:|---:|

## Table 1d: LLVIP (3,463-item Native 1280x1024 RGB+Infrared Grounding)

| Method | Mode | Multi Acc@0.5 (%) | Multi mIoU (%) |
|---|---|---:|---:|
| `CoT_SFT_Native` | `sft` | **40.28** | **42.86** |
