# Coop-MARS v4.3 Main-Line Proof Report (Updated `2026-12-02 12:54:08`)

## 1. Phase A: Existing v4.2 Checkpoints on Unambiguous Title-Haystack Dev

| Checkpoint | Dev V2 | Dev V4 | Dev V6 | Dev V8 | **Dev Avg** | **Distractor V4/6/8** | Format% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cot_sft` | 71.67 | 76.67 | 73.33 | 73.33 | **73.75** | **74.44** | 100.0% |
| `v42_s42_mars_uniform` | 76.67 | 85.83 | 79.17 | 77.50 | **79.79** | **80.83** | 100.0% |
| `v42_s42_solo_mars` | 77.50 | 85.83 | 80.00 | 77.50 | **80.21** | **81.11** | 100.0% |
| `v42_s42_coop_mars` | 76.67 | 85.00 | 80.00 | 78.33 | **80.00** | **81.11** | 100.0% |
| `v42_s2027_mars_uniform` | 80.00 | 85.00 | 81.67 | 74.17 | **80.21** | **80.28** | 100.0% |
| `v42_s2027_solo_mars` | 79.17 | 88.33 | 78.33 | 77.50 | **80.83** | **81.39** | 100.0% |
| `v42_s2027_coop_mars` | 76.67 | 85.00 | 80.83 | 76.67 | **79.79** | **80.83** | 100.0% |

```json
{
  "seed42_coop_minus_uniform_all": {
    "n_qids": 120,
    "diff_pts": 0.21,
    "ci_low": -2.08,
    "ci_high": 2.5,
    "wins_a": 14,
    "wins_b": 13,
    "ties": 93,
    "sign_p": 1.0
  },
  "seed42_coop_minus_uniform_V468": {
    "n_qids": 120,
    "diff_pts": 0.28,
    "ci_low": -2.5,
    "ci_high": 3.06,
    "wins_a": 13,
    "wins_b": 12,
    "ties": 95,
    "sign_p": 1.0
  },
  "seed42_coop_minus_solo_V468": {
    "n_qids": 120,
    "diff_pts": 0.0,
    "ci_low": -2.78,
    "ci_high": 2.78,
    "wins_a": 12,
    "wins_b": 13,
    "ties": 95,
    "sign_p": 1.0
  },
  "seed2027_coop_minus_uniform_all": {
    "n_qids": 120,
    "diff_pts": -0.42,
    "ci_low": -2.92,
    "ci_high": 1.88,
    "wins_a": 12,
    "wins_b": 13,
    "ties": 95,
    "sign_p": 1.0
  },
  "seed2027_coop_minus_uniform_V468": {
    "n_qids": 120,
    "diff_pts": 0.56,
    "ci_low": -1.94,
    "ci_high": 3.06,
    "wins_a": 12,
    "wins_b": 10,
    "ties": 98,
    "sign_p": 0.83181
  },
  "seed2027_coop_minus_solo_V468": {
    "n_qids": 120,
    "diff_pts": -0.56,
    "ci_low": -3.89,
    "ci_high": 2.5,
    "wins_a": 14,
    "wins_b": 14,
    "ties": 92,
    "sign_p": 1.0
  }
}
```

## 2. Main-Line Controlled RL Duel on Unambiguous Title-Haystack Confirm (Blind Test)

| Arm | Mode | Steps | Confirm V2 | V4 | V6 | V8 | **Confirm Avg** | **Distractor V4/6/8** | Legacy Haystack Avg | OOD Avg | Step(s)/Sub(s) | AdvMean | EffB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
