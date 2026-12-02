# Coop-MARS v4.3 — Focused Main-Line Proof Codebase

## Overview of Fixes Over v4.2

1. **Single Principled Formula Upgrade (`coop_mars_anchor_v43.py`)**:
   - Replaces fixed total budget `W = V` (`w_i = V * alpha_i`, which doubled 2 valid views to `[2, 2, 0, 0]`) with bounded max-normalized weights:
     $$w_i = \frac{s_i}{\max_j s_j} \in [0, 1]$$
   - Zero extra hyperparameters, zero extra forwards, preserves relative view ratios, caps every view at $\le 1$ real mono anchor sample, and does **not** apply group zero-mean recentering (preserving MARS's mono-vs-multi baseline signal).
2. **4x Faster Single-Forward MCQ Subset Scorer (`subset_prob_scorer_v43.py` + `trainer_integration_v43.py`)**:
   - Emits 1 row per `(prompt, mask)` (`10` rows instead of `40` for 4-choice MCQ), gathering all candidate log-probs at `<answer>` in a single forward pass (`~100s/step -> ~25s/step`).
3. **Unambiguous Title-Anchored Real Book-Cover Haystack (`build_v43_title_haystack.py`)**:
   - Explicitly names target book titles `"Title_X"` and `"Title_Y"` in both training (`V=4`) and evaluation (`V=2,4,6,8`).
   - Enforces Union-Find connected-component partitioning (`0` shared single images across `Train / Dev / Confirm`), strict anti-leakage filtering (no option strings inside titles), and counterfactual target-swap verification (`swap_gt != gt`).
4. **Rigorous Per-Question Paired Evaluation & CPU Replay (`eval_v43_rigorous.py`, `probe_and_replay_v43.py`)**:
   - Saves per-question JSONL predictions, decomposes Content Accuracy vs Format Rate vs Overlong Rate, and computes cluster-paired bootstrap 95% CIs over unique `qid`s.
   - Fixes `switch_flip_acc` (rejects static `[0.4, 0.2, 0.3, 0.1]`) and `ema/v4_*` telemetry parsing.

## One-Command Execution (Once GPU Finishes Current Job)

```bash
# 1. Install v4.3 into MARS trainer
/tmp/mp_env/bin/python /data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/v4_3_mainline/trainer_integration_v43.py

# 2. Run Phase A (Zero-Training: build unambiguous dataset + evaluate existing v4.2 checkpoints on Dev)
/tmp/mp_env/bin/python -u /data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/v4_3_mainline/run_v43_mainline.py --phase phase_a_only

# 3. Run Full Focused Main-Line Proof (Legacy MARS `mean` vs `v4_mars_uniform` vs `v43_coop_mars`)
/tmp/mp_env/bin/python -u /data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/v4_3_mainline/run_v43_mainline.py --phase full_mainline --steps 32 --save_freq 16 --seed 42
```
