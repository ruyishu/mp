# Coop-MARS / MVC-RL: Principled Multi-View Advantage Anchoring for Multimodal RL

Complete codebase, patched `MARS` (`verl`) training framework, evaluation suites, all `v1 -> v4.3` experimental reports & metric JSONs, and H4 (H200) migration guide.

---

## 1. Motivation & Core Method (`v4.3 Mainline`)

Multi-image / multi-view Multimodal RL (`MARS`, GRPO/DAPO with single-view anchor rollouts) suffers from a fundamental dilemma when views are incomplete, noisy, or contain real distractor images:
- **Uniform Mean (`MARS`, $w_i = 1$)**: Blind/irrelevant distractor views dilute the single-view baseline toward zero.
- **Hard Max / Unbounded Re-weighting**: Lucky guesses on ambiguous/blurry views inflate the baseline and falsely penalize correct multi-view reasoning.

**`Coop-MARS v4.3` (`v4_3_mainline/`)** resolves both failure modes with zero extra hyperparameters:
1. **Bounded Max-Normalized Sufficiency Weights (`v4_3_mainline/coop_mars_anchor_v43.py`)**:
   $$w_i = \frac{s_i}{\max_j s_j} \in [0, 1]$$
   Preserves relative view reliability ratios, zeroes out blind distractor views ($s_i = 0 \Rightarrow w_i = 0$), caps every view at $\le 1$ real mono anchor sample (fixing `W=V` weight inflation), and preserves MARS's mono-vs-multi baseline signal without zero-mean group recentering.
2. **4x Faster Single-Forward MCQ Subset Scorer (`v4_3_mainline/subset_prob_scorer_v43.py` + `trainer_integration_v43.py`)**:
   Evaluates all candidate option log-probs at `<answer>` in a single forward pass (`10` subset rows instead of `40` for 4-choice MCQ, cutting step time ~4x).
3. **Unambiguous Title-Anchored Real Book-Cover Haystack (`v4_3_mainline/build_v43_title_haystack.py`)**:
   Union-Find zero-image-overlap split across `Train / Dev / Confirm`, anti-leakage option filtering, and counterfactual target-swap verification (`swap_gt != gt`).
4. **Rigorous Cluster-Paired Bootstrap Evaluation (`v4_3_mainline/eval_v43_rigorous.py`)**:
   Decomposes Content Accuracy, Format Rate, and Overlong Rate with paired bootstrap 95% CIs over unique question IDs.

---

## 2. Repository Structure

```text
mp/
├── v4_3_mainline/              # CURRENT CANONICAL MAINLINE (Coop-MARS v4.3)
│   ├── coop_mars_anchor_v43.py # w_i = s_i / max_j s_j bounded anchor weighting
│   ├── subset_prob_scorer_v43.py # 4x faster single-forward MCQ subset log-prob scorer
│   ├── trainer_integration_v43.py # Installs v4.3 hooks cleanly into MARS/verl RayPPOTrainer
│   ├── build_v43_title_haystack.py # Zero-overlap unambiguous real book-cover haystack builder
│   ├── eval_v43_rigorous.py    # Paired bootstrap & error-decomposed evaluator
│   ├── run_v43_mainline.py     # End-to-end Phase A/B + 32-step controlled duel runner
│   └── test_v43_cpu_regression.py # Deterministic CPU unit/regression suite
├── v4_coop_mars/               # v4.0-v4.2 Cooperative Subset Sufficiency modules
├── scripts/                    # Dataset builders, LLVIP/SpatialQA/nuScenes/OCR-VQA & general OOD evaluators
├── MARS/                       # Full patched MARS (verl) RL framework + MARS/data/questions/*.json
├── reports/                    # All Markdown result tables (RESULTS_V43_MAINLINE.md, RESULTS_V3_MAIN.md, etc.)
├── run_summaries/              # Per-run metrics_*.json, v3_general_ood.json, v3_haystack_scaling.json, etc.
├── env/                        # Frozen package versions from H1 working environment
├── EXPERIMENT_PLAN_MVC_RL.md   # Master experimental design & table/figure blueprint
└── MIGRATION_H4_GUIDE.md       # Step-by-step setup, base models, and dataset migration on H4 (H200)
```

See **[MIGRATION_H4_GUIDE.md](MIGRATION_H4_GUIDE.md)** for full H4 setup and data/checkpoint transfer instructions.
