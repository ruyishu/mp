# v4 Coop-MARS: Weighted Mono-Anchored RL (Solo + Removal Contribution)

Self-contained implementation of the consensus **v4** scheme improving MARS (`arXiv:2605.25437`) via per-view solo and leave-one-out removal contribution weighting, strictly holding inference unchanged and isolating a single clean variable.

## File Map (Mirrored Locally & Wired into H1 MARS Repo)

| Local Review Path (`d:\Users\kun.z\Desktop\cvpr\mp\v4_coop_mars\`) | H1 Wired Path (`/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/...`) | Role |
|---|---|---|
| `coop_mars_anchor.py` | `MARS/verl/trainer/ppo/coop_mars_anchor.py` | Core permutation-invariant math: exact $2^V$ Shapley, separate $(\Delta^{\text{solo}}_i, \Delta^{\text{rem}}_i)$, fixed-budget ($\sum w_i = V$) anchor weighting (`v4_mars_uniform`, `v4_solo_mars`, `v4_coop_mars`, `v4_coop_mars_shuffled`), and `verl` batch advantage wrapper. |
| `subset_prob_scorer.py` | `MARS/verl/trainer/ppo/subset_prob_scorer.py` | Fixed-resolution, fixed-RoPE-slot direct choice/answer probability scorer (`HFSubsetProbScorer` for Phase-1 probe + `build_verl_subset_scoring_proto` / `parse_verl_subset_logprobs` reusing FSDP `compute_log_prob` in Phase-2 RL). |
| `trainer_integration_v4.py` | `scripts/trainer_integration_v4.py` | Idempotent patcher wiring v4 modes into `MARS/verl/trainer/ppo/evidential_anchor.py` and `MARS/recipe/dapo/dapo_ray_trainer.py` (disables deadlock rescue & Push/Pull, enforces symmetric group filtering & fixed-slot mono probes). |
| `probe_v4_16subsets.py` | `scripts/probe_v4_16subsets.py` | **Phase 1 Zero-Training Probe**: $2^4=16$ exact subset Shapley fidelity, Question-Switch & Permutation Equivariance (Suite A), and `+2 Black` vs `+2 Plausible Decoy` offline advantage replay with per-question paired Bootstrap 95% CI (Suite B). |
| `run_v4_phase2_duel.py` | `scripts/run_v4_phase2_duel.py` | **Phase 2 Equal-Budget 4-Way Short RL Duel**: `GRPO` vs `v4_mars_uniform` vs `v4_coop_mars` / `v4_solo_mars` vs `v4_coop_mars_shuffled`, logging wall-clock s/step and peak VRAM. |
| `test_v4_cpu_regression.py` | `scripts/test_v4_cpu_regression.py` | Zero-GPU 8-test regression suite verifying Shapley efficiency, exact 24-permutation invariance, total weight conservation, pure chaining invariance, black-screen dilution restoration, decoy suppression, shuffled control, and `verl` integration. |

## Core Equations Verified

1. **Separate Observables** (fixed image slots & resolutions, neutral mean-gray canvas for masked views):
   $$\Delta^{\text{solo}}_i = u(\{i\}) - u(\emptyset), \qquad \Delta^{\text{rem}}_i = u(\mathcal{V}) - u(\mathcal{V}\setminus\{i\})$$
2. **Interference-Gated Cooperative Weights** (fixed total anchor mass $\sum_{i=1}^V w_i = V$, uniform fallback if $\sum s_i \le 10^{-4}$):
   $$s^{\text{coop}}_i = \max\!\Big(0,\; \tfrac{1}{2}\max(\Delta^{\text{solo}}_i, 0) + \tfrac{1}{2}\Delta^{\text{rem}}_i\Big)\cdot \mathbb{I}(\Delta^{\text{rem}}_i \ge -\tau_{\text{harm}}), \qquad w_i = V \cdot \frac{s^{\text{coop}}_i}{\sum_j s^{\text{coop}}_j}$$
3. **Weighted MARS Advantage Normalization** (updates BOTH weighted mean $\mu(w)$ and weighted std $\sigma(w)$):
   $$\mu(w) = \frac{\sum_{g=1}^G R^{\text{multi}}_g + \sum_{i=1}^V w_i R^{\text{mono}}_i}{G + V}, \quad \sigma(w) = \sqrt{\frac{\sum_{g=1}^G (R^{\text{multi}}_g - \mu(w))^2 + \sum_{i=1}^V w_i (R^{\text{mono}}_i - \mu(w))^2}{G + V - 1}}$$

## Commands (Not Executed — Ready After Review)

```bash
# Phase 1: Zero-training 16-subset probe (~15-20 min on 1x H20)
/tmp/mp_env/bin/python /data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/scripts/probe_v4_16subsets.py \
  --model_path /data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/runs_ema/cot_sft/hf_model \
  --out_dir /data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/runs_v4/probe_16subsets

# Phase 2: Equal-budget 4-way controlled short RL duel (only after Phase 1 gate passes)
/tmp/mp_env/bin/python /data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/scripts/run_v4_phase2_duel.py \
  --dataset ocrvqa_wellposed_v4 --num_image 4 --winner_mode v4_coop_mars --steps 24 --seed 42
```
