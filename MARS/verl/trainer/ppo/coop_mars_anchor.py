# Copyright 2026 Coop-MARS (v4.3 Main-Line Hardened) Authors.
r"""
Cooperative Mono-Anchored Advantage Normalization — v4.3 Max-Normalized Bounded Anchor (`w_i <= 1`).

Core v4.3 Algorithmic Upgrade (Single Principled Change over v4.2):
  1. Retains zero-hyperparameter two-endpoint SoftAvg raw score:
       s_i = max(0, 0.5 * max(delta_solo_i, 0) + 0.5 * delta_rem_i)
     (or `s_i = max(0, delta_solo_i)` for `v43_solo_mars`) and `min_signal = 0.02` uniform fallback.
  2. Replaces fixed budget `W = V` (`w_i = V * alpha_i`, which doubled 2 valid views to `[2, 2, 0, 0]`)
     with max-normalized bounded anchor weights:
       w_i = s_i / max_j(s_j)   in [0, 1]
     Properties:
       - Zero new hyperparameters, zero extra forwards.
       - Preserves exact relative ratios `w_i / w_k = s_i / s_k`.
       - Caps every view at <= 1 real mono anchor vote (`[1, 1, 0, 0]` for 2 equally strong views;
         `[1, 1, 1, 1]` for 4 equally strong views; adding zero-signal black views does NOT inflate
         existing valid anchors!).
       - Does NOT apply group zero-mean recentering (which would algebraically cancel MARS's
         mono-vs-multi baseline signal `bar_R_m - bar_R_a`).
  3. Includes diagnostic modes required for clean causal attribution:
       - `v43_coop_mars`              : w_i = s_i / max_j(s_j)  (Primary v4.3 method)
       - `v43_solo_mars`              : w_i = s_solo_i / max_j(s_solo_j)
       - `v43_budget_matched_uniform` : w_i = B / V where B = sum_j w_coop_j (isolates view assignment vs budget B)
       - `v43_mono_reward_gate`       : w_i = 1 if R^mono_i >= 1.0 else 0 (free baseline without subset forwards)
       - `v4_mars_uniform`            : w_i = 1.0 for all views (matched neutral-slot uniform control)
"""
from __future__ import annotations

import itertools
import math
import random
from typing import Any

import numpy as np
import torch


def compute_exact_shapley(subset_utilities: dict[int, float], num_views: int) -> list[float]:
    """Exact Shapley value phi_i over all 2^V subset bitmasks."""
    V = int(num_views)
    assert V >= 1
    fact = [math.factorial(k) for k in range(V + 1)]
    denom = float(fact[V])
    phis: list[float] = []
    for i in range(V):
        bit_i = 1 << i
        acc = 0.0
        others = [j for j in range(V) if j != i]
        for r in range(len(others) + 1):
            coeff = float(fact[r] * fact[V - r - 1]) / denom
            for comb in itertools.combinations(others, r):
                mask_s = 0
                for j in comb:
                    mask_s |= 1 << j
                acc += coeff * (float(subset_utilities[mask_s | bit_i]) - float(subset_utilities[mask_s]))
        phis.append(acc)
    return phis


def compute_solo_and_removal(
    subset_utilities: dict[int, float],
    num_views: int,
) -> tuple[list[float], list[float]]:
    """Compute standalone gain `delta_solo` and leave-one-out drop `delta_rem`."""
    V = int(num_views)
    full_mask = (1 << V) - 1
    u_empty = float(subset_utilities[0])
    u_full = float(subset_utilities[full_mask])
    delta_solo, delta_rem = [], []
    for i in range(V):
        bit_i = 1 << i
        delta_solo.append(float(subset_utilities[bit_i]) - u_empty)
        delta_rem.append(u_full - float(subset_utilities[full_mask ^ bit_i]))
    return delta_solo, delta_rem


def _derange_weights(weights: list[float], fallback_uniform: bool, shuffle_seed: int | None) -> list[float]:
    V = len(weights)
    if V <= 1:
        return list(weights)
    rng = random.Random(shuffle_seed)
    perm = list(range(V))
    if not fallback_uniform and any(abs(w - weights[0]) > 1e-9 for w in weights):
        for _ in range(24):
            rng.shuffle(perm)
            if any(abs(weights[perm[idx]] - weights[idx]) > 1e-9 for idx in range(V)):
                return [weights[p] for p in perm]
        perm = perm[1:] + perm[:1]
        return [weights[p] for p in perm]
    rng.shuffle(perm)
    return [weights[p] for p in perm]


def _coop_raw_scores(delta_solo: list[float], delta_rem: list[float], solo_mix: float = 0.5) -> list[float]:
    return [
        max(0.0, float(solo_mix) * max(0.0, float(ds)) + (1.0 - float(solo_mix)) * float(dr))
        for ds, dr in zip(delta_solo, delta_rem)
    ]


def compute_anchor_weights(
    delta_solo: list[float],
    delta_rem: list[float],
    mode: str = "v43_coop_mars",
    solo_mix: float = 0.5,
    min_signal: float = 0.02,
    mono_rewards: list[float] | None = None,
    exact_shapley: list[float] | None = None,
    shuffle_seed: int | None = None,
    anchor_budget: float | None = None,
) -> dict[str, Any]:
    """
    Compute per-view anchor weights `w_i`.

     Modes:
      - `v43_coop_mars` / `v43_coop_mars_shuffled`:
          Bounded max-normalized `w_i = s_i / max_j(s_j) in [0, 1]` (or `[1]*V` on low signal `sum(s) <= 0.02`).
      - `v43_solo_mars` / `v43_solo_mars_shuffled`:
          Bounded max-normalized `w_i = s_solo_i / max_j(s_solo_j) in [0, 1]`.
      - `v43_budget_matched_uniform`:
          Computes `B = sum_i w_coop_i` under `v43_coop_mars` and sets equal weights `w_i = B / V`.
      - `v43_mono_reward_gate`:
          Free baseline using existing `mono_rewards`: `w_i = 1.0` if `mono_rewards[i] >= 1.0` else `0.0`
          (falls back to `[1.0]*V` if all mono rewards < 1.0).
      - `v43_exact_shapley`:
          Bounded max-normalized `w_i = max(0, phi_i) / max_j max(0, phi_j) in [0, 1]`.
      - Legacy v4.2 `v4_coop_mars` / `v4_solo_mars` / `v4_mars_uniform`:
          Fixed total budget `sum(w) = V` (`w_i = V * alpha_i`) preserved for historical replay comparison.
    """
    V = len(delta_solo)
    assert len(delta_rem) == V and V >= 1
    canonical = mode.strip().lower()

    if canonical in ("mars_uniform", "v4_mars_uniform", "uniform"):
        raw_scores = [1.0] * V
        weights = [1.0] * V if anchor_budget is None else [float(anchor_budget) / V] * V
        fallback_uniform = False

    elif canonical in ("v43_coop_mars", "v43_coop_mars_shuffled"):
        raw_scores = _coop_raw_scores(delta_solo, delta_rem, solo_mix=solo_mix)
        tot = float(sum(raw_scores))
        s_max = float(max(raw_scores))
        if tot <= min_signal or s_max <= 1e-12:
            weights = [1.0] * V
            fallback_uniform = True
        else:
            weights = [float(s) / s_max for s in raw_scores]
            fallback_uniform = False
        if canonical == "v43_coop_mars_shuffled":
            weights = _derange_weights(weights, fallback_uniform, shuffle_seed)

    elif canonical in ("v43_solo_mars", "v43_solo_mars_shuffled"):
        raw_scores = [max(0.0, float(ds)) for ds in delta_solo]
        tot = float(sum(raw_scores))
        s_max = float(max(raw_scores))
        if tot <= min_signal or s_max <= 1e-12:
            weights = [1.0] * V
            fallback_uniform = True
        else:
            weights = [float(s) / s_max for s in raw_scores]
            fallback_uniform = False
        if canonical == "v43_solo_mars_shuffled":
            weights = _derange_weights(weights, fallback_uniform, shuffle_seed)

    elif canonical == "v43_budget_matched_uniform":
        raw_scores = _coop_raw_scores(delta_solo, delta_rem, solo_mix=solo_mix)
        tot = float(sum(raw_scores))
        s_max = float(max(raw_scores))
        if tot <= min_signal or s_max <= 1e-12:
            weights = [1.0] * V
            fallback_uniform = True
        else:
            b_eff = sum(float(s) / s_max for s in raw_scores)
            weights = [b_eff / float(V)] * V
            fallback_uniform = False

    elif canonical == "v43_mono_reward_gate":
        if mono_rewards is None or len(mono_rewards) != V:
            raise ValueError(f"v43_mono_reward_gate requires mono_rewards of length {V}")
        raw_scores = [1.0 if float(r) >= 1.0 else 0.0 for r in mono_rewards]
        if sum(raw_scores) <= 0.0:
            weights = [1.0] * V
            fallback_uniform = True
        else:
            weights = list(raw_scores)
            fallback_uniform = False

    elif canonical == "v43_exact_shapley":
        assert exact_shapley is not None and len(exact_shapley) == V
        raw_scores = [max(0.0, float(p)) for p in exact_shapley]
        tot = float(sum(raw_scores))
        s_max = float(max(raw_scores))
        if tot <= min_signal or s_max <= 1e-12:
            weights = [1.0] * V
            fallback_uniform = True
        else:
            weights = [float(s) / s_max for s in raw_scores]
            fallback_uniform = False

    elif canonical in ("v4_coop_mars", "v4_coop_mars_shuffled", "v4_solo_mars", "v4_solo_mars_shuffled", "v4_exact_shapley_mars"):
        # Legacy v4.2 fixed-budget W_tot = V modes kept strictly for backward-compatible CPU replay
        W_tot = float(V) if anchor_budget is None else float(anchor_budget)
        if "solo" in canonical:
            raw_scores = [max(0.0, float(ds)) for ds in delta_solo]
        elif "exact" in canonical:
            assert exact_shapley is not None and len(exact_shapley) == V
            raw_scores = [max(0.0, float(p)) for p in exact_shapley]
        else:
            raw_scores = _coop_raw_scores(delta_solo, delta_rem, solo_mix=solo_mix)
        tot = float(sum(raw_scores))
        if tot <= min_signal:
            weights = [W_tot / float(V)] * V
            fallback_uniform = True
        else:
            weights = [W_tot * float(s) / tot for s in raw_scores]
            fallback_uniform = False
        if canonical.endswith("_shuffled"):
            weights = _derange_weights(weights, fallback_uniform, shuffle_seed)

    else:
        raise ValueError(f"Unknown anchor weight mode: {mode!r}")

    w_sum = float(sum(weights))
    alpha = [float(w) / w_sum for w in weights] if w_sum > 0.0 else [1.0 / V] * V
    w_ent = -sum(a * math.log(max(a, 1e-12)) for a in alpha if a > 0.0)
    return {
        "mode": canonical,
        "alpha": alpha,
        "weights": weights,
        "effective_budget": w_sum,
        "raw_scores": raw_scores,
        "delta_solo": [float(x) for x in delta_solo],
        "delta_rem": [float(x) for x in delta_rem],
        "fallback_uniform": bool(fallback_uniform),
        "weight_entropy": float(w_ent),
        "neg_rem_count": int(sum(1 for x in delta_rem if float(x) < -0.02)),
    }


def compute_weighted_mars_advantage(
    multi_rewards: list[float] | np.ndarray | torch.Tensor,
    mono_rewards: list[float] | np.ndarray | torch.Tensor,
    weights: list[float] | np.ndarray | torch.Tensor,
    epsilon: float = 1e-6,
    norm_adv_by_std: bool = True,
) -> dict[str, Any]:
    """
    Weighted MARS advantage normalization with exact sample variance denominator `(G + B - 1)`:
      B      = sum_{i=1}^V w_i
      mu_w   = (sum_{g=1}^G R^multi_g + sum_{i=1}^V w_i R^mono_i) / (G + B)
      var_w  = (sum_{g=1}^G (R^multi_g - mu_w)^2 + sum_{i=1}^V w_i (R^mono_i - mu_w)^2) / max(1, G + B - 1)
      A_g    = (R^multi_g - mu_w) / (sqrt(var_w) + epsilon)
    """
    m_arr = np.asarray(
        multi_rewards.detach().cpu().numpy() if torch.is_tensor(multi_rewards) else multi_rewards,
        dtype=np.float64,
    ).reshape(-1)
    r_arr = np.asarray(
        mono_rewards.detach().cpu().numpy() if torch.is_tensor(mono_rewards) else mono_rewards,
        dtype=np.float64,
    ).reshape(-1)
    w_arr = np.asarray(
        weights.detach().cpu().numpy() if torch.is_tensor(weights) else weights,
        dtype=np.float64,
    ).reshape(-1)

    G = int(m_arr.size)
    V = int(r_arr.size)
    if w_arr.size != V or G < 1 or V < 1:
        raise ValueError(f"Invalid shapes in compute_weighted_mars_advantage: G={G}, V={V}, len(w)={w_arr.size}")
    if np.any(np.isnan(w_arr)) or np.any(w_arr < -1e-9):
        raise ValueError(f"Invalid anchor weights: {w_arr.tolist()}")

    w_sum = float(np.sum(w_arr))
    if w_sum <= 0.0:
        raise ValueError(f"Anchor weight sum must be > 0, got {w_sum}")
    denom = float(G) + w_sum

    mu = float((np.sum(m_arr) + np.sum(w_arr * r_arr)) / denom)
    var_denom = max(1.0, denom - 1.0)
    var = float((np.sum((m_arr - mu) ** 2) + np.sum(w_arr * ((r_arr - mu) ** 2))) / var_denom)
    sd = math.sqrt(max(var, 0.0))

    adv = (m_arr - mu) / (sd + float(epsilon)) if norm_adv_by_std else (m_arr - mu)

    # Also check pure-chaining / flat-mono invariance vs uniform [1]*V for telemetry!
    unif_denom = float(G + V)
    unif_mu = float((np.sum(m_arr) + np.sum(r_arr)) / unif_denom)
    unif_var = float((np.sum((m_arr - unif_mu) ** 2) + np.sum((r_arr - unif_mu) ** 2)) / max(1.0, unif_denom - 1.0))
    unif_sd = math.sqrt(max(unif_var, 0.0))
    unif_adv = (m_arr - unif_mu) / (unif_sd + float(epsilon)) if norm_adv_by_std else (m_arr - unif_mu)

    w_changed = bool(np.max(np.abs(w_arr - 1.0)) > 0.10)
    adv_unchanged = bool(np.max(np.abs(adv - unif_adv)) < 1e-4)

    return {
        "advantages": adv.astype(np.float64).tolist(),
        "mu": float(mu),
        "sigma": float(sd),
        "anchor_mean": float(np.sum(w_arr * r_arr) / w_sum),
        "multi_mean": float(np.mean(m_arr)),
        "adv_multi_mean": float(np.mean(adv)),
        "weight_sum": float(w_sum),
        "weight_changed_but_adv_unchanged": bool(w_changed and adv_unchanged),
    }


def compute_coop_mars_batch_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    mono_info: dict[Any, dict[str, Any]],
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in verl batch advantage function supporting all `v4_*` and `v43_*` modes."""
    if not isinstance(mono_info, dict):
        raise ValueError(f"compute_coop_mars_batch_advantage requires dict mono_info, got {type(mono_info)}")

    scores = token_level_rewards.sum(dim=-1)
    device = scores.device
    bsz = scores.shape[0]
    if len(index) != bsz:
        raise ValueError(f"index length ({len(index)}) != batch size ({bsz})")

    uid_to_rows: dict[Any, list[int]] = {}
    for row_idx in range(bsz):
        uid_to_rows.setdefault(index[row_idx], []).append(row_idx)

    seq_adv = torch.zeros(bsz, dtype=torch.float32, device=device)
    for uid, rows in uid_to_rows.items():
        if uid not in mono_info:
            raise KeyError(f"[Coop-MARS v4.3] Batch UID {uid!r} missing from mono_info!")
        entry = mono_info[uid]
        if not isinstance(entry, dict) or entry.get("mono_scores") is None or entry.get("weights") is None:
            raise RuntimeError(f"[Coop-MARS v4.3] Missing mono_scores or weights for UID {uid!r}: {entry}")
        res = compute_weighted_mars_advantage(
            multi_rewards=scores[rows],
            mono_rewards=entry["mono_scores"],
            weights=entry["weights"],
            epsilon=epsilon,
            norm_adv_by_std=norm_adv_by_std_in_grpo,
        )
        for local_i, r_idx in enumerate(rows):
            seq_adv[r_idx] = float(res["advantages"][local_i])

    advantages = seq_adv.unsqueeze(-1) * response_mask
    return advantages, advantages
