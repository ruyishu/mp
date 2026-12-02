# Copyright 2026 Coop-MARS (v4.1 — Post-Audit Hardened) Authors.
"""
Core mathematical module for v4 Weighted Mono-Anchored RL (Solo + Removal Contribution Weighted MARS).

Post-Audit Hardened Guarantees:
  1. Separate observables:
       delta_solo[i] = u({i}) - u(empty)
       delta_rem[i]  = u(V)   - u(V \ {i})
  2. Exact total anchor budget conservation:
       sum_{i=1}^V w_i == W_tot (default W_tot = V; configurable via `anchor_budget` for equal-mass
       cross-slot comparisons), updating BOTH weighted mean mu(w) and weighted std sigma(w).
  3. Matched shuffled controls for BOTH Solo (`v4_solo_mars_shuffled`) and Coop (`v4_coop_mars_shuffled`).
  4. Strict permutation invariance across all V! permutations (< 1e-12).
  5. Hard error on missing UID / missing weights in `compute_coop_mars_batch_advantage` (ZERO silent
     fallback to vanilla GRPO).
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any

import numpy as np
import torch


V4_ALL_MODES = (
    "v4_mars_uniform",
    "v4_solo_mars",
    "v4_solo_mars_shuffled",
    "v4_coop_mars",
    "v4_coop_mars_shuffled",
    "v4_exact_shapley_mars",
)


def compute_exact_shapley(subset_utilities: dict[int, float], num_views: int) -> list[float]:
    """Compute exact Shapley values from all 2^V subset utilities."""
    V = int(num_views)
    assert V >= 1, f"num_views must be >= 1, got {V}"
    n_subsets = 1 << V
    for mask in range(n_subsets):
        if mask not in subset_utilities:
            raise KeyError(f"Missing subset bitmask {mask} (expected all {n_subsets} subsets for V={V})")

    fact = [math.factorial(k) for k in range(V + 1)]
    denom = float(fact[V])
    phi = [0.0] * V

    for i in range(V):
        bit_i = 1 << i
        acc = 0.0
        for s_mask in range(n_subsets):
            if s_mask & bit_i:
                continue
            s_size = s_mask.bit_count()
            coeff = (fact[s_size] * fact[V - s_size - 1]) / denom
            marginal = float(subset_utilities[s_mask | bit_i]) - float(subset_utilities[s_mask])
            acc += coeff * marginal
        phi[i] = float(acc)
    return phi


def compute_solo_and_removal(
    subset_utilities: dict[int, float],
    num_views: int,
) -> tuple[list[float], list[float]]:
    """Extract separate per-view signals delta_solo[i] and delta_rem[i]."""
    V = int(num_views)
    full_mask = (1 << V) - 1
    if 0 not in subset_utilities or full_mask not in subset_utilities:
        raise KeyError(f"subset_utilities missing empty(0) or full({full_mask})")
    u_empty = float(subset_utilities[0])
    u_full = float(subset_utilities[full_mask])

    delta_solo: list[float] = []
    delta_rem: list[float] = []
    for i in range(V):
        bit_i = 1 << i
        if bit_i not in subset_utilities or (full_mask ^ bit_i) not in subset_utilities:
            raise KeyError(f"subset_utilities missing singleton({bit_i}) or LOO({full_mask ^ bit_i})")
        u_solo = float(subset_utilities[bit_i])
        u_loo = float(subset_utilities[full_mask ^ bit_i])
        delta_solo.append(u_solo - u_empty)
        delta_rem.append(u_full - u_loo)
    return delta_solo, delta_rem


def _derange_alpha(alpha: list[float], fallback_uniform: bool, shuffle_seed: int | None) -> list[float]:
    V = len(alpha)
    if V <= 1:
        return list(alpha)
    rng = random.Random(shuffle_seed)
    perm = list(range(V))
    if not fallback_uniform:
        for _ in range(24):
            rng.shuffle(perm)
            if any(abs(alpha[perm[idx]] - alpha[idx]) > 1e-9 for idx in range(V)):
                return [alpha[p] for p in perm]
        # Deterministic circular shift fallback when non-uniform
        perm = perm[1:] + perm[:1]
        return [alpha[p] for p in perm]
    rng.shuffle(perm)
    return [alpha[p] for p in perm]


def compute_anchor_weights(
    delta_solo: list[float],
    delta_rem: list[float],
    mode: str = "v4_coop_mars",
    tau_harm: float | None = None,
    solo_mix: float = 0.5,
    min_signal: float = 0.02,
    exact_shapley: list[float] | None = None,
    shuffle_seed: int | None = None,
    anchor_budget: float | None = None,
) -> dict[str, Any]:
    """
    Map per-view observables to non-negative anchor weights w_i summing strictly to `W_tot`
    (default `W_tot = V`, or explicit `anchor_budget`).

    `v4_coop_mars` uses parameter-free two-endpoint SoftAvg:
        s_i = max(0.0, 0.5 * max(delta_solo_i, 0.0) + 0.5 * delta_rem_i)
    with numerical noise floor `min_signal = 0.02` (falls back to uniform [1, ..., 1] when total
    positive attribution across all views is below 2% BF16 jitter).
    """
    _ = tau_harm  # Deprecated hard cliff removed; kept in signature only for backward compatibility.
    V = len(delta_solo)
    assert len(delta_rem) == V and V >= 1
    W_tot = float(V) if anchor_budget is None else float(anchor_budget)
    assert W_tot > 0.0, f"anchor_budget must be > 0, got {W_tot}"

    canonical = mode.strip().lower()
    if canonical in ("mars_uniform", "v4_mars_uniform", "uniform"):
        raw_scores = [1.0] * V
        alpha = [1.0 / V] * V
        fallback_uniform = False
    elif canonical in ("solo_mars", "v4_solo_mars", "solo_mars_shuffled", "v4_solo_mars_shuffled"):
        raw_scores = [max(0.0, float(ds)) for ds in delta_solo]
        tot = float(sum(raw_scores))
        if tot <= min_signal:
            alpha = [1.0 / V] * V
            fallback_uniform = True
        else:
            alpha = [s / tot for s in raw_scores]
            fallback_uniform = False
        if canonical in ("solo_mars_shuffled", "v4_solo_mars_shuffled"):
            alpha = _derange_alpha(alpha, fallback_uniform, shuffle_seed)
    elif canonical in ("coop_mars", "v4_coop_mars", "coop_mars_shuffled", "v4_coop_mars_shuffled"):
        raw_scores = []
        for ds, dr in zip(delta_solo, delta_rem):
            ds_pos = max(0.0, float(ds))
            dr_val = float(dr)
            s_i = max(0.0, float(solo_mix) * ds_pos + (1.0 - float(solo_mix)) * dr_val)
            raw_scores.append(s_i)
        tot = float(sum(raw_scores))
        if tot <= min_signal:
            alpha = [1.0 / V] * V
            fallback_uniform = True
        else:
            alpha = [s / tot for s in raw_scores]
            fallback_uniform = False
        if canonical in ("coop_mars_shuffled", "v4_coop_mars_shuffled"):
            alpha = _derange_alpha(alpha, fallback_uniform, shuffle_seed)
    elif canonical in ("exact_shapley_mars", "v4_exact_shapley_mars"):
        assert exact_shapley is not None and len(exact_shapley) == V
        raw_scores = [max(0.0, float(p)) for p in exact_shapley]
        tot = float(sum(raw_scores))
        if tot <= min_signal:
            alpha = [1.0 / V] * V
            fallback_uniform = True
        else:
            alpha = [s / tot for s in raw_scores]
            fallback_uniform = False
    else:
        raise ValueError(f"Unknown v4 anchor weight mode: {mode!r}")

    weights = [W_tot * float(a) for a in alpha]
    w_ent = -sum(a * math.log(max(a, 1e-12)) for a in alpha if a > 0.0)
    return {
        "mode": canonical,
        "alpha": alpha,
        "weights": weights,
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
    """Exact weighted MARS advantage normalization updating BOTH weighted mean and weighted std."""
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

    if norm_adv_by_std:
        adv = (m_arr - mu) / (sd + float(epsilon))
    else:
        adv = m_arr - mu

    return {
        "advantages": adv.astype(np.float64).tolist(),
        "mu": float(mu),
        "sigma": float(sd),
        "anchor_mean": float(np.sum(w_arr * r_arr) / w_sum),
        "weight_sum": float(w_sum),
    }


def compute_coop_mars_batch_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    mono_info: dict[Any, dict[str, Any]],
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Drop-in verl batch advantage function for all v4_* modes.
    HARD FAIL on missing UID or unpopulated weights — NEVER silently falls back to vanilla GRPO.
    """
    if not isinstance(mono_info, dict):
        raise RuntimeError(f"v4 batch advantage requires dict mono_info, got {type(mono_info)}")

    scores = token_level_rewards.sum(dim=-1)
    device = scores.device
    bsz = scores.shape[0]

    id2indices: dict[Any, list[int]] = defaultdict(list)
    id2scores: dict[Any, list[torch.Tensor]] = defaultdict(list)
    for i in range(bsz):
        uid = index[i]
        id2indices[uid].append(i)
        id2scores[uid].append(scores[i])

    adv_scalar = torch.zeros(bsz, dtype=scores.dtype, device=device)

    for uid, idxs in id2indices.items():
        if uid not in mono_info:
            raise KeyError(f"[v4 Coop-MARS] UID {uid!r} missing from mono_info (total keys={len(mono_info)})!")
        info = mono_info[uid]
        if not isinstance(info, dict) or info.get("mono_scores") is None or info.get("weights") is None:
            raise RuntimeError(f"[v4 Coop-MARS] Incomplete anchor info for UID {uid!r}: {info}")
        multi_t = torch.stack(id2scores[uid]).to(device).reshape(-1)
        res = compute_weighted_mars_advantage(
            multi_rewards=multi_t,
            mono_rewards=info["mono_scores"],
            weights=info["weights"],
            epsilon=epsilon,
            norm_adv_by_std=norm_adv_by_std_in_grpo,
        )
        for local_k, global_i in enumerate(idxs):
            adv_scalar[global_i] = torch.tensor(res["advantages"][local_k], dtype=scores.dtype, device=device)

    advantages = adv_scalar.unsqueeze(-1) * response_mask
    return advantages, advantages
