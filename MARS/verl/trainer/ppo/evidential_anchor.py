# Copyright 2026 MVC-RL Authors.
"""
Unified Mono-Source Advantage Normalization & Co-Training Module (v4: MVC-CoRL).
Modes:
  - 'none'       : Vanilla GRPO / DAPO (w_v = 0)
  - 'mean'       : MARS equal-weight arithmetic mean (w_v = 1)
  - 'max'        : Hard max mono-source anchor
  - 'asterism'   : Max mono-source anchor + trajectory log-prob ratio reweighting
  - 'evidential' : Legacy v2 symmetric Subjective Logic
  - 'mvc'        : v3 MVC-Anchor Only (Incomplete-View Mask x Intra-View Cluster Compactness)
  - 'mvc_nocal'  : v3 ablation without chance floor subtraction
  - 'mvc_corl'   : v4 Full MVC-CoRL: MVC-Anchor + High-Compactness Co-Training Guidance
                   + Multi-View Distractor-Trap Suppression & Cross-View Synergy Bonus.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from verl.utils.reward_score.vqa import extract_answer_content, match_vqa_answer


def _extract_bboxes_simple(text: str) -> list[list[float]]:
    if not text:
        return []
    ans = extract_answer_content(text)
    sub = ans if ans is not None else text
    m_js = re.search(r"```json\s*([\s\S]*?)\s*```", sub)
    if m_js:
        sub = m_js.group(1).strip()
    matches = re.findall(
        r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]",
        sub,
    )
    return [[float(v) for v in m] for m in matches]


def _bbox_set_iou(boxes1: list[list[float]], boxes2: list[list[float]]) -> float:
    if not boxes1 and not boxes2:
        return 1.0
    if not boxes1 or not boxes2:
        return 0.0
    from scipy.optimize import linear_sum_assignment

    mat = np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    for i, b1 in enumerate(boxes1):
        for j, b2 in enumerate(boxes2):
            xl, yt = max(b1[0], b2[0]), max(b1[1], b2[1])
            xr, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
            if xr > xl and yb > yt:
                inter = (xr - xl) * (yb - yt)
                a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
                a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
                u = a1 + a2 - inter
                mat[i, j] = inter / u if u > 0 else 0.0
    r_ind, c_ind = linear_sum_assignment(-mat)
    return float(mat[r_ind, c_ind].sum()) / float(max(len(boxes1), len(boxes2)))


def compute_unsupervised_consistency(texts: list[str], is_grounding: bool = False) -> float:
    """Intra-view pairwise semantic affinity across m mono-view rollouts in [0, 1]."""
    m = len(texts)
    if m <= 1:
        return 1.0
    pairs, agree_sum = 0, 0.0
    if is_grounding:
        parsed = [_extract_bboxes_simple(t) for t in texts]
        for i in range(m):
            for j in range(i + 1, m):
                pairs += 1
                if not parsed[i] and not parsed[j]:
                    agree_sum += 0.0
                else:
                    agree_sum += _bbox_set_iou(parsed[i], parsed[j])
    else:
        ans_list = [(extract_answer_content(t) or "").strip() for t in texts]
        for i in range(m):
            for j in range(i + 1, m):
                pairs += 1
                a1, a2 = ans_list[i], ans_list[j]
                if not a1 or not a2:
                    agree_sum += 0.0
                elif a1.lower() == a2.lower() or match_vqa_answer(a1, a2) or match_vqa_answer(a2, a1):
                    agree_sum += 1.0
    return float(agree_sum / max(1, pairs))


_REL_NEG_PHRASES = (
    "not the same",
    "different",
    "neither",
    "none of the above",
    "cannot tell",
    "cannot be determined",
    "can't tell",
    "insufficient",
    "unanswerable",
)


def _parse_prompt_choices(prompt_text: str) -> dict[str, str]:
    if not prompt_text:
        return {}
    out: dict[str, str] = {}
    m_list = re.search(r"Choice\s*list\s*:\s*\[(.*?)\]", prompt_text, flags=re.IGNORECASE | re.DOTALL)
    scope = m_list.group(1) if m_list else prompt_text
    for let, txt in re.findall(r"\b([A-Fa-f])\s*[\.\)\:]\s*([^,\]\n]+)", scope):
        out[let.upper()] = txt.strip().lower()
    return out


def _is_relational_negation_answer(ans_str: str, choice_map: dict[str, str]) -> bool:
    if not ans_str:
        return False
    ac = ans_str.strip().lower().rstrip(".! ")
    if any(p in ac for p in _REL_NEG_PHRASES):
        return True
    m_let = re.match(r"^[\(\[]?([a-fA-F])(?:[\)\]\.\:\s]|$)", ans_str.strip())
    if m_let:
        let = m_let.group(1).upper()
        opt_txt = choice_map.get(let, "")
        if opt_txt and any(p in opt_txt for p in _REL_NEG_PHRASES):
            return True
    return False


def _infer_chance_floor(texts_all: list[list[str]], is_grounding: bool) -> float:
    if is_grounding:
        return 0.02
    ans_samples = []
    for tv in texts_all:
        for t in tv:
            a = (extract_answer_content(t) or "").strip()
            if a:
                ans_samples.append(a)
    if not ans_samples:
        return 0.25
    yn_cnt = sum(1 for a in ans_samples if a.lower().rstrip(".") in ("yes", "no"))
    if yn_cnt >= max(1, int(0.6 * len(ans_samples))):
        return 0.50
    mcq_cnt = sum(1 for a in ans_samples if re.match(r"^[A-Ea-e](\s*[\.\):]|$)", a))
    if mcq_cnt >= max(1, int(0.5 * len(ans_samples))):
        return 0.25
    return 0.05


def build_mvc_view_anchor(
    view_total_scores: list[list[float]],
    view_texts: list[list[str]],
    view_ans_confs: list[list[float]],
    fmt_max: float = 0.5,
    chance_calibrate: bool = True,
    lambda_budget: float = 0.5,
    mode_tag: str = "mvc",
    prompt_text: str = "",
) -> dict[str, Any]:
    """
    Computes MVC view reliability weights w_v, best Co-Training teacher view, and
    blind-view distractor answers (for Distractor-Trap suppression in 'mvc_corl').
    """
    is_grounding = fmt_max > 0.6
    num_views = len(view_total_scores)
    p0 = _infer_chance_floor(view_texts, is_grounding=is_grounding) if chance_calibrate else 0.0

    view_mean_rewards = []
    view_phis = []
    view_records = []
    blind_distractor_answers: list[str] = []

    best_teacher_phi = -1.0
    best_teacher_view = -1
    best_teacher_sample_in_view = -1
    best_teacher_score = -1.0

    choice_map = _parse_prompt_choices(prompt_text)
    entity_view_candidates: list[tuple[int, str, float]] = []

    for v in range(num_views):
        scores_v = view_total_scores[v]
        texts_v = view_texts[v]
        confs_v = view_ans_confs[v]
        m = max(1, len(scores_v))

        ans_extracted = [(extract_answer_content(t) or "").strip() for t in texts_v]
        is_rel_neg = [_is_relational_negation_answer(a, choice_map) for a in ans_extracted]

        # Relational negation ("not the same" / "different") cannot be verified from a single view;
        # zero out false-positive mono accuracy on negation guesses to prevent 180-deg cluster inversion.
        task_accs = [
            0.0 if neg_flag else (float(np.clip(s - fmt_max, 0.0, 1.0)) if s >= fmt_max else 0.0)
            for s, neg_flag in zip(scores_v, is_rel_neg)
        ]
        a_bar = float(sum(task_accs) / m)
        s_bar = float(sum(scores_v) / m)
        # Unbiased expected reward of view v (fixes ceiling bias r_view=1.5 -> pg_loss=+0.42!)
        r_view = s_bar
        view_mean_rewards.append(r_view)

        # Track concrete non-negation entity consensus for complementary relational questions
        if not is_grounding and p0 < 0.45:
            valid_ents = [a.upper().rstrip(".! ") for a, nf in zip(ans_extracted, is_rel_neg) if a and not nf]
            ent_frac = float(len(valid_ents) / m)
            g_all = compute_unsupervised_consistency(texts_v, is_grounding=False) if m > 1 else 1.0
            c_all = float(sum(float(np.clip(c, 0.01, 1.0)) for c in confs_v) / m)
            ct_all = float(np.clip((c_all - p0) / max(1e-4, 1.0 - p0), 0.0, 1.0))
            ent_score = float(ent_frac * g_all * (0.15 + 0.85 * ct_all))
            rep_ent = valid_ents[0] if valid_ents else ""
            entity_view_candidates.append((v, rep_ent, ent_score))
        else:
            entity_view_candidates.append((v, "", 0.0))

        if a_bar <= 0.02:
            o_v = 0.0
            gamma_v = compute_unsupervised_consistency(texts_v, is_grounding=is_grounding) if m > 1 else 0.0
            c_tilde = 0.0
            kappa_v = 0.0
            phi_v = 0.0
            # Record blind/missing view's confident wrong answers ONLY on non-binary tasks (p0 < 0.45)
            # and never include binary yes/no/none tokens so binary label priors stay 100% calibrated.
            if not is_grounding and p0 < 0.45:
                for t_str in texts_v:
                    ans_b = (extract_answer_content(t_str) or "").strip()
                    ans_clean = ans_b.lower().rstrip(".! ")
                    if (
                        ans_b
                        and len(ans_b) <= 64
                        and ans_clean not in ("yes", "no", "none", "true", "false", "unknown")
                        and ans_b not in blind_distractor_answers
                    ):
                        blind_distractor_answers.append(ans_b)
        else:
            o_v = a_bar
            gamma_v = compute_unsupervised_consistency(texts_v, is_grounding=is_grounding) if m > 1 else 1.0
            pos_confs = [float(np.clip(c, 0.01, 1.0)) for c, a in zip(confs_v, task_accs) if a > 0.05]
            c_raw = float(sum(pos_confs) / len(pos_confs)) if pos_confs else float(sum(confs_v) / m)
            c_tilde = float(np.clip((c_raw - p0) / max(1e-4, 1.0 - p0), 0.0, 1.0))
            kappa_v = float(gamma_v * (0.15 + 0.85 * c_tilde)) if chance_calibrate else float(gamma_v * c_raw)
            phi_v = float(np.clip(o_v * kappa_v, 0.0, 1.0))

            # Identify high-compactness Co-Training Teacher sample:
            # - VQA: unanimous m/m cluster (gamma_v >= 0.95), exact match (sc >= fmt_max + 0.75), phi_v >= 0.42
            # - Grounding (LLVIP): tight bbox cluster (gamma_v >= 0.65), IoU >= 0.62 (sc >= fmt_max + 0.62), phi_v >= 0.36
            req_gamma = 0.65 if is_grounding else 0.95
            req_phi = 0.36 if is_grounding else 0.42
            req_sc = (fmt_max + 0.62) if is_grounding else (fmt_max + 0.75)
            if gamma_v >= req_gamma and phi_v >= req_phi and phi_v > best_teacher_phi:
                for mi, (sc_m, tx_m, cf_m) in enumerate(zip(scores_v, texts_v, confs_v)):
                    if sc_m >= req_sc and "<think>" in tx_m and "</think>" in tx_m and "<answer>" in tx_m and "</answer>" in tx_m:
                        best_teacher_phi = phi_v
                        best_teacher_view = v
                        best_teacher_sample_in_view = mi
                        best_teacher_score = sc_m
                        break

        view_phis.append(phi_v)
        view_records.append({
            "v": int(v),
            "a_bar": round(a_bar, 4),
            "gamma": round(float(gamma_v), 4),
            "c_tilde": round(float(c_tilde), 4),
            "phi": round(float(phi_v), 4),
        })

    prod_unrel = 1.0
    for phi_v in view_phis:
        prod_unrel *= (1.0 - phi_v)
    phi_fused = float(np.clip(1.0 - prod_unrel, 0.0, 1.0))
    phi_sum = float(sum(view_phis))
    norm_weights = [phi_v / phi_sum for phi_v in view_phis] if phi_sum > 1e-6 else [0.0 for _ in view_phis]

    for v in range(num_views):
        view_records[v]["norm_w"] = round(norm_weights[v] * phi_fused, 4)

    v_plus_mask = [bool(p >= 0.20) for p in view_phis]
    v_minus_mask = [bool(p <= 0.05) for p in view_phis]

    # Complementary Relational Recovery: when no single view alone solves a relational prompt (phi_sum == 0,
    # e.g., GT = "not the same"), views with high-compactness DISTINCT concrete entity answers form V+,
    # while negation/refusal/inconsistent views form V- (scalar phi_fused remains 0.0 -> unbiased GRPO mean!).
    if not any(v_plus_mask) and entity_view_candidates:
        strong_ents = [(v_i, ent_s, sc_e) for (v_i, ent_s, sc_e) in entity_view_candidates if sc_e >= 0.40 and ent_s]
        weak_ents = [v_i for (v_i, _, sc_e) in entity_view_candidates if sc_e <= 0.12]
        distinct_ents = {ent_s for (_, ent_s, _) in strong_ents}
        if len(distinct_ents) >= 2 and len(weak_ents) >= 1:
            strong_idx_set = {v_i for (v_i, _, _) in strong_ents}
            weak_idx_set = set(weak_ents)
            v_plus_mask = [bool(v_i in strong_idx_set) for v_i in range(num_views)]
            v_minus_mask = [bool(v_i in weak_idx_set) for v_i in range(num_views)]

    contrast_active = bool(any(v_plus_mask) and any(v_minus_mask))

    return {
        "mode": mode_tag,
        "lambda_budget": float(lambda_budget),
        "v_plus_mask": v_plus_mask,
        "v_minus_mask": v_minus_mask,
        "contrast_active": contrast_active,
        "phi_fused": float(phi_fused),
        "norm_weights": norm_weights,
        "view_rewards": view_mean_rewards,
        "fmt_max": float(fmt_max),
        "p0": float(p0),
        "is_grounding": bool(is_grounding),
        "blind_distractors": blind_distractor_answers,
        "teacher_phi": float(best_teacher_phi),
        "teacher_view": int(best_teacher_view),
        "teacher_sample_in_view": int(best_teacher_sample_in_view),
        "teacher_score": float(best_teacher_score),
        "active_views": int(sum(1 for p in view_phis if p > 0.05)),
        "mean_compactness": float(np.mean([r["gamma"] for r in view_records if r["a_bar"] > 0.02])) if any(r["a_bar"] > 0.02 for r in view_records) else 0.0,
        "mean_c_tilde": float(np.mean([r["c_tilde"] for r in view_records if r["a_bar"] > 0.02])) if any(r["a_bar"] > 0.02 for r in view_records) else 0.0,
        "view_records": view_records,
    }


def tmc_combine_two(
    b1_pos: float, b1_neg: float, u1: float,
    b2_pos: float, b2_neg: float, u2: float,
) -> tuple[float, float, float, float]:
    conflict = b1_pos * b2_neg + b1_neg * b2_pos
    denom = max(1e-4, 1.0 - conflict)
    b_pos = (b1_pos * b2_pos + b1_pos * u2 + b2_pos * u1) / denom
    b_neg = (b1_neg * b2_neg + b1_neg * u2 + b2_neg * u1) / denom
    u = (u1 * u2) / denom
    tot = b_pos + b_neg + u
    return b_pos / tot, b_neg / tot, u / tot, float(conflict)


def build_evidential_view_anchor(
    view_total_scores: list[list[float]],
    view_texts: list[list[str]],
    view_seq_confs: list[list[float]],
    fmt_max: float = 0.5,
    prior_weight: float = 2.0,
) -> dict[str, Any]:
    is_grounding = fmt_max > 0.6
    num_views = len(view_total_scores)
    opinions = []
    best_view_idx = 0
    best_view_b_pos = -1.0

    for v in range(num_views):
        scores_v = view_total_scores[v]
        texts_v = view_texts[v]
        confs_v = view_seq_confs[v]
        gamma_v = compute_unsupervised_consistency(texts_v, is_grounding=is_grounding)
        e_pos, e_neg = 0.0, 0.0
        for s_tot, conf in zip(scores_v, confs_v):
            s_task = float(np.clip(s_tot - fmt_max, 0.0, 1.0)) if s_tot >= fmt_max else float(np.clip(s_tot * 0.5, 0.0, 0.4))
            c_cal = float(np.clip(conf, 0.2, 1.0))
            w_sample = (0.15 + 0.85 * (gamma_v ** 1.5)) * c_cal
            e_pos += w_sample * s_task
            e_neg += w_sample * (1.0 - s_task)

        S_v = e_pos + e_neg + prior_weight
        b_pos = e_pos / S_v
        b_neg = e_neg / S_v
        u_v = prior_weight / S_v
        opinions.append((b_pos, b_neg, u_v, gamma_v))
        if b_pos > best_view_b_pos:
            best_view_b_pos = b_pos
            best_view_idx = v

    fb_pos, fb_neg, fu = opinions[0][0], opinions[0][1], opinions[0][2]
    max_conflict = 0.0
    for v in range(1, num_views):
        fb_pos, fb_neg, fu, conf_step = tmc_combine_two(
            fb_pos, fb_neg, fu,
            opinions[v][0], opinions[v][1], opinions[v][2],
        )
        max_conflict = max(max_conflict, conf_step)

    p_correct = fb_pos + 0.5 * fu
    r_anchor = fmt_max + p_correct
    return {
        "mode": "evidential",
        "b_pos": float(fb_pos),
        "b_neg": float(fb_neg),
        "u_fused": float(fu),
        "conflict": float(max_conflict),
        "p_correct": float(p_correct),
        "r_anchor": float(r_anchor),
        "fmt_max": float(fmt_max),
        "best_view_idx": int(best_view_idx),
        "best_view_b_pos": float(best_view_b_pos),
        "view_opinions": opinions,
    }


def compute_anchored_grpo_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    mono_info: Any = None,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    multi_seq_logprobs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # V43_COOP_MARS_DISPATCH: isolated routing for all v4_* and v43_* modes
    if isinstance(mono_info, dict):
        _sample_vals = [
            v for k, v in mono_info.items()
            if isinstance(v, dict) and str(v.get("mode", "")).startswith(("v4_", "v43_"))
        ]
        if _sample_vals:
            from verl.trainer.ppo.coop_mars_anchor import compute_coop_mars_batch_advantage

            return compute_coop_mars_batch_advantage(
                token_level_rewards=token_level_rewards,
                response_mask=response_mask,
                index=index,
                mono_info=mono_info,
                epsilon=epsilon,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            )

    scores = token_level_rewards.sum(dim=-1)
    device = scores.device
    bsz = scores.shape[0]

    id2indices = defaultdict(list)
    id2scores = defaultdict(list)
    for i in range(bsz):
        uid = index[i]
        id2indices[uid].append(i)
        id2scores[uid].append(scores[i])

    legacy_num_mono = 0
    legacy_mono_dev = None
    multi_decoded = None
    if isinstance(mono_info, dict):
        if "_multi_seq_lp" in mono_info and multi_seq_logprobs is None:
            multi_seq_logprobs = mono_info["_multi_seq_lp"]
        if "_multi_decoded" in mono_info:
            multi_decoded = mono_info["_multi_decoded"]
    if mono_info is not None and isinstance(mono_info, torch.Tensor):
        legacy_num_mono = max(1, mono_info.shape[0] // max(1, len(id2scores)))
        legacy_mono_dev = mono_info.to(device)

    adv_scalar = torch.zeros(bsz, dtype=scores.dtype, device=device)

    for sub_idx, (uid, idxs) in enumerate(id2indices.items()):
        multi_t = torch.stack(id2scores[uid]).to(device).reshape(-1)
        G = multi_t.numel()
        info = mono_info.get(uid, None) if isinstance(mono_info, dict) else None

        if G == 1 and info is None:
            continue

        if mono_info is None or (info is None and legacy_mono_dev is None):
            mu = torch.mean(multi_t)
            sd = torch.std(multi_t) if G > 1 else torch.tensor(1.0, device=device)
            for i in idxs:
                adv_scalar[i] = (scores[i] - mu) / (sd + epsilon) if norm_adv_by_std_in_grpo else (scores[i] - mu)
            continue

        if legacy_mono_dev is not None:
            mono_t = legacy_mono_dev[sub_idx * legacy_num_mono : (sub_idx + 1) * legacy_num_mono].reshape(-1)
            all_t = torch.cat([multi_t, mono_t], dim=0)
            mu, sd = torch.mean(all_t), torch.std(all_t)
            for i in idxs:
                adv_scalar[i] = (scores[i] - mu) / (sd + epsilon) if norm_adv_by_std_in_grpo else (scores[i] - mu)
            continue

        if isinstance(info, torch.Tensor):
            all_t = torch.cat([multi_t, info.to(device).reshape(-1)], dim=0)
            mu, sd = torch.mean(all_t), torch.std(all_t)
            for i in idxs:
                adv_scalar[i] = (scores[i] - mu) / (sd + epsilon) if norm_adv_by_std_in_grpo else (scores[i] - mu)
            continue

        mode = info.get("mode", "mean")
        if mode == "mean":
            mono_t = info["scores"].to(device).reshape(-1)
            all_t = torch.cat([multi_t, mono_t], dim=0)
            mu, sd = torch.mean(all_t), torch.std(all_t)
            for i in idxs:
                adv_scalar[i] = (scores[i] - mu) / (sd + epsilon)

        elif mode == "max":
            mono_t = info["scores"].to(device).reshape(-1)
            max_val = torch.max(mono_t).repeat(mono_t.numel())
            all_t = torch.cat([multi_t, max_val], dim=0)
            mu, sd = torch.mean(all_t), torch.std(all_t)
            for i in idxs:
                adv_scalar[i] = (scores[i] - mu) / (sd + epsilon)

        elif mode == "asterism":
            mono_t = info["scores"].to(device).reshape(-1)
            best_idx = int(torch.argmax(mono_t).item())
            max_val = mono_t[best_idx].repeat(mono_t.numel())
            all_t = torch.cat([multi_t, max_val], dim=0)
            mu, sd = torch.mean(all_t), torch.std(all_t)
            best_lp = float(info.get("best_logprob", -0.2))
            for i in idxs:
                raw_a = (scores[i] - mu) / (sd + epsilon)
                if multi_seq_logprobs is not None:
                    lp_diff = float(multi_seq_logprobs[i].item()) - best_lp
                    w = float(np.clip(math.exp(0.5 * np.clip(lp_diff, -1.0, 1.0)), 0.7, 1.35))
                    raw_a = raw_a * w
                adv_scalar[i] = raw_a

        elif mode in ("mvc", "mvc_nocal", "mvc_corl"):
            phi_fused = float(info["phi_fused"])
            lambda_budget = float(info.get("lambda_budget", 0.5))
            W_tot = lambda_budget * float(G) * phi_fused

            if W_tot <= 1e-4:
                mu = torch.mean(multi_t)
                sd = torch.std(multi_t) if G > 1 else torch.tensor(1.0, device=device)
            else:
                norm_w = torch.tensor(info["norm_weights"], dtype=multi_t.dtype, device=device)
                w_vec = W_tot * norm_w
                r_vec = torch.tensor(info["view_rewards"], dtype=multi_t.dtype, device=device)
                denom = float(G) + W_tot
                mu = (torch.sum(multi_t) + torch.sum(w_vec * r_vec)) / denom
                var = (
                    torch.sum((multi_t - mu) ** 2) + torch.sum(w_vec * ((r_vec - mu) ** 2))
                ) / denom
                sd = torch.sqrt(torch.clamp(var, min=1e-8))

            blind_dist = info.get("blind_distractors", [])
            for i in idxs:
                raw_a = (scores[i] - mu) / (sd + epsilon) if norm_adv_by_std_in_grpo else (scores[i] - mu)
                if mode == "mvc_corl":
                    # Pure on-policy MVC-Anchor + gentle Cross-View Synergy Bonus when multi solves relational prompts
                    if raw_a > 0 and phi_fused < 0.25:
                        raw_a = raw_a * 1.15
                adv_scalar[i] = raw_a

        elif mode == "evidential":
            r_anc = float(info["r_anchor"])
            b_pos = float(info["b_pos"])
            u_fused = float(info["u_fused"])
            conflict = float(info["conflict"])
            fmt_max = float(info.get("fmt_max", 0.5))
            certainty = max(0.05, 1.0 - u_fused)
            m_virtual = max(2, int(round(0.5 * G * certainty)))
            anc_t = torch.full((m_virtual,), r_anc, dtype=multi_t.dtype, device=device)
            all_t = torch.cat([multi_t, anc_t], dim=0)
            mu = torch.mean(all_t)
            sd = torch.std(all_t)
            for i in idxs:
                raw_a = (scores[i] - mu) / (sd + epsilon) if norm_adv_by_std_in_grpo else (scores[i] - mu)
                s_val = float(scores[i].item())
                s_task = float(np.clip(s_val - fmt_max, 0.0, 1.0)) if s_val >= fmt_max else 0.0
                if raw_a > 0 and s_task > b_pos:
                    scale = 1.0 + 0.35 * (1.0 - b_pos)
                elif raw_a < 0 and s_task < b_pos:
                    scale = 1.0 + 0.35 * min(1.5, b_pos + conflict)
                else:
                    scale = 1.0
                adv_scalar[i] = raw_a * scale

    advantages = adv_scalar.unsqueeze(-1) * response_mask
    return advantages, advantages
