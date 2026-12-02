#!/usr/bin/env python3
"""
v4.3 Hardened Probe Gate & Zero-GPU CPU Offline Replay (`probe_and_replay_v43.py`).

Fixes ALL Probe & Replay Audit Findings:
  1. [Switch Metric Fix] `eval_question_switch_pair`: Rejects ANY question-invariant weight vector
     (such as `[0.4, 0.2, 0.3, 0.1]`, which scored `12/12` under v4.2!) by testing on the EXACT SAME
     4 images that switching from Q1 (Order+Price) to Q2 (Ad):
       - Q1 puts strictly more weight on `Order+Price` than `Ad`;
       - Q2 puts strictly more weight on `Ad` than `Order+Price` (both Order AND Price included!);
       - `Ad` weight strictly INCREASES (`w_ad(Q2) > w_ad(Q1)`);
       - `Order+Price` weight strictly DECREASES (`w_op(Q1) > w_op(Q2)`).
  2. [Mixed-Group & W2 Reference Fix]: Evaluates offline advantage drift ONLY on **mixed rollout groups**
     (`0 < n_correct < G`, matching RL's `filter_groups`) against the **true 2-book `[1, 1, 0, 0]` (`W=2`)**
     clean reference (instead of averaging 25/44 zero-variance groups against `W=4` `[2, 2, 0, 0]`!).
  3. [Diagnostic Stratification]: Replays saved probe JSONs across:
       - `v4_mars_uniform` (`[1, 1, 1, 1]`)
       - `v4_coop_mars` (legacy `W=4` `V*alpha`)
       - `v43_budget_matched_uniform` (`w_i = B / V` — isolates shrinking budget `B` vs right views!)
       - `v43_mono_reward_gate` (`w_i = 1[R^mono_i >= 1.0]` — zero-subset-cost baseline!)
       - `v43_solo_mars` (`w_i = s_solo_i / max s_solo_j`)
       - `v43_coop_mars` (`w_i = s_i / max s_j`)
       - `v43_exact_shapley`
     broken down by: (a) Mixed groups, (b) Mono-all-equal groups, and (c) Coop-vs-Solo disagreement groups!
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from coop_mars_anchor_v43 import compute_anchor_weights, compute_weighted_mars_advantage


def paired_bootstrap_ci(diffs: list[float], n_boot: int = 3000, seed: int = 42) -> dict[str, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "win_rate": 0.0, "sign_p": 1.0}
    rng = np.random.default_rng(seed)
    boots = arr[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    pos = int(np.sum(arr > 1e-9))
    neg = int(np.sum(arr < -1e-9))
    tot = pos + neg
    p_val = 1.0 if tot == 0 else min(1.0, 2.0 * sum(math.comb(tot, k) for k in range(min(pos, neg) + 1)) * (0.5 ** tot))
    return {
        "n": n,
        "mean": round(float(np.mean(arr)), 5),
        "ci_low": round(float(lo), 5),
        "ci_high": round(float(hi), 5),
        "win_rate": round(float(pos / max(1, tot)), 4),
        "sign_p": round(float(p_val), 5),
    }


def eval_question_switch_pair(
    alpha_q1: list[float],
    alpha_q2: list[float],
    q1_target_slots: list[int],
    q2_target_slots: list[int],
    min_shift: float = 1e-4,
) -> bool:
    """
    Strict within-image-set question-switch test:
      - Under Q1, total weight on `q1_target_slots` exceeds `q2_target_slots`;
      - Under Q2, total weight on `q2_target_slots` exceeds ALL `q1_target_slots` (not a subset!);
      - Switching Q1 -> Q2 strictly INCREASES `q2_target_slots` mass AND strictly DECREASES `q1_target_slots` mass.
    Any question-independent static vector (e.g. `[0.4, 0.2, 0.3, 0.1]`) provably returns `False`!
    """
    m1_t1 = sum(float(alpha_q1[s]) for s in q1_target_slots)
    m1_t2 = sum(float(alpha_q1[s]) for s in q2_target_slots)
    m2_t1 = sum(float(alpha_q2[s]) for s in q1_target_slots)
    m2_t2 = sum(float(alpha_q2[s]) for s in q2_target_slots)

    return bool(
        (m1_t1 > m1_t2 + min_shift)
        and (m2_t2 > m2_t1 + min_shift)
        and (m2_t2 - m1_t2 > min_shift)
        and (m1_t1 - m2_t1 > min_shift)
    )


def recover_exact_multi_rewards(rec: dict[str, Any]) -> list[float]:
    """Recover exact 8-rollout binary rewards (`1.5` vs `0.5`) from saved `ref_adv_w2` / `n_correct_native`."""
    ref = rec["ref_adv_w2"]
    n_ok = int(rec["n_correct_native"])
    uniq = sorted(set(round(float(x), 5) for x in ref))
    if len(uniq) == 1:
        return [1.5] * 8 if n_ok == 8 else [0.5] * 8
    thr = 0.5 * (uniq[0] + uniq[-1])
    mr = [1.5 if float(x) > thr else 0.5 for x in ref]
    # Verify exact match against saved ref_adv_w2!
    chk = compute_weighted_mars_advantage(mr, rec["mono_real_clean"], [1.0, 1.0])["advantages"]
    err = max(abs(a - b) for a, b in zip(chk, ref))
    if err > 1e-3:
        raise RuntimeError(f"Failed to recover exact multi_rews for dev_idx={rec.get('dev_idx')}: err={err}")
    return mr


def replay_saved_probe_jsons(json_paths: list[str]) -> dict[str, Any]:
    """
    CPU-only replay over saved `probe_v4_results.json` files against the true 2-book `W=2` (`[1, 1, 0, 0]`)
    clean reference, separating mixed groups, mono-tied groups, and Coop-vs-Solo disagreement groups!
    """
    all_part_b: list[dict[str, Any]] = []
    part_a_items: list[dict[str, Any]] = []
    for jp in json_paths:
        if os.path.isfile(jp):
            d = json.load(open(jp, "r", encoding="utf-8"))
            all_part_b.extend(d.get("part_b", []))
            if not part_a_items and d.get("part_a"):
                part_a_items = d["part_a"]

    methods = [
        "v4_mars_uniform",
        "v4_coop_mars",
        "v43_budget_matched_uniform",
        "v43_mono_reward_gate",
        "v43_solo_mars",
        "v43_coop_mars",
        "v43_exact_shapley",
    ]

    report: dict[str, Any] = {"n_total_questions": len(all_part_b), "perturbations": {}}

    for tag in ("plus_black", "plus_decoy"):
        strata_records: dict[str, dict[str, list[float]]] = {
            "mixed_only": {m: [] for m in methods},
            "all_questions": {m: [] for m in methods},
            "mixed_mono_all_equal": {m: [] for m in methods},
            "mixed_coop_solo_disagree": {m: [] for m in methods},
        }
        adv_mean_shift: dict[str, list[float]] = {m: [] for m in methods}
        flat_adv_cnt = 0
        mixed_cnt = 0

        for qi, rec in enumerate(all_part_b):
            mr = recover_exact_multi_rewards(rec)
            # TRUE 2-book clean reference (`w = [1, 1, 0, 0]`, `B = 2` -> identical to 2-slot `[1, 1]`)!
            ref_w2 = compute_weighted_mars_advantage(
                mr, [rec["mono_real_clean"][0], rec["mono_real_clean"][1], 0.5, 0.5], [1.0, 1.0, 0.0, 0.0]
            )["advantages"]

            is_mixed = bool(rec["is_mixed_native"])
            t_data = rec[tag]
            ds, dr, phi = t_data["delta_solo"], t_data["delta_rem"], t_data["phi_exact"]
            mono4 = t_data["mono4_real"]
            mono_all_eq = (len(set(round(float(x), 4) for x in mono4)) == 1)

            w_c43 = compute_anchor_weights(ds, dr, "v43_coop_mars", mono_rewards=mono4)["weights"]
            w_s43 = compute_anchor_weights(ds, dr, "v43_solo_mars", mono_rewards=mono4)["weights"]
            cs_disagree = (sum(abs(a - b) for a, b in zip(w_c43, w_s43)) > 0.15)

            if is_mixed:
                mixed_cnt += 1

            for m in methods:
                wi = compute_anchor_weights(
                    ds, dr, mode=m, mono_rewards=mono4, exact_shapley=phi, shuffle_seed=2000 + qi
                )
                ares = compute_weighted_mars_advantage(mr, mono4, wi["weights"])
                mae = float(np.mean(np.abs(np.asarray(ares["advantages"]) - np.asarray(ref_w2))))
                strata_records["all_questions"][m].append(mae)
                if is_mixed:
                    strata_records["mixed_only"][m].append(mae)
                    adv_mean_shift[m].append(ares["adv_multi_mean"])
                    if m == "v43_coop_mars" and ares["weight_changed_but_adv_unchanged"]:
                        flat_adv_cnt += 1
                    if mono_all_eq:
                        strata_records["mixed_mono_all_equal"][m].append(mae)
                    if cs_disagree:
                        strata_records["mixed_coop_solo_disagree"][m].append(mae)

        mx = strata_records["mixed_only"]
        tag_summary: dict[str, Any] = {
            "n_mixed": mixed_cnt,
            "mixed_w_changed_but_adv_same_frac": round(flat_adv_cnt / max(1, mixed_cnt), 4),
            "strata_mae": {},
            "mixed_mean_adv_multi": {m: round(float(np.mean(adv_mean_shift[m])), 4) for m in methods if adv_mean_shift[m]},
            "mixed_paired_cis": {
                "uniform_minus_v43_coop": paired_bootstrap_ci([a - b for a, b in zip(mx["v4_mars_uniform"], mx["v43_coop_mars"])]),
                "v42_w4_minus_v43_coop": paired_bootstrap_ci([a - b for a, b in zip(mx["v4_coop_mars"], mx["v43_coop_mars"])]),
                "budget_unif_minus_v43_coop": paired_bootstrap_ci([a - b for a, b in zip(mx["v43_budget_matched_uniform"], mx["v43_coop_mars"])]),
                "mono_gate_minus_v43_coop": paired_bootstrap_ci([a - b for a, b in zip(mx["v43_mono_reward_gate"], mx["v43_coop_mars"])]),
                "v43_solo_minus_v43_coop": paired_bootstrap_ci([a - b for a, b in zip(mx["v43_solo_mars"], mx["v43_coop_mars"])]),
            },
        }
        for s_name, s_map in strata_records.items():
            n_s = len(s_map["v43_coop_mars"])
            tag_summary["strata_mae"][s_name] = {
                "n": n_s,
                "means": {m: (round(float(np.mean(s_map[m])), 5) if n_s > 0 else None) for m in methods},
            }
        report["perturbations"][tag] = tag_summary

    return report


def main() -> None:
    MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
    ap = argparse.ArgumentParser(description="v4.3 Zero-GPU CPU Offline Replay")
    ap.add_argument(
        "--probe_jsons",
        nargs="*",
        default=[
            f"{MP}/runs_v4/probe_16subsets/probe_v4_results.json",
            f"{MP}/runs_v4/probe_16subsets_unseen_800_844/probe_v4_results.json",
        ],
    )
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    res = replay_saved_probe_jsons(args.probe_jsons)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
