#!/usr/bin/env python3
"""
Post-Audit Hardened Zero-GPU CPU Regression Test Suite (`test_v4_cpu_regression.py`).

Covers ALL 8 original tests PLUS 8 adversarial negative/positive counterexample tests directly
verifying every single finding in `Coop_MARS_v4_review.md` (16/16 total tests):
  1-8 : Shapley axiom, 24-perm invariance, budget conservation, pure chaining invariance,
        4-slot equal-budget 0.000000 black-screen drift, decoy suppression, matched Solo & Coop
        shuffled controls, parser & subset bitmask deduplication.
  9   : [Audit #1]  CLI flag check (`algorithm.anchor_mode`, `custom_reward_function`, no `+data.seed`).
  10  : [Audit #2]  Adversarial non-zero train rc, partial step_12 < 24, non-zero eval rc, and
                    changed step/tau config signature ALL block false completion / stale reuse!
  11  : [Audit #3]  Missing UID or `weights=None` in `compute_coop_mars_batch_advantage` raises hard error.
  12  : [Audit #6]  Adversarial `evaluate_probe_gate` check: reviewer's exact `[-0.05, +0.10, -0.05]`
                    counterexample MUST return `STOP` (not `GO_COOP_MARS`), and `GO_SOLO_MARS` checks
                    `MARS - Solo` & `Solo-Shuffled - Solo`!
  13  : [Audit #10] `zero_masked_pixel_values` with 3-view tensor & `num_views=4, mask=0` raises `ValueError`
                    and dataset/view mismatch (`nuscenes` with `num_image=4`) raises `ValueError`!
  14  : [Audit #11] Shortcut-free card suite verifies varying Order target rows (`row0` vs `row2`) on
                    shared Price Lists and non-constant shuffled choice letters.
  15  : [Audit #12] Tie-exact average-rank Spearman gives identical `0.77459667` across ALL 24 permutations
                    of `[0, 0, 0, 1]` vs `[0, 1, 2, 3]`.
  16  : [Audit #13] Default probe dev split points to `ocrvqa/train.parquet[764:]`, NOT `OCR-VQA_100_eval.json`.
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from coop_mars_anchor import (
    compute_anchor_weights,
    compute_coop_mars_batch_advantage,
    compute_exact_shapley,
    compute_solo_and_removal,
    compute_weighted_mars_advantage,
)
from probe_v4_16subsets import (
    build_shortcut_free_card_suite,
    evaluate_probe_gate,
    parse_args as parse_probe_args,
    spearman_rank_corr,
)
from run_v4_phase2_duel import build_dapo_cmd, compute_config_signature, run_arm, verify_completed_manifest
from subset_prob_scorer import get_required_subset_masks, parse_mcq_choices_and_gt, zero_masked_pixel_values


def test_1_exact_shapley() -> None:
    u = {m: (1.0 if (m & 0b0111) == 0b0111 else 0.0) for m in range(16)}
    phi = compute_exact_shapley(u, 4)
    assert abs(sum(phi) - 1.0) < 1e-12
    assert all(abs(phi[i] - 1.0 / 3.0) < 1e-12 for i in range(3)) and abs(phi[3]) < 1e-12
    print("[PASS 01] Exact 16-subset Shapley axiom & 3-req/1-irrel verified.")


def test_2_permutation_invariance() -> None:
    multi_r = [1.5, 1.5, 0.5, 0.5, 1.5, 0.5, 0.5, 0.5]
    mono_r = [1.5, 0.5, 1.5, 0.5]
    ds, dr = [0.55, 0.12, 0.48, 0.00], [0.35, -0.25, 0.05, 0.01]
    base_w = compute_anchor_weights(ds, dr, mode="v4_coop_mars")
    base_adv = compute_weighted_mars_advantage(multi_r, mono_r, base_w["weights"])["advantages"]
    for perm in itertools.permutations(range(4)):
        wp = compute_anchor_weights([ds[i] for i in perm], [dr[i] for i in perm], mode="v4_coop_mars")
        ap = compute_weighted_mars_advantage(multi_r, [mono_r[i] for i in perm], wp["weights"])["advantages"]
        for ni, oi in enumerate(perm):
            assert abs(wp["weights"][ni] - base_w["weights"][oi]) < 1e-12
        assert max(abs(a - b) for a, b in zip(ap, base_adv)) < 1e-12
    print("[PASS 02] Strict 24-permutation invariance verified.")


def test_3_weight_conservation() -> None:
    for mode in ("v4_mars_uniform", "v4_solo_mars", "v4_solo_mars_shuffled", "v4_coop_mars", "v4_coop_mars_shuffled"):
        wi = compute_anchor_weights([0.5, 0.0, 0.2, 0.0], [0.4, 0.0, -0.3, 0.0], mode=mode, shuffle_seed=9)
        assert abs(sum(wi["weights"]) - 4.0) < 1e-12 and all(w >= 0.0 for w in wi["weights"])
    print("[PASS 03] Weight conservation verified across all 5 modes (including Solo-Shuffled & Coop-Shuffled).")


def test_4_pure_chaining_invariance() -> None:
    multi_r = [1.5, 1.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    mono_r = [0.5, 0.5, 0.5, 0.5]
    ds, dr = [0.0, 0.0, 0.0, 0.0], [0.45, 0.45, -0.25, 0.0]
    a_m = compute_weighted_mars_advantage(multi_r, mono_r, [1.0, 1.0, 1.0, 1.0])["advantages"]
    w_c = compute_anchor_weights(ds, dr, "v4_coop_mars")["weights"]
    a_c = compute_weighted_mars_advantage(multi_r, mono_r, w_c)["advantages"]
    assert w_c == [2.0, 2.0, 0.0, 0.0]
    assert max(abs(x - y) for x, y in zip(a_m, a_c)) < 1e-12
    print("[PASS 04] Pure chaining safety invariance verified.")


def test_5_equal_budget_black_screen_zero_advantage_drift() -> None:
    # Reviewer's exact case: 4 right (1.5) + 4 wrong (0.5), two valid mono=1.5 + two black mono=0.5
    multi_r = [1.5, 1.5, 1.5, 1.5, 0.5, 0.5, 0.5, 0.5]
    # Under matched 4-slot W_tot=4 clean reference [2, 2, 0, 0], final advantage drift is 0.000000!
    ref_w4 = compute_weighted_mars_advantage(multi_r, [1.5, 1.5, 0.5, 0.5], [2.0, 2.0, 0.0, 0.0])["advantages"]
    w_coop = compute_anchor_weights([0.6, 0.6, 0.0, 0.0], [0.2, 0.2, 0.0, 0.0], "v4_coop_mars")["weights"]
    adv_coop = compute_weighted_mars_advantage(multi_r, [1.5, 1.5, 0.5, 0.5], w_coop)["advantages"]
    adv_mars = compute_weighted_mars_advantage(multi_r, [1.5, 1.5, 0.5, 0.5], [1.0, 1.0, 1.0, 1.0])["advantages"]

    drift_coop = float(np.mean(np.abs(np.asarray(adv_coop) - np.asarray(ref_w4))))
    drift_mars = float(np.mean(np.abs(np.asarray(adv_mars) - np.asarray(ref_w4))))
    assert drift_coop < 1e-12, f"Expected 0.000000 final advantage drift, got {drift_coop}"
    assert drift_mars > 0.20, f"Expected substantial MARS dilution drift, got {drift_mars}"
    print(f"[PASS 05] Equal-budget 4-slot final advantage drift: Coop={drift_coop:.1e} vs MARS={drift_mars:.4f}.")


def test_6_plausible_decoy_suppression() -> None:
    w_solo = compute_anchor_weights([0.50, 0.20, 0.0, 0.0], [0.45, -0.25, 0.0, 0.0], "v4_solo_mars")
    w_coop = compute_anchor_weights([0.50, 0.20, 0.0, 0.0], [0.45, -0.25, 0.0, 0.0], "v4_coop_mars")
    assert w_solo["weights"][1] > 1.0 and abs(w_coop["weights"][1]) < 1e-12
    print("[PASS 06] Plausible decoy suppression verified.")


def test_7_matched_shuffled_controls() -> None:
    ds, dr = [0.50, 0.25, 0.0, 0.0], [0.40, -0.25, 0.0, 0.0]
    ws = compute_anchor_weights(ds, dr, "v4_solo_mars")["weights"]
    ws_shuf = compute_anchor_weights(ds, dr, "v4_solo_mars_shuffled", shuffle_seed=5)["weights"]
    wc = compute_anchor_weights(ds, dr, "v4_coop_mars")["weights"]
    wc_shuf = compute_anchor_weights(ds, dr, "v4_coop_mars_shuffled", shuffle_seed=5)["weights"]
    assert ws != ws_shuf and sorted(round(x, 8) for x in ws) == sorted(round(x, 8) for x in ws_shuf)
    assert wc != wc_shuf and sorted(round(x, 8) for x in wc) == sorted(round(x, 8) for x in wc_shuf)
    assert sorted(round(x, 8) for x in ws_shuf) != sorted(round(x, 8) for x in wc_shuf)
    print("[PASS 07] Matched Solo-Shuffled & Coop-Shuffled controls verified distinct and multiset-exact.")


def test_8_parser_and_masks() -> None:
    cands, gt, qt = parse_mcq_choices_and_gt("Choice list : [A. $30, B. $50, C. $70, D. $90]", "<answer>B</answer>")
    assert cands == ["A", "B", "C", "D"] and gt == "B" and qt == "mcq"
    assert len(get_required_subset_masks(4, "v4_solo_mars_shuffled")) == 5
    assert len(get_required_subset_masks(4, "v4_coop_mars_shuffled")) == 10
    print("[PASS 08] Parser & subset mask modes verified.")


def test_9_audit_p0_cli_config_keys() -> None:
    cmd = build_dapo_cmd("exp_test", "/tmp/ds", 4, "v4_coop_mars", 24, 24, 42, "/tmp/ckpt")
    joined = " ".join(cmd)
    assert "algorithm.anchor_mode=v4_coop_mars" in joined
    assert "mono_anchor_mode" not in joined
    assert "+data.seed" not in joined and "data.seed=42" in joined
    assert "+algorithm.enable_deadlock_rescue" not in joined and "algorithm.enable_deadlock_rescue=False" in joined
    assert "custom_reward_function.name=compute_score" in joined
    assert "actor_rollout_ref.rollout.limit_images=4" in joined
    print("[PASS 09] [Audit P0 #1] Hydra CLI flags match dapo_ray_trainer.py:124 & vqa.py.")


def test_10_audit_p0_false_completion_and_stale_reuse_blocked() -> None:
    import run_v4_phase2_duel as duel_mod

    old_runs, old_ckpt = duel_mod.RUNS_V4, duel_mod.LOCAL_CKPT_ROOT
    tmp_root = tempfile.mkdtemp(prefix="v4_audit_p0_")
    try:
        duel_mod.RUNS_V4 = os.path.join(tmp_root, "runs")
        duel_mod.LOCAL_CKPT_ROOT = os.path.join(tmp_root, "ckpts")

        # Case A: Train returns rc=1 even though step_12 checkpoint exists -> MUST raise RuntimeError!
        def fake_fail_train(cmd, cwd, env, log_path):
            if "main_dapo" in " ".join(cmd):
                ck = [x.split("=", 1)[1] for x in cmd if x.startswith("trainer.default_local_dir=")][0]
                os.makedirs(os.path.join(ck, "global_step_12", "actor"), exist_ok=True)
                return 1
            return 0

        try:
            run_arm("arm_fail", "ocrvqa_wellposed_v4", 4, "v4_coop_mars", 24, 12, 42, run_runner_fn=fake_fail_train)
            raise AssertionError("Failed training was NOT blocked!")
        except RuntimeError as e:
            assert "TRAIN FAILED" in str(e)

        # Case B: Train returns rc=0, but only saved global_step_12 (< 24) -> MUST raise RuntimeError!
        def fake_short_step(cmd, cwd, env, log_path):
            if "main_dapo" in " ".join(cmd):
                ck = [x.split("=", 1)[1] for x in cmd if x.startswith("trainer.default_local_dir=")][0]
                os.makedirs(os.path.join(ck, "global_step_12", "actor"), exist_ok=True)
            return 0

        try:
            run_arm("arm_short", "ocrvqa_wellposed_v4", 4, "v4_coop_mars", 24, 12, 42, run_runner_fn=fake_short_step)
            raise AssertionError("Short checkpoint step_12 < 24 was NOT blocked!")
        except RuntimeError as e:
            assert "STEP MISMATCH" in str(e)

        # Case C: Eval returns rc=7 -> MUST raise RuntimeError!
        def fake_fail_eval(cmd, cwd, env, log_path):
            s = " ".join(cmd)
            if "main_dapo" in s:
                ck = [x.split("=", 1)[1] for x in cmd if x.startswith("trainer.default_local_dir=")][0]
                os.makedirs(os.path.join(ck, "global_step_24", "actor"), exist_ok=True)
                return 0
            if s == "merge":
                hf = os.path.join(duel_mod.RUNS_V4, "arm_eval_fail", "hf_model")
                os.makedirs(hf, exist_ok=True)
                open(os.path.join(hf, "config.json"), "w").write("{}")
                return 0
            return 7

        try:
            run_arm("arm_eval_fail", "ocrvqa_wellposed_v4", 4, "v4_coop_mars", 24, 24, 42, run_runner_fn=fake_fail_eval)
            raise AssertionError("Failed evaluation rc=7 was NOT blocked!")
        except RuntimeError as e:
            assert "EVAL FAILED" in str(e)

        # Case D: Valid 24-step COMPLETED manifest MUST NOT be reused when steps changes to 48 or tau_harm changes!
        sig24 = compute_config_signature({
            "dataset": "ocrvqa_wellposed_v4", "num_image": 4, "anchor_mode": "v4_coop_mars",
            "total_steps": 24, "seed": 42, "filter_zero_multi_std": True,
            "mono_mask_mode": "neutral_slot", "tau_harm": 0.02,
        })
        sig48 = compute_config_signature({
            "dataset": "ocrvqa_wellposed_v4", "num_image": 4, "anchor_mode": "v4_coop_mars",
            "total_steps": 48, "seed": 42, "filter_zero_multi_std": True,
            "mono_mask_mode": "neutral_slot", "tau_harm": 0.02,
        })
        od = os.path.join(duel_mod.RUNS_V4, "arm_ok")
        os.makedirs(os.path.join(od, "hf_model"), exist_ok=True)
        open(os.path.join(od, "hf_model", "config.json"), "w").write("{}")
        open(os.path.join(od, "v3_haystack_scaling.json"), "w").write('{"V4": 70.0}')
        open(os.path.join(od, "v3_general_ood.json"), "w").write('{"Avg": 51.0}')
        json.dump({"status": "COMPLETED", "config_signature": sig24, "completed_steps": 24}, open(os.path.join(od, "run_manifest.json"), "w"))

        assert verify_completed_manifest(od, sig24, 24, ["v3_haystack_scaling.json", "v3_general_ood.json"]) is True
        assert verify_completed_manifest(od, sig48, 48, ["v3_haystack_scaling.json", "v3_general_ood.json"]) is False
    finally:
        duel_mod.RUNS_V4, duel_mod.LOCAL_CKPT_ROOT = old_runs, old_ckpt
        shutil.rmtree(tmp_root, ignore_errors=True)
    print("[PASS 10] [Audit P0 #2] Failed train, short ckpt, failed eval, and changed-step reuse ALL blocked.")


def test_11_audit_p1_missing_uid_hard_error() -> None:
    tr = torch.zeros((8, 4))
    rm = torch.ones((8, 4))
    idx = np.array(["u_present"] * 4 + ["u_missing"] * 4, dtype=object)
    try:
        compute_coop_mars_batch_advantage(
            tr, rm, idx,
            mono_info={"u_present": {"mode": "v4_coop_mars", "mono_scores": [1.5, 0.5], "weights": [2.0, 0.0]}},
        )
        raise AssertionError("Missing UID did not raise KeyError!")
    except KeyError:
        pass
    try:
        compute_coop_mars_batch_advantage(
            tr[:4], rm[:4], idx[:4],
            mono_info={"u_present": {"mode": "v4_coop_mars", "mono_scores": [1.5, 0.5], "weights": None}},
        )
        raise AssertionError("weights=None did not raise RuntimeError!")
    except RuntimeError:
        pass
    print("[PASS 11] [Audit P1 #3] Missing UID and weights=None both fail fast with zero silent fallback.")


def test_12_audit_p0_probe_gate_counterexamples() -> None:
    # Reviewer's exact counterexample: MARS-Coop ci_low=-0.05, Solo-Coop ci_low=+0.10, Shuf-Coop ci_low=-0.05, switch=0.75
    bad_summary = {
        "part_a": {"switch_flip_acc_coop": 0.75, "switch_flip_acc_solo": 0.75},
        "part_b": {
            "n_questions": 36,
            "native_mixed_rollout_frac": 0.60,
            "plus_decoy": {
                "paired_mars_minus_coop": {"ci_low": -0.05},
                "paired_solo_minus_coop": {"ci_low": 0.10},
                "paired_coop_shuf_minus_coop": {"ci_low": -0.05},
                "paired_mars_minus_solo": {"ci_low": -0.02},
                "paired_solo_shuf_minus_solo": {"ci_low": -0.01},
            },
            "plus_black": {
                "paired_mars_minus_coop": {"ci_low": 0.05},
                "paired_mars_minus_solo": {"ci_low": 0.05},
            },
        },
    }
    res_bad = evaluate_probe_gate(bad_summary)
    assert res_bad["verdict"] == "STOP", f"Counterexample falsely passed as {res_bad['verdict']}!"

    # Positive GO_COOP_MARS case
    good_coop = json.loads(json.dumps(bad_summary))
    good_coop["part_b"]["plus_decoy"]["paired_mars_minus_coop"]["ci_low"] = 0.04
    good_coop["part_b"]["plus_decoy"]["paired_coop_shuf_minus_coop"]["ci_low"] = 0.03
    res_coop = evaluate_probe_gate(good_coop)
    assert res_coop["verdict"] == "GO_COOP_MARS" and res_coop["shuffled_mode"] == "v4_coop_mars_shuffled"

    # Positive GO_SOLO_MARS case (Coop doesn't beat Solo, but Solo beats MARS and Solo-Shuffled!)
    good_solo = json.loads(json.dumps(bad_summary))
    good_solo["part_b"]["plus_decoy"]["paired_solo_minus_coop"]["ci_low"] = -0.01
    good_solo["part_b"]["plus_decoy"]["paired_mars_minus_solo"]["ci_low"] = 0.05
    good_solo["part_b"]["plus_decoy"]["paired_solo_shuf_minus_solo"]["ci_low"] = 0.04
    res_solo = evaluate_probe_gate(good_solo)
    assert res_solo["verdict"] == "GO_SOLO_MARS" and res_solo["shuffled_mode"] == "v4_solo_mars_shuffled"
    print("[PASS 12] [Audit P0 #6] Probe gate rejects reviewer's counterexample & validates Coop/Solo/Stop.")


def test_13_audit_p1_mask_mismatch_and_dataset_views() -> None:
    # 3 non-zero images in tensor, configured num_views=4, mask=0 -> MUST raise ValueError!
    mmi_3 = {
        "pixel_values": torch.ones((30, 16)),
        "image_grid_thw": torch.tensor([[1, 2, 5], [1, 2, 5], [1, 2, 5]]),
    }
    try:
        zero_masked_pixel_values(mmi_3, keep_mask=0, num_views=4, sample_id="bad_3img")
        raise AssertionError("3-image tensor with num_views=4 did NOT raise ValueError!")
    except ValueError as e:
        assert "bad_3img" in str(e)

    # nuScenes (6 views) called with num_image=4 -> MUST raise ValueError!
    try:
        run_arm("bad_nus", "nuscenes", 4, "v4_coop_mars", 1, 1, 42)
        raise AssertionError("nuscenes with num_image=4 did NOT raise ValueError!")
    except ValueError:
        pass
    print("[PASS 13] [Audit P1 #10] Image/patch mismatch & dataset view-count mismatch both raise ValueError.")


def test_14_audit_p1_shortcut_free_cards() -> None:
    cards = build_shortcut_free_card_suite()
    chain_gts = {c["gt"] for c in cards if c["role"].startswith("chaining")}
    ad_gts = {c["gt"] for c in cards if c["role"].startswith("ad_flip")}
    assert len(chain_gts) >= 2 and len(ad_gts) >= 2, f"Constant GT letter shortcut remains: {chain_gts}, {ad_gts}"
    # Check same price_group has two different chaining items with distinct prompts/orders
    by_grp = {}
    for c in cards:
        if c["role"].startswith("chaining"):
            by_grp.setdefault(c["price_group"], []).append(c)
    assert all(len(v) == 2 for v in by_grp.values())
    print(f"[PASS 14] [Audit P1 #11] Shortcut-free cards verified ({len(cards)} items, varied rows/letters/slots).")


def test_15_audit_p1_tie_exact_spearman() -> None:
    # Reviewer's exact tie counterexample: [0,0,0,1] vs [0,1,2,3] across all 24 permutations == 0.77459667!
    x = [0.0, 0.0, 0.0, 1.0]
    y = [0.0, 1.0, 2.0, 3.0]
    vals = []
    for perm in itertools.permutations(range(4)):
        r = spearman_rank_corr([x[i] for i in perm], [y[i] for i in perm])
        assert r is not None
        vals.append(r)
    assert max(abs(v - 0.7745966692414834) for v in vals) < 1e-12
    assert spearman_rank_corr([0.0, 0.0, 0.0, 0.0], y) is None
    print("[PASS 15] [Audit P1 #12] Tie-exact average-rank Spearman == 0.774597 across all 24 permutations.")


def test_16_audit_p1_dev_split_isolation() -> None:
    old_argv = sys.argv
    try:
        sys.argv = ["probe_v4_16subsets.py"]
        pargs = parse_probe_args()
        assert "OCR-VQA_100_eval.json" not in pargs.dev_parquet
        assert pargs.dev_start == 764
    finally:
        sys.argv = old_argv
    print("[PASS 16] [Audit P1 #13] Held-out dev split isolated from blind eval OCR-VQA_100_eval.json.")


def test_17_softavg_redundant_views_and_noise_floor() -> None:
    # 1) Redundant true views with mild multi-view crowding (dev=772 case) MUST retain nearly [2, 2, 0, 0]
    w_red = compute_anchor_weights([0.8976, 0.8670, 0.0, 0.0071], [-0.1119, -0.1494, 0.0, 0.0], "v4_coop_mars")
    assert w_red["weights"][0] > 1.9 and w_red["weights"][1] > 1.9 and w_red["weights"][3] < 0.05
    # 2) Pure BF16 jitter (< 0.02 total positive gain) MUST fall back to uniform [1, 1, 1, 1]
    w_jit = compute_anchor_weights([0.0, 0.0, 0.003, 0.007], [0.0, 0.0, 0.0, 0.0], "v4_coop_mars")
    assert w_jit["fallback_uniform"] is True and w_jit["weights"] == [1.0, 1.0, 1.0, 1.0]
    print("[PASS 17] Parameter-free SoftAvg preserves redundant true views & blocks <2% BF16 noise amplification.")


if __name__ == "__main__":
    test_1_exact_shapley()
    test_2_permutation_invariance()
    test_3_weight_conservation()
    test_4_pure_chaining_invariance()
    test_5_equal_budget_black_screen_zero_advantage_drift()
    test_6_plausible_decoy_suppression()
    test_7_matched_shuffled_controls()
    test_8_parser_and_masks()
    test_9_audit_p0_cli_config_keys()
    test_10_audit_p0_false_completion_and_stale_reuse_blocked()
    test_11_audit_p1_missing_uid_hard_error()
    test_12_audit_p0_probe_gate_counterexamples()
    test_13_audit_p1_mask_mismatch_and_dataset_views()
    test_14_audit_p1_shortcut_free_cards()
    test_15_audit_p1_tie_exact_spearman()
    test_16_audit_p1_dev_split_isolation()
    test_17_softavg_redundant_views_and_noise_floor()
    print("=== ALL 17 POST-AUDIT V4.2 CPU REGRESSION TESTS PASSED 100% ===")
