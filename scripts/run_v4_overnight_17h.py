#!/usr/bin/env python3
"""
17-Hour Unattended Single-H20 Master Orchestrator (`run_v4_overnight_17h.py`).

Executes 5 Fault-Tolerant, Checkpoint-Verified Stages with a Hard `12:00 CST` Deadline Guard:
  - Stage 0 (~15m) : Evaluate `cot_sft` (0-step Pre-RL starting checkpoint) on identical blind suites.
  - Stage 1 (~20m) : Out-of-Sample Blind Dev Probe on `ocrvqa[800:844]` (44 completely unseen pairs).
  - Stage 2 (~6.0h): Primary 5-Arm 24-Step Controlled RL Duel (`ocrvqa_wellposed_v4_train764`, V=4, Seed 42):
                     `GRPO`, `Uniform MARS`, `Solo-MARS`, `Coop-MARS (SoftAvg)`, `Coop-MARS-Shuffled`.
  - Stage 3 (~4.0h): Independent Second Seed (`Seed 2027`) Core 3-Arm Verification (`Uniform`, `Solo`, `Coop`).
  - Stage 4 (~5.5h): Native 6-Camera `NuScenes` (V=6, zero synthetic views) 1-Batch Smoke + 4-Arm 24-Step Duel.
  - Stage 5 (~1m)  : Auto-compile publication-ready `RESULTS_V4_COOP_MARS.md` + `overnight_summary.json` & clean up.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
import traceback
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
for p in (HERE, MARS):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

from run_v4_phase2_duel import (
    COT_SFT_MODEL,
    LOCAL_CKPT_ROOT,
    PY,
    REPORT_MD,
    RUNS_V4,
    ensure_train764_split,
    log,
    make_env,
    now_str,
    ray_clean,
    run_arm,
    run_cmd,
    verify_live_1batch_smoke,
)


def parse_deadline(deadline_str: str) -> datetime.datetime:
    return datetime.datetime.strptime(deadline_str, "%Y-%m-%d %H:%M:%S")


def minutes_remaining(deadline_dt: datetime.datetime) -> float:
    return (deadline_dt - datetime.datetime.now()).total_seconds() / 60.0


def eval_zero_rl_cot_sft() -> dict[str, Any]:
    """Evaluate `cot_sft` (0 RL steps) with identical `eval_general_and_stress_v3.py` for exact Table baseline."""
    exp_name = "cot_sft_zero_rl"
    out_dir = os.path.join(RUNS_V4, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    manifest_p = os.path.join(out_dir, "run_manifest.json")
    req_evals = ["v3_haystack_scaling.json", "v3_general_ood.json"]

    if os.path.isfile(manifest_p):
        try:
            m = json.load(open(manifest_p, "r", encoding="utf-8"))
            if m.get("status") == "COMPLETED" and all(os.path.isfile(os.path.join(out_dir, ef)) for ef in req_evals):
                log(f"[STAGE 0 SKIP] {exp_name} already COMPLETED.")
                return m
        except Exception:
            pass

    log(f"[STAGE 0] Evaluating pre-RL baseline {COT_SFT_MODEL} -> {out_dir}")
    ray_clean()
    ecmd = [
        PY, "-u", f"{MP}/scripts/eval_general_and_stress_v3.py",
        "--model_path", COT_SFT_MODEL,
        "--method_name", exp_name,
        "--out_dir", out_dir,
        "--mode", "all",
        "--append_cot",
    ]
    erc = run_cmd(ecmd, MARS, make_env(0), os.path.join(out_dir, "eval_all.log"))
    for ef in req_evals:
        if erc != 0 or not os.path.isfile(os.path.join(out_dir, ef)):
            raise RuntimeError(f"[STAGE 0 EVAL FAILED] {ef} rc={erc}")
    ray_clean()

    h = json.load(open(os.path.join(out_dir, "v3_haystack_scaling.json")))
    g = json.load(open(os.path.join(out_dir, "v3_general_ood.json")))
    dn_p = os.path.join(out_dir, "v3_degradation_nuscenes.json")
    ds_p = os.path.join(out_dir, "v3_degradation_spatialqa.json")
    manifest = {
        "status": "COMPLETED",
        "config_signature": "cot_sft_zero_rl_v42",
        "completed_steps": 0,
        "completed_at": now_str(),
        "config": {"dataset": "pre_rl", "anchor_mode": "cot_sft", "total_steps": 0, "seed": 0},
        "telemetry": {"n_steps": 0, "mean_step_s": 0.0, "mean_subset_score_s": 0.0},
        "haystack": h,
        "deg_nuscenes": json.load(open(dn_p)) if os.path.isfile(dn_p) else {},
        "deg_spatialqa": json.load(open(ds_p)) if os.path.isfile(ds_p) else {},
        "ood": g,
    }
    with open(manifest_p, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    log(f"[STAGE 0 DONE] cot_sft_zero_rl: haystack={h} | deg_nus={manifest['deg_nuscenes']} | ood={g}")
    return manifest


def run_stage1_unseen_probe() -> dict[str, Any]:
    """Run 16-subset probe on NEVER-TOUCHED dev slice `ocrvqa[800:844]` (44 unseen unique pairs)."""
    probe_dir = os.path.join(RUNS_V4, "probe_16subsets_unseen_800_844")
    os.makedirs(probe_dir, exist_ok=True)
    probe_json = os.path.join(probe_dir, "probe_v4_results.json")

    if not os.path.isfile(probe_json):
        log("[STAGE 1 PROBE] Running blind out-of-sample 16-subset probe on unseen slice [800:844] (n=44)...")
        pcmd = [
            PY, "-u", f"{MP}/scripts/probe_v4_16subsets.py",
            "--model_path", COT_SFT_MODEL,
            "--dev_parquet", f"{MP}/data/MARS/rl_data_ema/ocrvqa/train.parquet",
            "--dev_start", "800",
            "--n_replay_questions", "44",
            "--out_dir", probe_dir,
        ]
        prc = run_cmd(pcmd, MARS, make_env(401408), os.path.join(probe_dir, "probe.log"))
        if prc != 0 or not os.path.isfile(probe_json):
            raise RuntimeError(f"[STAGE 1 FAILED] Unseen probe exited with rc={prc}")

    summary = json.load(open(probe_json, "r", encoding="utf-8"))["summary"]
    log(f"[STAGE 1 GATE] verdict={summary['decision_gate']['verdict']} | reasons={summary['decision_gate']['reasons']}")
    return summary


def _fmt_num(d: dict[str, Any], keys: list[str], default: str = "-") -> str:
    for k in keys:
        if k in d and isinstance(d[k], (int, float)):
            return f"{float(d[k]):.2f}"
    return default


def _haystack_avg_val(h: dict[str, Any]) -> float | None:
    if isinstance(h.get("Avg"), (int, float)):
        return float(h["Avg"])
    vs = [float(h[k]) for k in ("V2", "V4", "V6", "V8") if isinstance(h.get(k), (int, float))]
    return float(np.mean(vs)) if vs else None


def compile_summary_report(status_state: dict[str, Any]) -> None:
    """Write live structured Markdown report (`RESULTS_V4_COOP_MARS.md`) + `overnight_summary.json`."""
    os.makedirs(RUNS_V4, exist_ok=True)
    manifests: dict[str, Any] = {}
    for name in sorted(os.listdir(RUNS_V4)):
        mp = os.path.join(RUNS_V4, name, "run_manifest.json")
        if os.path.isfile(mp):
            try:
                m = json.load(open(mp, "r", encoding="utf-8"))
                if m.get("status") == "COMPLETED":
                    manifests[name] = m
            except Exception:
                pass

    status_state["completed_arms"] = sorted(manifests.keys())
    status_state["updated_at"] = now_str()
    with open(os.path.join(RUNS_V4, "overnight_summary.json"), "w", encoding="utf-8") as sf:
        json.dump({"state": status_state, "manifests": manifests}, sf, indent=2, ensure_ascii=False)

    lines: list[str] = []
    lines.append("# Coop-MARS v4.2 (Parameter-Free SoftAvg) — Full Experimental Report\n")
    lines.append(f"- **Last Updated (CST)**: `{now_str()}`\n")
    lines.append(f"- **Completed Checkpoints**: `{len(manifests)}` (`{', '.join(sorted(manifests.keys()))}`)\n")

    # Stage 1 Unseen Probe Summary
    p_unseen = os.path.join(RUNS_V4, "probe_16subsets_unseen_800_844", "probe_v4_results.json")
    if os.path.isfile(p_unseen):
        ps = json.load(open(p_unseen, "r", encoding="utf-8"))["summary"]
        pa, pb, dg = ps.get("part_a", {}), ps.get("part_b", {}), ps.get("decision_gate", {})
        lines.append("\n## 1. Stage 1: Out-of-Sample Unseen Dev Probe (`ocrvqa[800:844]`, Zero Leakage)\n")
        lines.append(
            f"- **Gate Verdict**: **`{dg.get('verdict')}`** (`{dg.get('reasons')}`)\n"
            f"- **Part A Exact-16 Spearman**: `Coop = {pa.get('mean_spearman_coop_vs_exact16', 0):.4f}` vs "
            f"`Solo = {pa.get('mean_spearman_solo_vs_exact16', 0):.4f}` | "
            f"Switch Flip Acc: `Coop = {pa.get('switch_flip_acc_coop', 0):.1%}`, `Solo = {pa.get('switch_flip_acc_solo', 0):.1%}`\n\n"
        )
        lines.append("| Perturbation (n=44 unseen) | MARS | Solo | Solo-Shuf | **Coop (SoftAvg)** | Coop-Shuf | Exact-16 | MARS - Coop 95% CI | Shuf - Coop 95% CI |\n")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|\n")
        for tag in ("plus_black", "plus_decoy"):
            if tag in pb:
                d = pb[tag]
                cmc = d["paired_mars_minus_coop"]
                csc = d["paired_coop_shuf_minus_coop"]
                lines.append(
                    f"| `{tag}` | `{d['mean_mae_mars']:.4f}` | `{d['mean_mae_solo']:.4f}` | `{d['mean_mae_solo_shuffled']:.4f}` "
                    f"| **`{d['mean_mae_coop']:.4f}`** | `{d['mean_mae_coop_shuffled']:.4f}` | `{d['mean_mae_exact16']:.4f}` "
                    f"| `[{cmc['ci_low']:+.4f}, {cmc['ci_high']:+.4f}]` | `[{csc['ci_low']:+.4f}, {csc['ci_high']:+.4f}]` |\n"
                )

    # Stage 2 & 3 OCR-VQA Table
    lines.append("\n## 2. Main OCR-VQA Controlled 24-Step RL Duel (Seeds 42 & 2027, Unchanged Single-Pass Inference)\n\n")
    lines.append("| Arm | Steps | Haystack 2v | Haystack 4v | Haystack 6v | Haystack 8v | Haystack Avg | NuScenes Corrupt Avg | SpatialQA Corrupt Avg | General OOD Avg | Step(s) / Sub(s) |\n")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
    ocr_order = [
        "cot_sft_zero_rl",
        "ocrvqa_s42_grpo",
        "ocrvqa_s42_mars_uniform",
        "ocrvqa_s42_v4_solo_mars",
        "ocrvqa_s42_v4_coop_mars",
        "ocrvqa_s42_v4_coop_mars_shuffled",
        "ocrvqa_s2027_mars_uniform",
        "ocrvqa_s2027_v4_solo_mars",
        "ocrvqa_s2027_v4_coop_mars",
    ]
    for aname in ocr_order:
        if aname not in manifests:
            continue
        m = manifests[aname]
        h = m.get("haystack", {})
        dn = m.get("deg_nuscenes", {})
        ds = m.get("deg_spatialqa", {})
        od = m.get("ood", {})
        tl = m.get("telemetry", {})
        h_avg = _haystack_avg_val(h)
        h_avg_s = f"{h_avg:.2f}" if h_avg is not None else "-"
        lines.append(
            f"| `{aname}` | {m.get('completed_steps', 0)} "
            f"| {_fmt_num(h, ['V2', '2_views', '2'])} "
            f"| {_fmt_num(h, ['V4', '4_views', '4'])} "
            f"| {_fmt_num(h, ['V6', '6_views', '6'])} "
            f"| {_fmt_num(h, ['V8', '8_views', '8'])} "
            f"| **{h_avg_s}** "
            f"| {_fmt_num(dn, ['corrupt_avg'])} "
            f"| {_fmt_num(ds, ['corrupt_avg'])} "
            f"| **{_fmt_num(od, ['Avg', 'avg', 'mean', 'overall'])}** "
            f"| `{tl.get('mean_step_s', 0):.1f}s / {tl.get('mean_subset_score_s', 0):.1f}s` |\n"
        )

    # 2-Seed Mean ± Std summary if Seed 2027 arms exist
    seed_pairs = [
        ("Uniform MARS", "ocrvqa_s42_mars_uniform", "ocrvqa_s2027_mars_uniform"),
        ("Solo-MARS", "ocrvqa_s42_v4_solo_mars", "ocrvqa_s2027_v4_solo_mars"),
        ("Coop-MARS (SoftAvg)", "ocrvqa_s42_v4_coop_mars", "ocrvqa_s2027_v4_coop_mars"),
    ]
    if any(a in manifests and b in manifests for _, a, b in seed_pairs):
        lines.append("\n### 2-Seed Summary (`Seed 42` & `Seed 2027`, Mean ± Std)\n\n")
        lines.append("| Method | Haystack Avg (Mean ± Std) | NuScenes Corrupt Avg | General OOD Avg |\n")
        lines.append("|---|---|---|---|\n")
        for label, a1, a2 in seed_pairs:
            if a1 in manifests and a2 in manifests:
                def _pair_stat(sec: str, ks: list[str]) -> str:
                    vals = []
                    for ak in (a1, a2):
                        d = manifests[ak].get(sec, {})
                        if sec == "haystack":
                            hv = _haystack_avg_val(d)
                            if hv is not None:
                                vals.append(hv)
                            continue
                        for k in ks:
                            if k in d and isinstance(d[k], (int, float)):
                                vals.append(float(d[k]))
                                break
                    return f"`{np.mean(vals):.2f} ± {np.std(vals):.2f}`" if len(vals) == 2 else "-"
                lines.append(
                    f"| **{label}** | {_pair_stat('haystack', ['avg', 'Avg', 'mean'])} "
                    f"| {_pair_stat('deg_nuscenes', ['corrupt_avg'])} "
                    f"| {_pair_stat('ood', ['avg', 'Avg', 'mean', 'overall'])} |\n"
                )

    # Stage 4 Native 6-Camera NuScenes Table
    nus_order = [
        "cot_sft_zero_rl",
        "nuscenes_s42_grpo",
        "nuscenes_s42_mars_uniform",
        "nuscenes_s42_v4_solo_mars",
        "nuscenes_s42_v4_coop_mars",
    ]
    if any(k in manifests for k in nus_order[1:]):
        lines.append("\n## 3. Stage 4: Native 6-Camera `NuScenes` Controlled 24-Step RL Duel (`V=6`, Zero Synthetic Views)\n\n")
        lines.append("| Arm | Steps | Clean (6-Cam) | Gaussian Noise | Motion Blur | Black Occlusion | **Corrupt Avg** | General OOD Avg | Step(s) / Sub(s) |\n")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|\n")
        for aname in nus_order:
            if aname not in manifests:
                continue
            m = manifests[aname]
            dn = m.get("deg_nuscenes", {})
            od = m.get("ood", {})
            tl = m.get("telemetry", {})
            lines.append(
                f"| `{aname}` | {m.get('completed_steps', 0)} "
                f"| {_fmt_num(dn, ['clean'])} "
                f"| {_fmt_num(dn, ['gaussian_noise'])} "
                f"| {_fmt_num(dn, ['motion_blur'])} "
                f"| {_fmt_num(dn, ['black_occlusion'])} "
                f"| **{_fmt_num(dn, ['corrupt_avg'])}** "
                f"| {_fmt_num(od, ['avg', 'Avg', 'mean', 'overall'])} "
                f"| `{tl.get('mean_step_s', 0):.1f}s / {tl.get('mean_subset_score_s', 0):.1f}s` |\n"
            )

    if status_state.get("errors"):
        lines.append("\n## Recorded Non-Fatal Stage Warnings/Errors\n")
        for er in status_state["errors"]:
            lines.append(f"- `{er}`\n")

    with open(REPORT_MD, "w", encoding="utf-8") as rf:
        rf.writelines(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="17-Hour Single-H20 5-Stage Unattended Orchestrator")
    ap.add_argument("--deadline", default="2026-12-02 12:00:00", help="Hard stop wall-clock time (CST)")
    ap.add_argument("--min_buffer_minutes", type=float, default=75.0, help="Stop launching new RL arms inside buffer")
    ap.add_argument("--steps", type=int, default=24)
    args = ap.parse_args()

    deadline_dt = parse_deadline(args.deadline)
    ensure_train764_split()
    state: dict[str, Any] = {"started_at": now_str(), "deadline": args.deadline, "stage": "INIT", "errors": []}

    log(f"=== V4.2 17-HOUR OVERNIGHT PIPELINE STARTED (deadline={args.deadline}, rem={minutes_remaining(deadline_dt):.1f}m) ===")

    # ------------------------------------------------------------------
    # STAGE 0: Pre-RL `cot_sft` Baseline Evaluation
    # ------------------------------------------------------------------
    state["stage"] = "STAGE_0_COT_SFT_EVAL"
    try:
        eval_zero_rl_cot_sft()
    except Exception as e:
        msg = f"Stage 0 cot_sft eval error: {e}"
        log(f"[WARN] {msg}\n{traceback.format_exc()}")
        state["errors"].append(msg)
    compile_summary_report(state)

    # ------------------------------------------------------------------
    # STAGE 1: Out-of-Sample Unseen Dev Probe (`ocrvqa[800:844]`, n=44)
    # ------------------------------------------------------------------
    state["stage"] = "STAGE_1_UNSEEN_PROBE"
    probe_summary = run_stage1_unseen_probe()
    gate = probe_summary["decision_gate"]
    state["stage1_gate"] = gate
    compile_summary_report(state)

    if gate["verdict"] in ("STOP", "INSUFFICIENT_COVERAGE"):
        log(f"[HALTED BY STAGE 1 UNSEEN PROBE GATE] verdict={gate['verdict']} reasons={gate['reasons']}")
        ray_clean()
        return

    shuf_mode = gate.get("shuffled_mode") or "v4_coop_mars_shuffled"

    # ------------------------------------------------------------------
    # STAGE 2: Primary 5-Arm Controlled 24-Step RL Duel (Seed 42, V=4)
    # ------------------------------------------------------------------
    state["stage"] = "STAGE_2_OCRVQA_SEED42_5ARM"
    stage2_arms = [
        ("ocrvqa_s42_grpo", "ocrvqa_wellposed_v4_train764", 4, "none", 42),
        ("ocrvqa_s42_mars_uniform", "ocrvqa_wellposed_v4_train764", 4, "v4_mars_uniform", 42),
        ("ocrvqa_s42_v4_solo_mars", "ocrvqa_wellposed_v4_train764", 4, "v4_solo_mars", 42),
        ("ocrvqa_s42_v4_coop_mars", "ocrvqa_wellposed_v4_train764", 4, "v4_coop_mars", 42),
        (f"ocrvqa_s42_{shuf_mode}", "ocrvqa_wellposed_v4_train764", 4, shuf_mode, 42),
    ]

    # ------------------------------------------------------------------
    # STAGE 3: Independent Seed 2027 Core 3-Arm Verification (V=4)
    # ------------------------------------------------------------------
    stage3_arms = [
        ("ocrvqa_s2027_mars_uniform", "ocrvqa_wellposed_v4_train764", 4, "v4_mars_uniform", 2027),
        ("ocrvqa_s2027_v4_solo_mars", "ocrvqa_wellposed_v4_train764", 4, "v4_solo_mars", 2027),
        ("ocrvqa_s2027_v4_coop_mars", "ocrvqa_wellposed_v4_train764", 4, "v4_coop_mars", 2027),
    ]

    for stage_tag, arm_list in [("STAGE_2", stage2_arms), ("STAGE_3", stage3_arms)]:
        state["stage"] = stage_tag
        for exp_name, ds_sub, n_img, amode, sd in arm_list:
            rem_m = minutes_remaining(deadline_dt)
            if rem_m < args.min_buffer_minutes:
                log(f"[DEADLINE GUARD] Only {rem_m:.1f}m left (< {args.min_buffer_minutes}m) before {args.deadline}; stopping cleanly.")
                compile_summary_report(state)
                ray_clean()
                return
            try:
                run_arm(
                    exp_name=exp_name,
                    ds_sub=ds_sub,
                    num_image=n_img,
                    anchor_mode=amode,
                    total_steps=args.steps,
                    save_freq=args.steps,
                    seed=sd,
                )
            except Exception as e:
                msg = f"{stage_tag} {exp_name} failed: {e}"
                log(f"[ARM ERROR] {msg}\n{traceback.format_exc()}")
                state["errors"].append(msg)
                ray_clean()
            compile_summary_report(state)

    # ------------------------------------------------------------------
    # STAGE 4: Native 6-Camera `NuScenes` (`V=6`) 1-Batch Smoke + 4-Arm Duel
    # ------------------------------------------------------------------
    state["stage"] = "STAGE_4_NUSCENES_V6"
    if minutes_remaining(deadline_dt) >= args.min_buffer_minutes + 10.0:
        nus_smoke_ok = False
        try:
            smoke_nus = verify_live_1batch_smoke("nuscenes", 6)
            state["nuscenes_smoke"] = smoke_nus
            nus_smoke_ok = True
        except Exception as e:
            msg = f"Stage 4 NuScenes V=6 1-batch smoke failed: {e}"
            log(f"[STAGE 4 SMOKE ERROR] {msg}\n{traceback.format_exc()}")
            state["errors"].append(msg)
            ray_clean()

        if nus_smoke_ok:
            stage4_arms = [
                ("nuscenes_s42_grpo", "nuscenes", 6, "none", 42),
                ("nuscenes_s42_mars_uniform", "nuscenes", 6, "v4_mars_uniform", 42),
                ("nuscenes_s42_v4_solo_mars", "nuscenes", 6, "v4_solo_mars", 42),
                ("nuscenes_s42_v4_coop_mars", "nuscenes", 6, "v4_coop_mars", 42),
            ]
            for exp_name, ds_sub, n_img, amode, sd in stage4_arms:
                rem_m = minutes_remaining(deadline_dt)
                if rem_m < args.min_buffer_minutes:
                    log(f"[DEADLINE GUARD] Only {rem_m:.1f}m left (< {args.min_buffer_minutes}m) before {args.deadline}; stopping cleanly.")
                    break
                try:
                    run_arm(
                        exp_name=exp_name,
                        ds_sub=ds_sub,
                        num_image=n_img,
                        anchor_mode=amode,
                        total_steps=args.steps,
                        save_freq=args.steps,
                        seed=sd,
                    )
                except Exception as e:
                    msg = f"STAGE_4 {exp_name} failed: {e}"
                    log(f"[ARM ERROR] {msg}\n{traceback.format_exc()}")
                    state["errors"].append(msg)
                    ray_clean()
                compile_summary_report(state)

    state["stage"] = "COMPLETED_ALL"
    compile_summary_report(state)
    ray_clean()
    shutil.rmtree(LOCAL_CKPT_ROOT, ignore_errors=True)
    log("=== V4.2 17-HOUR OVERNIGHT PIPELINE FINISHED CLEANLY ===")


if __name__ == "__main__":
    main()
