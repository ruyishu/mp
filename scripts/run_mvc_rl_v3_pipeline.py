#!/usr/bin/env python3
"""
Master ICML/ACL Experimental Pipeline v3 (MVC-RL: Incomplete & Compactness-Weighted Multi-View Consensus RL).
Check-in Milestones:
  - By 2026-11-30 12:00 CST:
      * Batch 1: Core 3 VQA MVC-RL models (SpatialQA + V=2..6 curve, OCR-VQA 100/73, nuScenes full 16 steps)
                 compared side-by-side against all 12 pre-completed matched baselines!
      * Batch 2: Full LLVIP (3,463 items, RGB+IR Grounding) — CoT_SFT_Native + 5 RL methods!
      * Batch 3: Zero-shot General Multi-Image Benchmarks (MUIRBench, BLINK, Mantis, MMStar)
                 + Haystack V=2..8 Scaling + Sensor Degradation (Gaussian Noise, Blur, Occlusion)!
  - By 2026-11-30 18:00 CST:
      * Batch 4a: Table 4 Ablations (w/o chance calibration, m=1/2/3/4 + GPU VRAM & Wall-clock overhead)
      * Batch 4b: Table 3a Plug-and-Play across RL Backbones (Standard GRPO vs GRPO+MARS vs GRPO+MVC-RL)
  - By 2026-11-30 23:00 CST:
      * Batch 4c: Table 3b Multi-Seed Statistical Significance (Seeds 42, 2027, 3407 -> Mean +/- Std)
      * Batch 4d: Automatic View-Weight Distribution Summary (Figure 3b statistics)
"""
import datetime
import glob
import json
import numpy as np
import os
import re
import shutil
import subprocess
import time

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
PY = "/tmp/mp_env/bin/python"
RAY_BIN = "/tmp/mp_env/bin/ray"
BASE_MODEL = f"{MP}/models/Qwen2.5-VL-3B-Instruct"
COT_SFT_MODEL = f"{MP}/runs_ema/cot_sft/hf_model"
COT_SFT_LLVIP_MODEL = f"{MP}/runs_ema/cot_sft_llvip/hf_model"

RUNS_V2 = f"{MP}/runs_ema"
RUNS_V3 = f"{MP}/runs_v3"
LOCAL_CKPT_ROOT = "/tmp/mp_ckpts_v3"

MAIN_V3_MD = f"{MP}/RESULTS_V3_MAIN.md"
STRESS_V3_MD = f"{MP}/RESULTS_V3_GENERAL_AND_STRESS.md"
ABL_V3_MD = f"{MP}/RESULTS_V3_ABLATION_AND_SCALE.md"

# Generous safety deadline (2026-12-01 02:00 CST) so 12:00 / 18:00 / 23:00 check-ins run non-stop
HARD_DEADLINE_TS = datetime.datetime(2026, 12, 1, 2, 0, 0).timestamp()

BENCHMARKS = {
    "spatialqa": {
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/vqa.py",
        "eval_json": f"{MARS}/data/questions/spatialqa_eval.json",
        "pred_type": "vqa",
        "train_max_pixels": 602112,
        "eval_max_pixels": 1003520,
        "max_prompt_length": 4096,
        "skip_union_eval": False,
    },
    "nuscenes": {
        "num_image": 6,
        "reward_script": f"{MARS}/verl/utils/reward_score/vqa.py",
        "eval_json": f"{MARS}/data/questions/nuscenes_eval.json",
        "pred_type": "vqa",
        "train_max_pixels": 401408,
        "eval_max_pixels": 1003520,
        "max_prompt_length": 6144,
        "skip_union_eval": False,
    },
    "ocrvqa": {
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/vqa.py",
        "eval_json": f"{MARS}/data/questions/OCR-VQA_100_eval.json",
        "eval_json_73": f"{MARS}/data/questions/OCR-VQA_eval.json",
        "pred_type": "vqa",
        "train_max_pixels": 602112,
        "eval_max_pixels": 1003520,
        "max_prompt_length": 4096,
        "skip_union_eval": False,
    },
    "llvip": {
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/grounding.py",
        "eval_json": f"{MARS}/data/questions/llvip_eval.json",
        "pred_type": "grounding",
        "train_max_pixels": 0,
        "eval_max_pixels": 0,
        "max_prompt_length": 6144,
        "skip_union_eval": True,
    },
}


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now_str()}] {msg}", flush=True)


def ray_clean():
    subprocess.run([RAY_BIN, "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)


def make_env(max_pixels=0, weight_log_path=None):
    env = os.environ.copy()
    env["PATH"] = f"/tmp/mp_env/bin:{env.get('PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["HF_HOME"] = "/tmp/hf_cache"
    env["HF_DATASETS_CACHE"] = "/tmp/hf_cache/datasets"
    env["WANDB_DIR"] = "/tmp/wandb"
    env["WANDB_MODE"] = "offline"
    env["HYDRA_FULL_ERROR"] = "1"
    env["OTEL_SDK_DISABLED"] = "true"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["PYTHONPATH"] = f"{MARS}:{env.get('PYTHONPATH', '')}"
    if max_pixels and max_pixels > 0:
        env["MAX_PIXELS"] = str(max_pixels)
    else:
        env.pop("MAX_PIXELS", None)
    if weight_log_path:
        env["MVC_WEIGHT_LOG_PATH"] = weight_log_path
    else:
        env.pop("MVC_WEIGHT_LOG_PATH", None)
    return env


def run_until(cmd, cwd, env, log_path, deadline_ts=HARD_DEADLINE_TS):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== START {now_str()} ===\nCMD: {' '.join(cmd)}\n\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            if time.time() >= deadline_ts:
                log(f"DEADLINE REACHED! Stopping PID {proc.pid}...")
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except Exception:
                    proc.terminate()
                time.sleep(8)
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        proc.kill()
                ray_clean()
                return -999
            time.sleep(10)
        return proc.returncode


def append_main_v3(method_name, anchor_mode, ds_tag, step_info, m, elapsed_min):
    need_hdr = not os.path.exists(MAIN_V3_MD)
    with open(MAIN_V3_MD, "a", encoding="utf-8") as f:
        if need_hdr:
            f.write("# MVC-RL (v3) Main Results — Table 1 Unified Leaderboard (Qwen2.5-VL-3B)\n\n")
            f.write("> Pre-completed baselines from v2 (`Base`, `CoT_SFT`, `Vanilla`, `MARS`, `Hard Max`, `ASTERISM`, and `v2-Sym-EMA` ablation) are imported automatically for zero-waste side-by-side comparison.\n\n")
            f.write("| Time | Method | Mode | Benchmark | Step | Union (%) | Multi (%) | Per-Source Mono (%) | mIoU (U / M) | Note |\n")
            f.write("|---|---|---|---|---|---:|---:|---|---|---|\n")
        u_acc = f"{m['union_acc']:.2f}" if m.get("union_acc") is not None else "-"
        m_acc = f"{m['multi_acc']:.2f}" if m.get("multi_acc") is not None else "-"
        mono_s = " / ".join(f"{x:.1f}" for x in m.get("mono_source_accs", [])) or "-"
        if m.get("multi_miou") is not None:
            u_iou = f"{m['union_miou']:.2f}" if m.get("union_miou") is not None else "-"
            iou_s = f"{u_iou} / {m['multi_miou']:.2f}"
        else:
            iou_s = "-"
        f.write(f"| {now_str()} | `{method_name}` | `{anchor_mode}` | `{ds_tag}` | {step_info} | **{u_acc}** | **{m_acc}** | {mono_s} | {iou_s} | {elapsed_min} |\n")


def append_abl_v3(section_tag, hdr, sep, row):
    existing = open(ABL_V3_MD, "r", encoding="utf-8").read() if os.path.exists(ABL_V3_MD) else ""
    with open(ABL_V3_MD, "a", encoding="utf-8") as f:
        if not existing:
            f.write("# MVC-RL (v3) Ablation, Plug-and-Play GRPO/DAPO & Multi-Seed Results (Tables 3 & 4)\n\n")
        if f"## {section_tag}" not in existing:
            f.write(f"\n## {section_tag}\n\n{hdr}\n{sep}\n")
        f.write(row + "\n")


def bootstrap_v3_tables_from_v2():
    """Imports already-completed Base, CoT-SFT, and 12 RL baseline rows into RESULTS_V3_MAIN.md once."""
    if os.path.exists(MAIN_V3_MD):
        return
    imports = [
        ("Base_Qwen2.5-VL-3B", "base", "spatialqa", "0", f"{RUNS_V2}/base_qwen25vl3b/metrics_spatialqa.json", "reused"),
        ("Base_Qwen2.5-VL-3B", "base", "nuscenes", "0", f"{RUNS_V2}/base_qwen25vl3b/metrics_nuscenes.json", "reused"),
        ("Base_Qwen2.5-VL-3B", "base", "ocrvqa_100", "0", f"{RUNS_V2}/base_qwen25vl3b/metrics_ocrvqa_100.json", "reused"),
        ("Base_Qwen2.5-VL-3B", "base", "ocrvqa_73", "0", f"{RUNS_V2}/base_qwen25vl3b/metrics_ocrvqa_73.json", "reused"),
        ("Base_Qwen2.5-VL-3B", "base", "llvip", "0", f"{RUNS_V2}/base_qwen25vl3b/metrics_llvip.json", "reused"),
        ("CoT_SFT", "sft", "spatialqa", "2ep", f"{RUNS_V2}/cot_sft/metrics_spatialqa.json", "reused"),
        ("CoT_SFT", "sft", "nuscenes", "2ep", f"{RUNS_V2}/cot_sft/metrics_nuscenes.json", "reused"),
        ("CoT_SFT", "sft", "ocrvqa_100", "2ep", f"{RUNS_V2}/cot_sft/metrics_ocrvqa_100.json", "reused"),
        ("CoT_SFT", "sft", "ocrvqa_73", "2ep", f"{RUNS_V2}/cot_sft/metrics_ocrvqa_73.json", "reused"),
        # SpatialQA 4 baselines + v2-sym ablation
        ("vanilla_dapo_spatialqa", "none", "spatialqa", "step_32", f"{RUNS_V2}/vanilla_dapo_spatialqa/metrics_spatialqa.json", "reused-v2"),
        ("mars_mean_spatialqa", "mean", "spatialqa", "step_32", f"{RUNS_V2}/mars_mean_spatialqa/metrics_spatialqa.json", "reused-v2"),
        ("anchor_max_spatialqa", "max", "spatialqa", "step_32", f"{RUNS_V2}/anchor_max_spatialqa/metrics_spatialqa.json", "reused-v2"),
        ("asterism_spatialqa", "asterism", "spatialqa", "step_32", f"{RUNS_V2}/asterism_spatialqa/metrics_spatialqa.json", "reused-v2"),
        ("sym_ema_v2_spatialqa", "sym_ablation", "spatialqa", "step_32", f"{RUNS_V2}/ema_ours_spatialqa/metrics_spatialqa.json", "ablation(no-mask)"),
        # OCR-VQA 4 baselines + v2-sym ablation
        ("vanilla_dapo_ocrvqa", "none", "ocrvqa_100", "step_32", f"{RUNS_V2}/vanilla_dapo_ocrvqa/metrics_ocrvqa_100.json", "reused-v2"),
        ("vanilla_dapo_ocrvqa", "none", "ocrvqa_73", "step_32", f"{RUNS_V2}/vanilla_dapo_ocrvqa/metrics_ocrvqa_73.json", "reused-v2"),
        ("mars_mean_ocrvqa", "mean", "ocrvqa_100", "step_32", f"{RUNS_V2}/mars_mean_ocrvqa/metrics_ocrvqa_100.json", "reused-v2"),
        ("mars_mean_ocrvqa", "mean", "ocrvqa_73", "step_32", f"{RUNS_V2}/mars_mean_ocrvqa/metrics_ocrvqa_73.json", "reused-v2"),
        ("anchor_max_ocrvqa", "max", "ocrvqa_100", "step_32", f"{RUNS_V2}/anchor_max_ocrvqa/metrics_ocrvqa_100.json", "reused-v2"),
        ("anchor_max_ocrvqa", "max", "ocrvqa_73", "step_32", f"{RUNS_V2}/anchor_max_ocrvqa/metrics_ocrvqa_73.json", "reused-v2"),
        ("asterism_ocrvqa", "asterism", "ocrvqa_100", "step_32", f"{RUNS_V2}/asterism_ocrvqa/metrics_ocrvqa_100.json", "reused-v2"),
        ("asterism_ocrvqa", "asterism", "ocrvqa_73", "step_32", f"{RUNS_V2}/asterism_ocrvqa/metrics_ocrvqa_73.json", "reused-v2"),
        ("sym_ema_v2_ocrvqa", "sym_ablation", "ocrvqa_100", "step_32", f"{RUNS_V2}/ema_ours_ocrvqa/metrics_ocrvqa_100.json", "ablation(no-mask)"),
        ("sym_ema_v2_ocrvqa", "sym_ablation", "ocrvqa_73", "step_32", f"{RUNS_V2}/ema_ours_ocrvqa/metrics_ocrvqa_73.json", "ablation(no-mask)"),
        # nuScenes 4 baselines + v2-sym ablation
        ("vanilla_dapo_nuscenes", "none", "nuscenes", "step_16", f"{RUNS_V2}/vanilla_dapo_nuscenes/metrics_nuscenes.json", "reused-v2"),
        ("mars_mean_nuscenes", "mean", "nuscenes", "step_16", f"{RUNS_V2}/mars_mean_nuscenes/metrics_nuscenes.json", "reused-v2"),
        ("anchor_max_nuscenes", "max", "nuscenes", "step_16", f"{RUNS_V2}/anchor_max_nuscenes/metrics_nuscenes.json", "reused-v2"),
        ("asterism_nuscenes", "asterism", "nuscenes", "step_16", f"{RUNS_V2}/asterism_nuscenes/metrics_nuscenes.json", "reused-v2"),
        ("sym_ema_v2_nuscenes", "sym_ablation", "nuscenes", "step_8", f"{RUNS_V2}/ema_ours_nuscenes/metrics_nuscenes.json", "ablation(no-mask)"),
    ]
    for m_name, mode, tag, st, fp, note in imports:
        if os.path.exists(fp):
            append_main_v3(m_name, mode, tag, st, json.load(open(fp)), note)

    # Also import existing SpatialQA V=2..6 distractor curves into STRESS_V3_MD
    for m_name, mode, sub in [
        ("Base_Qwen2.5-VL-3B", "base", "base_qwen25vl3b"),
        ("CoT_SFT", "sft", "cot_sft"),
        ("vanilla_dapo_spatialqa", "none", "vanilla_dapo_spatialqa"),
        ("mars_mean_spatialqa", "mean", "mars_mean_spatialqa"),
        ("anchor_max_spatialqa", "max", "anchor_max_spatialqa"),
        ("asterism_spatialqa", "asterism", "asterism_spatialqa"),
        ("sym_ema_v2_spatialqa", "sym_ablation", "ema_ours_spatialqa"),
    ]:
        cfp = f"{RUNS_V2}/{sub}/distractor_curve_done.json"
        if os.path.exists(cfp):
            sc = json.load(open(cfp))
            v2, v3, v4, v6 = sc.get("V2", 0), sc.get("V3", 0), sc.get("V4", 0), sc.get("V6", 0)
            existing = open(STRESS_V3_MD, "r", encoding="utf-8").read() if os.path.exists(STRESS_V3_MD) else ""
            with open(STRESS_V3_MD, "a", encoding="utf-8") as f:
                if not existing:
                    f.write("# MVC-RL (v3) Generalization & Stress-Test Results (Table 2 & Figure 2)\n\n")
                sec = "## Figure 2a-1: SpatialQA Blind-View Injection Curve (V=2 -> 3 -> 4 -> 6)"
                if sec not in (open(STRESS_V3_MD, "r", encoding="utf-8").read()):
                    f.write(f"\n{sec}\n\n| Time | Method | Mode | V=2 | V=3 (+1) | V=4 (+2) | V=6 (+4) | Delta (V2->V6) |\n|---|---|---|---:|---:|---:|---:|---:|\n")
                f.write(f"| {now_str()} | `{m_name}` | `{mode}` | **{v2:.2f}** | **{v3:.2f}** | **{v4:.2f}** | **{v6:.2f}** | {v6-v2:+.2f} |\n")


def eval_single(model_path, q_json, tag, pred_type, max_pixels, out_dir, method_name, anchor_mode, step_info, append_cot=True, skip_union=False, write_main=True):
    metrics_file = os.path.join(out_dir, f"metrics_{tag}.json")
    if os.path.exists(metrics_file):
        log(f"[SKIP EVAL] {method_name} on {tag} already exists.")
        return json.load(open(metrics_file))
    t0 = time.time()
    eval_log = os.path.join(out_dir, f"eval_{tag}.log")
    max_new_tok = "512" if pred_type == "grounding" else ("768" if append_cot else "512")
    cmd = [
        PY, f"{MP}/scripts/eval_rigorous.py",
        "--model_path", model_path,
        "--question_path", q_json,
        "--output_dir", out_dir,
        "--tag", tag,
        "--pred_type", pred_type,
        "--miou_threshold", "0.5",
        "--max_pixels", str(max_pixels),
        "--max_new_tokens", max_new_tok,
    ]
    if append_cot:
        cmd.append("--append_cot_prompt")
    if skip_union:
        cmd.append("--skip_union")
    log(f"[EVAL] {method_name} ({anchor_mode}) on {tag}")
    rc = run_until(cmd, MARS, make_env(max_pixels), eval_log)
    if rc != 0 or not os.path.exists(metrics_file):
        log(f"[EVAL ERR] rc={rc} for {method_name} on {tag}")
        return None
    m = json.load(open(metrics_file))
    if write_main:
        append_main_v3(method_name, anchor_mode, tag, step_info, m, f"{(time.time()-t0)/60.0:.1f}m")
    log(f"[EVAL DONE] {method_name} / {tag}: Union={m.get('union_acc')}% Multi={m.get('multi_acc')}%")
    return m


def run_spatialqa_curve(model_path, out_dir, method_name, anchor_mode):
    done_fp = os.path.join(out_dir, "distractor_curve_done.json")
    if os.path.exists(done_fp):
        return json.load(open(done_fp))
    scores = {}
    m2 = eval_single(model_path, f"{MARS}/data/questions/spatialqa_eval.json", "spatialqa", "vqa", 1003520, out_dir, method_name, anchor_mode, "curve", True, False, False)
    scores["V2"] = m2["multi_acc"] if m2 else 0.0
    for v in [3, 4, 6]:
        mv = eval_single(model_path, f"{MARS}/data/questions/spatialqa_v{v}_eval.json", f"spatialqa_v{v}", "vqa", 602112, out_dir, method_name, anchor_mode, "curve", True, True, False)
        scores[f"V{v}"] = mv["multi_acc"] if mv else 0.0
    with open(done_fp, "w") as f:
        json.dump(scores, f, indent=2)
    with open(STRESS_V3_MD, "a", encoding="utf-8") as f:
        v2, v3, v4, v6 = scores["V2"], scores["V3"], scores["V4"], scores["V6"]
        f.write(f"| {now_str()} | `{method_name}` | `{anchor_mode}` | **{v2:.2f}** | **{v3:.2f}** | **{v4:.2f}** | **{v6:.2f}** | {v6-v2:+.2f} |\n")
    return scores


def find_latest_step_dir(ckpt_dir):
    txt_tracker = os.path.join(ckpt_dir, "latest_checkpointed_iteration.txt")
    if os.path.exists(txt_tracker):
        st = open(txt_tracker).read().strip()
        cand = os.path.join(ckpt_dir, f"global_step_{st}")
        if os.path.isdir(os.path.join(cand, "actor")):
            return cand, int(st)
    cands = [p for p in glob.glob(os.path.join(ckpt_dir, "global_step_*")) if os.path.isdir(os.path.join(p, "actor"))]
    if not cands:
        return None, 0
    cands.sort(key=lambda p: int(p.split("global_step_")[-1]))
    return cands[-1], int(cands[-1].split("global_step_")[-1])


def merge_fsdp_to_hf(actor_ckpt_dir, target_hf_dir, log_path):
    src_hf_dir = os.path.join(actor_ckpt_dir, "huggingface")
    cmd = [PY, f"{MARS}/scripts/model_merger.py", "--backend", "fsdp", "--local_dir", actor_ckpt_dir, "--hf_model_path", src_hf_dir]
    rc = run_until(cmd, MARS, make_env(0), log_path)
    if rc != 0:
        return rc
    for extra_fn in ["preprocessor_config.json", "chat_template.json", "video_preprocessor_config.json"]:
        s, d = os.path.join(BASE_MODEL, extra_fn), os.path.join(src_hf_dir, extra_fn)
        if os.path.isfile(s) and not os.path.isfile(d):
            shutil.copy2(s, d)
    shutil.rmtree(target_hf_dir, ignore_errors=True)
    shutil.copytree(src_hf_dir, target_hf_dir)
    return 0


def build_rl_cmd(exp_name, ds, anchor_mode, total_steps, save_freq, local_ckpt_dir, seed=42, mono_override=None, rl_backbone="dapo"):
    b = BENCHMARKS[ds]
    enable_mars = anchor_mode != "none"
    if mono_override is not None:
        mono_samples = int(mono_override)
    elif anchor_mode in ("mvc", "mvc_nocal", "evidential"):
        mono_samples = 2 if ds in ("nuscenes", "llvip") else 3
    else:
        mono_samples = 1

    model_init_path = COT_SFT_LLVIP_MODEL if (ds == "llvip" and os.path.isdir(COT_SFT_LLVIP_MODEL)) else (COT_SFT_MODEL if os.path.isdir(COT_SFT_MODEL) else BASE_MODEL)
    max_resp_len = 512 if ds == "llvip" else 768

    # Exact GRPO vs DAPO settings
    is_dapo = (rl_backbone == "dapo")
    clip_high = 0.28 if is_dapo else 0.20
    fg_enable = True if is_dapo else False
    overlong_enable = True if is_dapo else False

    return [
        PY, "-m", "recipe.dapo.main_dapo",
        f"data.train_files={MP}/data/MARS/rl_data_ema/{ds}/train.parquet",
        f"data.val_files={MP}/data/MARS/rl_data_ema/{ds}/test.parquet",
        f"data.seed={seed}",
        "ray_init.num_cpus=16",
        "data.prompt_key=prompt",
        "data.truncation=error",
        f"data.max_prompt_length={b['max_prompt_length']}",
        f"data.max_response_length={max_resp_len}",
        "data.image_key=images",
        f"data.num_image={b['num_image']}",
        "data.dataloader_num_workers=4",
        "data.gen_batch_size=16",
        "data.train_batch_size=16",
        "actor_rollout_ref.rollout.n=8",
        "algorithm.adv_estimator=grpo",
        f"algorithm.enable_mars={enable_mars}",
        f"algorithm.anchor_mode={anchor_mode}",
        f"algorithm.mono_samples={mono_samples}",
        "algorithm.enable_deadlock_rescue=False",
        "algorithm.use_kl_in_reward=False",
        "algorithm.kl_ctrl.kl_coef=0.005",
        f"algorithm.filter_groups.enable={fg_enable}",
        "algorithm.filter_groups.max_num_gen_batches=3",
        "algorithm.filter_groups.metric=seq_reward",
        "actor_rollout_ref.actor.use_kl_loss=True",
        "actor_rollout_ref.actor.kl_loss_coef=0.005",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.entropy_from_logits_with_chunking=True",
        "actor_rollout_ref.actor.entropy_checkpointing=True",
        "actor_rollout_ref.actor.clip_ratio_low=0.2",
        f"actor_rollout_ref.actor.clip_ratio_high={clip_high}",
        "actor_rollout_ref.actor.clip_ratio_c=10.0",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True",
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240",
        "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=14336",
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=14336",
        f"actor_rollout_ref.model.path={model_init_path}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.optim.lr_warmup_steps=4",
        "actor_rollout_ref.actor.optim.weight_decay=0.05",
        "actor_rollout_ref.actor.ppo_mini_batch_size=16",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
        "actor_rollout_ref.actor.entropy_coeff=0",
        "actor_rollout_ref.actor.grad_clip=1.0",
        "actor_rollout_ref.actor.loss_agg_mode=token-mean",
        "actor_rollout_ref.actor.ulysses_sequence_parallel_size=1",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.limit_images={b['num_image']}",
        "actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.65",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout.enable_chunked_prefill=True",
        "actor_rollout_ref.rollout.enforce_eager=True",
        "actor_rollout_ref.rollout.free_cache_engine=True",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8",
        "actor_rollout_ref.rollout.max_num_batched_tokens=16384",
        "actor_rollout_ref.rollout.temperature=1.0",
        "actor_rollout_ref.rollout.top_p=0.9",
        "actor_rollout_ref.rollout.top_k=-1",
        "actor_rollout_ref.rollout.val_kwargs.temperature=1.0",
        "actor_rollout_ref.rollout.val_kwargs.top_p=0.7",
        "actor_rollout_ref.rollout.val_kwargs.top_k=-1",
        "actor_rollout_ref.rollout.val_kwargs.do_sample=True",
        "actor_rollout_ref.rollout.val_kwargs.n=1",
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        "actor_rollout_ref.ref.ulysses_sequence_parallel_size=1",
        "actor_rollout_ref.actor.fsdp_config.fsdp_size=-1",
        f"reward_model.overlong_buffer.enable={overlong_enable}",
        "reward_model.overlong_buffer.len=256",
        "reward_model.overlong_buffer.penalty_factor=1.0",
        f"custom_reward_function.path={b['reward_script']}",
        "custom_reward_function.name=compute_score",
        "trainer.critic_warmup=0",
        'trainer.logger=["console","wandb"]',
        "trainer.project_name=MVC_RL_V3",
        f"trainer.experiment_name={exp_name}",
        f"trainer.default_local_dir={local_ckpt_dir}",
        "trainer.max_actor_ckpt_to_keep=1",
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
        "trainer.val_before_train=False",
        "trainer.test_freq=1000",
        f"trainer.save_freq={save_freq}",
        "trainer.total_epochs=6",
        f"trainer.total_training_steps={total_steps}",
    ]


def run_rl_and_eval(exp_name, ds, anchor_mode, total_steps, save_freq, seed=42, mono_override=None, rl_backbone="dapo", write_main=True, run_curve=False):
    b = BENCHMARKS[ds]
    out_dir = os.path.join(RUNS_V3, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    primary_tag = "ocrvqa_100" if ds == "ocrvqa" else ds

    if os.path.exists(os.path.join(out_dir, f"metrics_{primary_tag}.json")):
        log(f"[SKIP RL] {exp_name} already completed.")
        m1 = json.load(open(os.path.join(out_dir, f"metrics_{primary_tag}.json")))
        m2 = json.load(open(os.path.join(out_dir, "metrics_ocrvqa_73.json"))) if (ds == "ocrvqa" and os.path.exists(os.path.join(out_dir, "metrics_ocrvqa_73.json"))) else None
        return m1, m2, 0.0

    if time.time() >= HARD_DEADLINE_TS - 600:
        return None, None, 0.0

    ray_clean()
    local_ckpt_dir = os.path.join(LOCAL_CKPT_ROOT, exp_name)
    shutil.rmtree(local_ckpt_dir, ignore_errors=True)
    os.makedirs(local_ckpt_dir, exist_ok=True)
    train_log = os.path.join(out_dir, "train.log")
    w_log = os.path.join(out_dir, "mvc_view_weights.jsonl") if anchor_mode.startswith("mvc") else None

    cmd = build_rl_cmd(exp_name, ds, anchor_mode, total_steps, save_freq, local_ckpt_dir, seed=seed, mono_override=mono_override, rl_backbone=rl_backbone)
    t0 = time.time()
    log(f"[TRAIN START] {exp_name} (ds={ds}, mode={anchor_mode}, backbone={rl_backbone}, steps={total_steps}, seed={seed})")
    rc = run_until(cmd, MARS, make_env(b["train_max_pixels"], w_log), train_log)
    ray_clean()
    train_min = (time.time() - t0) / 60.0
    log(f"[TRAIN END] {exp_name} rc={rc} in {train_min:.1f}m")

    step_dir, step_num = find_latest_step_dir(local_ckpt_dir)
    if not step_dir:
        log(f"[ERR] No checkpoint saved for {exp_name}!")
        return None, None, train_min

    hf_dir = os.path.join(out_dir, "hf_model")
    if merge_fsdp_to_hf(os.path.join(step_dir, "actor"), hf_dir, os.path.join(out_dir, "merge.log")) != 0:
        log(f"[ERR] Merge failed for {exp_name}!")
        return None, None, train_min
    shutil.rmtree(local_ckpt_dir, ignore_errors=True)

    m1 = eval_single(hf_dir, b["eval_json"], primary_tag, b["pred_type"], b["eval_max_pixels"], out_dir, exp_name, anchor_mode, f"step_{step_num} ({train_min:.0f}m)", True, b["skip_union_eval"], write_main)
    m2 = None
    if ds == "ocrvqa":
        m2 = eval_single(hf_dir, b["eval_json_73"], "ocrvqa_73", "vqa", b["eval_max_pixels"], out_dir, exp_name, anchor_mode, f"step_{step_num} ({train_min:.0f}m)", True, False, write_main)
    if run_curve:
        run_spatialqa_curve(hf_dir, out_dir, exp_name, anchor_mode)
    return m1, m2, train_min


def summarize_weight_distributions():
    """Summarizes logged MVC view weights (Clear Observing Views vs Missing/Empty Views vs Low-Consistency Guess Views) for Figure 3b."""
    w_files = glob.glob(f"{RUNS_V3}/mvc_rl_*/mvc_view_weights.jsonl")
    clear_w, guess_w, empty_w = [], [], []
    for wf in w_files:
        for line in open(wf, "r", encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            for vr in rec.get("view_records", []):
                w = float(vr.get("norm_w", 0.0))
                if vr["a_bar"] <= 0.02:
                    empty_w.append(w)
                elif vr["gamma"] < 0.5 or vr["c_tilde"] < 0.25:
                    guess_w.append(w)
                else:
                    clear_w.append(w)
    stats = {
        "clear_informative_views": {"count": len(clear_w), "mean_weight": round(float(np.mean(clear_w)), 4) if clear_w else 0.0},
        "lucky_or_scattered_views": {"count": len(guess_w), "mean_weight": round(float(np.mean(guess_w)), 4) if guess_w else 0.0},
        "missing_empty_views": {"count": len(empty_w), "mean_weight": round(float(np.mean(empty_w)), 4) if empty_w else 0.0},
    }
    with open(f"{RUNS_V3}/figure3b_weight_distribution.json", "w") as f:
        json.dump(stats, f, indent=2)
    append_abl_v3(
        "Figure 3b: Empirical MVC View-Weight Distribution Across View Categories",
        "| Category | Count | Mean Assigned Weight | Interpretation |",
        "|---|---:|---:|---|",
        f"| Clear Informative Views | {stats['clear_informative_views']['count']} | **{stats['clear_informative_views']['mean_weight']:.4f}** | High cluster compactness & target observed |\n"
        f"| Scattered / Lucky-Guess Views | {stats['lucky_or_scattered_views']['count']} | **{stats['lucky_or_scattered_views']['mean_weight']:.4f}** | Suppressed by intra-view scatter & chance calibration |\n"
        f"| Empty / Blind Missing Views | {stats['missing_empty_views']['count']} | **{stats['missing_empty_views']['mean_weight']:.4f}** | Strictly masked (0 dilution, 0 opposing vote) |",
    )


def main():
    os.makedirs(RUNS_V3, exist_ok=True)
    os.makedirs(LOCAL_CKPT_ROOT, exist_ok=True)
    log("=== MVC-RL (V3) COMPLETE ICML/ACL EXPERIMENTAL PIPELINE STARTED ===")
    bootstrap_v3_tables_from_v2()

    # =========================================================================
    # BATCH 1 (~4.0h): Core 3 VQA MVC-RL (v3) Models (Reusing all 12 v2 baselines!)
    # =========================================================================
    log("=== [BATCH 1] Running Core 3 VQA MVC-RL (v3) Models ===")
    run_rl_and_eval("mvc_rl_v3_spatialqa", "spatialqa", "mvc", total_steps=24, save_freq=8, seed=42, run_curve=True)
    run_rl_and_eval("mvc_rl_v3_ocrvqa", "ocrvqa", "mvc", total_steps=32, save_freq=8, seed=42)
    run_rl_and_eval("mvc_rl_v3_nuscenes", "nuscenes", "mvc", total_steps=16, save_freq=8, seed=42)
    summarize_weight_distributions()

    # =========================================================================
    # BATCH 2 (~6.2h): Complete LLVIP (3,463 items, RGB+Infrared Grounding)
    # =========================================================================
    log("=== [BATCH 2] Running LLVIP (3,463-item RGB+IR Grounding) Complete 5-Way Suite ===")
    if os.path.isdir(COT_SFT_LLVIP_MODEL):
        eval_single(COT_SFT_LLVIP_MODEL, BENCHMARKS["llvip"]["eval_json"], "llvip", "grounding", 0, f"{RUNS_V3}/cot_sft_llvip", "CoT_SFT_Native", "sft", "1ep", True, True, True)
    for mode, label in [
        ("none", "vanilla_dapo_llvip"),
        ("mean", "mars_mean_llvip"),
        ("max", "anchor_max_llvip"),
        ("asterism", "asterism_llvip"),
        ("mvc", "mvc_rl_v3_llvip"),
    ]:
        run_rl_and_eval(label, "llvip", mode, total_steps=20, save_freq=10, seed=42)
    summarize_weight_distributions()

    # =========================================================================
    # BATCH 3 (~1.5h, 0 Training!): Table 2 General Benchmarks + Fig 2 Stress Tests
    # =========================================================================
    log("=== [BATCH 3] Zero-Shot General Multi-Image Benchmarks & Sensor Degradation Stress Tests ===")
    stress_models = [
        ("Base_Qwen2.5-VL-3B", BASE_MODEL, False, f"{RUNS_V3}/stress_base"),
        ("Vanilla_DAPO", f"{RUNS_V2}/vanilla_dapo_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_vanilla"),
        ("MARS_Mean", f"{RUNS_V2}/mars_mean_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_mars"),
        ("Hard_Max", f"{RUNS_V2}/anchor_max_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_max"),
        ("ASTERISM", f"{RUNS_V2}/asterism_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_asterism"),
        ("MVC_RL_v3_Ours", f"{RUNS_V3}/mvc_rl_v3_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_mvc_ours"),
    ]
    for m_label, m_path, use_cot, s_out in stress_models:
        if os.path.isdir(m_path):
            cmd_s = [
                PY, f"{MP}/scripts/eval_general_and_stress_v3.py",
                "--model_path", m_path,
                "--method_name", m_label,
                "--out_dir", s_out,
                "--mode", "all",
            ]
            if use_cot:
                cmd_s.append("--append_cot")
            run_until(cmd_s, MARS, make_env(0), os.path.join(s_out, "stress_eval.log"))

    # Also evaluate nuScenes models directly on nuScenes Sensor Degradation for exact in-domain robustness!
    for m_label, m_path, s_out in [
        ("Vanilla_DAPO_nuScenes", f"{RUNS_V2}/vanilla_dapo_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_vanilla"),
        ("MARS_Mean_nuScenes", f"{RUNS_V2}/mars_mean_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_mars"),
        ("Hard_Max_nuScenes", f"{RUNS_V2}/anchor_max_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_max"),
        ("MVC_RL_v3_nuScenes", f"{RUNS_V3}/mvc_rl_v3_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_mvc"),
    ]:
        if os.path.isdir(m_path):
            cmd_d = [
                PY, f"{MP}/scripts/eval_general_and_stress_v3.py",
                "--model_path", m_path,
                "--method_name", m_label,
                "--out_dir", s_out,
                "--mode", "degradation",
                "--append_cot",
            ]
            run_until(cmd_d, MARS, make_env(0), os.path.join(s_out, "deg_eval.log"))

    # =========================================================================
    # BATCH 4a (~3.2h): Table 4 Component & m-Sensitivity Ablations + Overhead
    # =========================================================================
    log("=== [BATCH 4a] Running Component & Mono-Rollout Count (m=1,2,4) Ablations ===")
    m100_nc, m73_nc, t_nc = run_rl_and_eval("abl_mvc_nocal_ocrvqa", "ocrvqa", "mvc_nocal", total_steps=32, save_freq=16, seed=42, write_main=False)
    if m100_nc:
        append_abl_v3(
            "Table 4a: MVC-RL Component Ablation on OCR-VQA",
            "| Variant | Missing-View Mask | Cluster Check | Chance Calib | OCR-VQA_100 (%) | OCR-VQA_73 (%) | Train (m) |",
            "|---|---|---|---|---:|---:|---:|",
            f"| `abl_mvc_nocal_ocrvqa` | Yes | Yes | No | **{m100_nc['multi_acc']:.2f}** | **{m73_nc['multi_acc'] if m73_nc else 0:.2f}** | {t_nc:.1f} |",
        )
    msp_nc, _, tsp_nc = run_rl_and_eval("abl_mvc_nocal_spatialqa", "spatialqa", "mvc_nocal", total_steps=24, save_freq=12, seed=42, write_main=False)
    if msp_nc:
        append_abl_v3(
            "Table 4a-2: MVC-RL Component Ablation on SpatialQA",
            "| Variant | SpatialQA Multi (%) | Union (%) | Train (m) |",
            "|---|---:|---:|---:|",
            f"| `abl_mvc_nocal_spatialqa` | **{msp_nc['multi_acc']:.2f}** | {msp_nc.get('union_acc', 0):.2f} | {tsp_nc:.1f} |",
        )

    for m_val in [1, 2, 4]:
        m100_m, m73_m, tm_m = run_rl_and_eval(f"abl_mvc_m{m_val}_ocrvqa", "ocrvqa", "mvc", total_steps=32, save_freq=16, seed=42, mono_override=m_val, write_main=False)
        if m100_m:
            append_abl_v3(
                "Table 4b: Sensitivity to Mono-Source Rollout Count m & Computational Overhead (OCR-VQA, 32 steps)",
                "| Mono Rollouts m | OCR-VQA_100 (%) | OCR-VQA_73 (%) | Wall-Clock Train (min) | Sec / Step |",
                "|---:|---:|---:|---:|---:|",
                f"| m = {m_val} | **{m100_m['multi_acc']:.2f}** | **{m73_m['multi_acc'] if m73_m else 0:.2f}** | {tm_m:.1f} | {tm_m*60/32:.1f}s |",
            )

    # =========================================================================
    # BATCH 4b (~3.5h): Table 3a Plug-and-Play Across RL Backbones (Standard GRPO)
    # =========================================================================
    log("=== [BATCH 4b] Running Standard GRPO Backbone Plug-and-Play Suite ===")
    for ds_g, st_g in [("ocrvqa", 32), ("spatialqa", 24)]:
        for mode_g, name_g in [("none", f"grpo_vanilla_{ds_g}"), ("mean", f"grpo_mars_{ds_g}"), ("mvc", f"grpo_mvc_rl_{ds_g}")]:
            mg1, mg2, t_g = run_rl_and_eval(name_g, ds_g, mode_g, total_steps=st_g, save_freq=st_g // 2, seed=42, rl_backbone="grpo", write_main=False)
            if mg1:
                extra_s = f" (73: **{mg2['multi_acc']:.2f}%**)" if mg2 else ""
                append_abl_v3(
                    "Table 3a: Plug-and-Play Generalization on Standard GRPO Backbone",
                    "| Experiment | Backbone | Anchor | Dataset | Multi (%) | Union (%) | Note |",
                    "|---|---|---|---|---:|---:|---|",
                    f"| `{name_g}` | `GRPO` | `{mode_g}` | `{ds_g}` | **{mg1['multi_acc']:.2f}** | {mg1.get('union_acc', 0):.2f} | {t_g:.1f}m{extra_s} |",
                )

    # =========================================================================
    # BATCH 4c (~4.5h): Table 3b Multi-Seed Statistical Significance (Seeds 2027, 3407)
    # =========================================================================
    log("=== [BATCH 4c] Running Multi-Seed Statistical Significance (Seeds 2027, 3407) ===")
    for sd in [2027, 3407]:
        for mode_s, base_lbl in [("mean", "mars_mean"), ("max", "anchor_max"), ("mvc", "mvc_rl_v3")]:
            exp_s = f"{base_lbl}_ocrvqa_s{sd}"
            ms1, ms2, ts = run_rl_and_eval(exp_s, "ocrvqa", mode_s, total_steps=32, save_freq=16, seed=sd, write_main=False)
            if ms1:
                append_abl_v3(
                    "Table 3b: Multi-Seed Statistical Significance (Seeds 42, 2027, 3407 on OCR-VQA)",
                    "| Experiment | Mode | Seed | OCR-VQA_100 (%) | OCR-VQA_73 (%) |",
                    "|---|---|---:|---:|---:|",
                    f"| `{exp_s}` | `{mode_s}` | {sd} | **{ms1['multi_acc']:.2f}** | **{ms2['multi_acc'] if ms2 else 0:.2f}** |",
                )

    # Bonus: Seed 2027 on SpatialQA if time remains
    for mode_s, base_lbl in [("mean", "mars_mean"), ("max", "anchor_max"), ("mvc", "mvc_rl_v3")]:
        if time.time() < HARD_DEADLINE_TS - 3600:
            exp_s = f"{base_lbl}_spatialqa_s2027"
            ms1, _, _ = run_rl_and_eval(exp_s, "spatialqa", mode_s, total_steps=24, save_freq=12, seed=2027, write_main=False)
            if ms1:
                append_abl_v3(
                    "Table 3c: Multi-Seed Statistical Significance on SpatialQA",
                    "| Experiment | Mode | Seed | SpatialQA Multi (%) | Union (%) |",
                    "|---|---|---:|---:|---:|",
                    f"| `{exp_s}` | `{mode_s}` | 2027 | **{ms1['multi_acc']:.2f}** | {ms1.get('union_acc', 0):.2f} |",
                )

    ray_clean()
    log("=== MVC-RL (V3) COMPLETE ICML/ACL EXPERIMENTAL PIPELINE FINISHED CLEANLY ===")


if __name__ == "__main__":
    import signal
    main()
