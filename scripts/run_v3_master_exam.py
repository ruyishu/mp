#!/usr/bin/env python3
"""
Clean 5-Hour MVC-RL (v3) Master Exam (16:35 -> 21:48 CST, Hard Stop <= 21:48 CST).
100% Pure, Mathematically Clean On-Policy MVC-RL (v3) — ZERO off-policy hacks!

Stage 1 (~16:35 -> ~17:50, 0 Training!):
  - Table 2 Zero-Shot General Multi-Image & Single-Image Benchmarks:
      MUIRBench (1,126) / BLINK / Mantis-Eval (217) / MMStar (500)
  - Figure 2a Controlled Haystack View-Scaling on OCR-VQA_100 (V=2 -> 4 -> 6 -> 8)
  - Figure 2b Physical Sensor Degradation (Clean / Gaussian Noise / Motion Blur / 50% Blackout)
      on both OCR-VQA models (nuscenes & spatialqa) and nuScenes-trained models!
  - Writes clean consolidated tables to MP/RESULTS_V3_MASTER_SUMMARY.md.

Stage 2 (~17:50 -> ~21:30, Fixed Batch=8, SaveFreq=5, TotalSteps=10 -> ZERO timeout loss!):
  - LLVIP (3,463-item Native 1280x1024 RGB+Infrared Night Grounding) Core 3-Way Suite:
      1) vanilla_dapo_llvip (none)
      2) mars_mean_llvip    (mean)
      3) mvc_rl_v3_llvip    (mvc — pure v3!)
      4) anchor_max_llvip   (max — bonus if before 20:25)
  - Strictly stops new training at 21:20, hard cleanup & ray stop at 21:48 (< 22:00 CST!).
"""
import datetime
import glob
import json
import os
import shutil
import signal
import subprocess
import time

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
PY = "/tmp/mp_env/bin/python"
RAY_BIN = "/tmp/mp_env/bin/ray"
BASE_MODEL = f"{MP}/models/Qwen2.5-VL-3B-Instruct"
COT_SFT_LLVIP_MODEL = f"{MP}/runs_ema/cot_sft_llvip/hf_model"
RUNS_V2 = f"{MP}/runs_ema"
RUNS_V3 = f"{MP}/runs_v3"
LOCAL_CKPT_ROOT = "/tmp/mp_ckpts_v3_exam"
MAIN_V3_MD = f"{MP}/RESULTS_V3_MAIN.md"
SUMMARY_MD = f"{MP}/RESULTS_V3_MASTER_SUMMARY.md"

TRAIN_DEADLINE_TS = datetime.datetime(2026, 11, 30, 21, 20, 0).timestamp()
HARD_DEADLINE_TS = datetime.datetime(2026, 11, 30, 21, 48, 0).timestamp()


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


def run_until(cmd, cwd, env, log_path, deadline_ts):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== START {now_str()} ===\nCMD: {' '.join(cmd)}\n\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            if time.time() >= deadline_ts:
                log(f"DEADLINE ({datetime.datetime.fromtimestamp(deadline_ts)}) REACHED! Stopping PID {proc.pid}...")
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


def write_clean_stress_summary(ocr_models, nus_models):
    lines = [f"# MVC-RL (v3) Master Exam Summary (Updated {now_str()})\n"]

    # Table 2: Zero-Shot General OOD
    lines.append("\n## Table 2: Zero-Shot General Multi-Image & Single-Image Benchmarks\n")
    lines.append("| Method | MUIRBench (1,126) | BLINK (Multi) | Mantis-Eval (217) | MMStar (500) | Overall Avg |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for lbl, _, _, out_d in ocr_models:
        fp = os.path.join(out_d, "v3_general_ood.json")
        if os.path.exists(fp):
            d = json.load(open(fp))
            f = lambda k: f"**{d[k]:.2f}**" if d.get(k) is not None else "-"
            lines.append(f"| `{lbl}` | {f('MUIRBench')} | {f('BLINK')} | {f('Mantis')} | {f('MMStar')} | {f('Avg')} |")

    # Fig 2a: Haystack V=2..8
    lines.append("\n## Figure 2a: Controlled Haystack Scaling on OCR-VQA_100 (V=2 -> 4 -> 6 -> 8)\n")
    lines.append("| Method | V=2 | V=4 (+2) | V=6 (+4) | V=8 (+6) | Drop (V8-V2) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for lbl, _, _, out_d in ocr_models:
        fp = os.path.join(out_d, "v3_haystack_scaling.json")
        if os.path.exists(fp):
            d = json.load(open(fp))
            lines.append(f"| `{lbl}` | **{d['V2']:.2f}** | **{d['V4']:.2f}** | **{d['V6']:.2f}** | **{d['V8']:.2f}** | {d['V8']-d['V2']:+.2f} |")

    # Fig 2b: Physical Sensor Degradation on nuScenes-trained models
    lines.append("\n## Figure 2b: Physical Sensor Degradation on nuScenes (50% Cameras Corrupted)\n")
    lines.append("| Method | Clean | Gaussian Noise | Motion Blur | Black Occlusion | Corrupt Avg |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for lbl, _, out_d in nus_models:
        fp = os.path.join(out_d, "v3_degradation_nuscenes.json")
        if os.path.exists(fp):
            d = json.load(open(fp))
            lines.append(f"| `{lbl}` | {d['clean']:.2f} | **{d['gaussian_noise']:.2f}** | **{d['motion_blur']:.2f}** | **{d['black_occlusion']:.2f}** | **{d['corrupt_avg']:.2f}** |")

    # Table 1d: LLVIP 3,463-item Grounding
    lines.append("\n## Table 1d: LLVIP (3,463-item Native 1280x1024 RGB+Infrared Grounding)\n")
    lines.append("| Method | Mode | Multi Acc@0.5 (%) | Multi mIoU (%) |")
    lines.append("|---|---|---:|---:|")
    for lbl, mode_s, out_d in [
        ("CoT_SFT_Native", "sft", f"{RUNS_V3}/cot_sft_llvip"),
        ("vanilla_dapo_llvip", "none", f"{RUNS_V3}/vanilla_dapo_llvip"),
        ("mars_mean_llvip", "mean", f"{RUNS_V3}/mars_mean_llvip"),
        ("mvc_rl_v3_llvip", "mvc", f"{RUNS_V3}/mvc_rl_v3_llvip"),
        ("anchor_max_llvip", "max", f"{RUNS_V3}/anchor_max_llvip"),
    ]:
        fp = os.path.join(out_d, "metrics_llvip.json")
        if os.path.exists(fp):
            m = json.load(open(fp))
            lines.append(f"| `{lbl}` | `{mode_s}` | **{m.get('multi_acc', 0):.2f}** | **{m.get('multi_miou', 0):.2f}** |")

    with open(SUMMARY_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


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
    rc = run_until(cmd, MARS, make_env(0), log_path, HARD_DEADLINE_TS)
    if rc != 0:
        return rc
    for extra_fn in ["preprocessor_config.json", "chat_template.json", "video_preprocessor_config.json"]:
        s, d = os.path.join(BASE_MODEL, extra_fn), os.path.join(src_hf_dir, extra_fn)
        if os.path.isfile(s) and not os.path.isfile(d):
            shutil.copy2(s, d)
    shutil.rmtree(target_hf_dir, ignore_errors=True)
    shutil.copytree(src_hf_dir, target_hf_dir)
    return 0


def run_llvip_rl(exp_name, anchor_mode, total_steps=10, save_freq=5):
    out_dir = os.path.join(RUNS_V3, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    metrics_fp = os.path.join(out_dir, "metrics_llvip.json")
    if os.path.exists(metrics_fp):
        log(f"[SKIP LLVIP] {exp_name} already completed.")
        return json.load(open(metrics_fp))
    if time.time() >= TRAIN_DEADLINE_TS - 1200:
        log(f"[STOP] Insufficient time before 21:20 train cutoff for {exp_name}.")
        return None

    ray_clean()
    local_ckpt_dir = os.path.join(LOCAL_CKPT_ROOT, exp_name)
    shutil.rmtree(local_ckpt_dir, ignore_errors=True)
    os.makedirs(local_ckpt_dir, exist_ok=True)
    train_log = os.path.join(out_dir, "train_b8.log")
    w_log = os.path.join(out_dir, "mvc_view_weights.jsonl") if anchor_mode == "mvc" else None

    enable_mars = anchor_mode != "none"
    mono_samples = 2 if anchor_mode == "mvc" else 1

    # Batch=8 (64 rollouts/step, ~3.8m/step -> 5 steps=19m, 10 steps=38m!), save_freq=5 -> ZERO timeout loss!
    cmd = [
        PY, "-m", "recipe.dapo.main_dapo",
        f"data.train_files={MP}/data/MARS/rl_data_ema/llvip/train.parquet",
        f"data.val_files={MP}/data/MARS/rl_data_ema/llvip/test.parquet",
        "data.seed=42",
        "ray_init.num_cpus=16",
        "data.prompt_key=prompt",
        "data.truncation=error",
        "data.max_prompt_length=6144",
        "data.max_response_length=512",
        "data.image_key=images",
        "data.num_image=2",
        "data.dataloader_num_workers=4",
        "data.gen_batch_size=8",
        "data.train_batch_size=8",
        "actor_rollout_ref.rollout.n=8",
        "algorithm.adv_estimator=grpo",
        f"algorithm.enable_mars={enable_mars}",
        f"algorithm.anchor_mode={anchor_mode}",
        f"algorithm.mono_samples={mono_samples}",
        "algorithm.enable_deadlock_rescue=False",
        "algorithm.use_kl_in_reward=False",
        "algorithm.kl_ctrl.kl_coef=0.005",
        "algorithm.filter_groups.enable=True",
        "algorithm.filter_groups.max_num_gen_batches=2",
        "algorithm.filter_groups.metric=seq_reward",
        "actor_rollout_ref.actor.use_kl_loss=True",
        "actor_rollout_ref.actor.kl_loss_coef=0.005",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.entropy_from_logits_with_chunking=True",
        "actor_rollout_ref.actor.entropy_checkpointing=True",
        "actor_rollout_ref.actor.clip_ratio_low=0.2",
        "actor_rollout_ref.actor.clip_ratio_high=0.28",
        "actor_rollout_ref.actor.clip_ratio_c=10.0",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True",
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240",
        "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=14336",
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=14336",
        f"actor_rollout_ref.model.path={COT_SFT_LLVIP_MODEL}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.optim.lr_warmup_steps=2",
        "actor_rollout_ref.actor.optim.weight_decay=0.05",
        "actor_rollout_ref.actor.ppo_mini_batch_size=8",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
        "actor_rollout_ref.actor.entropy_coeff=0",
        "actor_rollout_ref.actor.grad_clip=1.0",
        "actor_rollout_ref.actor.loss_agg_mode=token-mean",
        "actor_rollout_ref.actor.ulysses_sequence_parallel_size=1",
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.limit_images=2",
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
        "reward_model.overlong_buffer.enable=True",
        "reward_model.overlong_buffer.len=256",
        "reward_model.overlong_buffer.penalty_factor=1.0",
        f"custom_reward_function.path={MARS}/verl/utils/reward_score/grounding.py",
        "custom_reward_function.name=compute_score",
        "trainer.critic_warmup=0",
        'trainer.logger=["console","wandb"]',
        "trainer.project_name=MVC_RL_V3_EXAM",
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

    t0 = time.time()
    log(f"[LLVIP TRAIN START] {exp_name} (mode={anchor_mode}, bsz=8, steps={total_steps}, save_freq={save_freq})")
    rc = run_until(cmd, MARS, make_env(0, w_log), train_log, TRAIN_DEADLINE_TS)
    ray_clean()
    train_min = (time.time() - t0) / 60.0
    log(f"[LLVIP TRAIN END] {exp_name} rc={rc} in {train_min:.1f}m")

    step_dir, step_num = find_latest_step_dir(local_ckpt_dir)
    if not step_dir:
        log(f"[ERR] No checkpoint saved for {exp_name}!")
        return None

    hf_dir = os.path.join(out_dir, "hf_model")
    if merge_fsdp_to_hf(os.path.join(step_dir, "actor"), hf_dir, os.path.join(out_dir, "merge.log")) != 0:
        log(f"[ERR] Merge failed for {exp_name}!")
        return None
    shutil.rmtree(local_ckpt_dir, ignore_errors=True)

    # Evaluate on full 3,463-item native 1280x1024 LLVIP test set
    eval_cmd = [
        PY, f"{MP}/scripts/eval_rigorous.py",
        "--model_path", hf_dir,
        "--question_path", f"{MARS}/data/questions/llvip_eval.json",
        "--output_dir", out_dir,
        "--tag", "llvip",
        "--pred_type", "grounding",
        "--miou_threshold", "0.5",
        "--max_pixels", "0",
        "--max_new_tokens", "512",
        "--append_cot_prompt",
        "--skip_union",
    ]
    log(f"[LLVIP EVAL START] {exp_name} (step_{step_num}, 3,463 items)")
    t1 = time.time()
    rc_e = run_until(eval_cmd, MARS, make_env(0), os.path.join(out_dir, "eval_llvip.log"), HARD_DEADLINE_TS)
    if rc_e != 0 or not os.path.exists(metrics_fp):
        log(f"[LLVIP EVAL ERR] {exp_name} rc={rc_e}")
        return None
    m = json.load(open(metrics_fp))
    with open(MAIN_V3_MD, "a", encoding="utf-8") as f:
        f.write(f"| {now_str()} | `{exp_name}` | `{anchor_mode}` | `llvip` | step_{step_num} ({train_min:.0f}m) | **-** | **{m['multi_acc']:.2f}** | - | - / {m['multi_miou']:.2f} | {(time.time()-t1)/60.0:.1f}m (bsz=8) |\n")
    log(f"[LLVIP EVAL DONE] {exp_name}: MultiAcc={m['multi_acc']:.2f}% MultiMIoU={m['multi_miou']:.2f}%")
    return m


def main():
    os.makedirs(RUNS_V3, exist_ok=True)
    os.makedirs(LOCAL_CKPT_ROOT, exist_ok=True)
    log("=== CLEAN 5-HOUR MVC-RL (V3) MASTER EXAM STARTED (HARD STOP <= 21:48 CST) ===")

    # =========================================================================
    # STAGE 1 (~16:35 -> ~17:50, 0 Training!): Table 2 General OOD + Fig 2 Stress
    # =========================================================================
    log("=== [STAGE 1] Zero-Training Table 2 (MUIRBench/BLINK/Mantis/MMStar) + Fig 2 (Haystack & Sensor Degradation) ===")
    ocr_models = [
        ("Base_Qwen2.5-VL-3B", BASE_MODEL, False, f"{RUNS_V3}/stress_base"),
        ("Vanilla_DAPO", f"{RUNS_V2}/vanilla_dapo_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_vanilla"),
        ("MARS_Mean", f"{RUNS_V2}/mars_mean_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_mars"),
        ("Hard_Max", f"{RUNS_V2}/anchor_max_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_max"),
        ("MVC_RL_v3_Ours", f"{RUNS_V3}/mvc_rl_v3_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_mvc_v3"),
    ]
    nus_models = [
        ("Vanilla_DAPO_nuScenes", f"{RUNS_V2}/vanilla_dapo_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_vanilla"),
        ("MARS_Mean_nuScenes", f"{RUNS_V2}/mars_mean_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_mars"),
        ("Hard_Max_nuScenes", f"{RUNS_V2}/anchor_max_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_max"),
        ("MVC_RL_v3_nuScenes", f"{RUNS_V3}/mvc_rl_v3_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_mvc_v3"),
    ]

    for lbl, m_path, use_cot, out_d in ocr_models:
        if time.time() >= HARD_DEADLINE_TS - 300:
            break
        if os.path.isdir(m_path):
            log(f"[STAGE 1 - GENERAL & HAYSTACK] Evaluating {lbl}...")
            cmd = [
                PY, f"{MP}/scripts/eval_general_and_stress_v3.py",
                "--model_path", m_path,
                "--method_name", lbl,
                "--out_dir", out_d,
                "--mode", "all",
            ]
            if use_cot:
                cmd.append("--append_cot")
            run_until(cmd, MARS, make_env(0), os.path.join(out_d, "stress_eval.log"), HARD_DEADLINE_TS)
            write_clean_stress_summary(ocr_models, nus_models)

    for lbl, m_path, out_d in nus_models:
        if time.time() >= HARD_DEADLINE_TS - 240:
            break
        if os.path.isdir(m_path):
            log(f"[STAGE 1 - NUSCENES DEGRADATION] Evaluating {lbl}...")
            cmd = [
                PY, f"{MP}/scripts/eval_general_and_stress_v3.py",
                "--model_path", m_path,
                "--method_name", lbl,
                "--out_dir", out_d,
                "--mode", "degradation",
                "--append_cot",
            ]
            run_until(cmd, MARS, make_env(0), os.path.join(out_d, "deg_eval.log"), HARD_DEADLINE_TS)
            write_clean_stress_summary(ocr_models, nus_models)

    log("=== [STAGE 1 COMPLETE] Summary written to RESULTS_V3_MASTER_SUMMARY.md ===")

    # =========================================================================
    # STAGE 2 (~17:50 -> ~21:30): LLVIP (3,463 items) Clean 3-Way Core Suite (bsz=8, 10 steps, save_freq=5)
    # =========================================================================
    log("=== [STAGE 2] LLVIP (3,463-item RGB+Infrared Grounding) Clean Core Suite (bsz=8, steps=10, save_freq=5) ===")
    llvip_queue = [
        ("vanilla_dapo_llvip", "none"),
        ("mars_mean_llvip", "mean"),
        ("mvc_rl_v3_llvip", "mvc"),
        ("anchor_max_llvip", "max"),
    ]
    for exp_name, mode_s in llvip_queue:
        if time.time() >= TRAIN_DEADLINE_TS - 1200:
            break
        run_llvip_rl(exp_name, mode_s, total_steps=10, save_freq=5)
        write_clean_stress_summary(ocr_models, nus_models)

    ray_clean()
    log("=== CLEAN 5-HOUR MVC-RL (V3) MASTER EXAM FINISHED CLEANLY BEFORE 22:00 CST ===")


if __name__ == "__main__":
    main()
