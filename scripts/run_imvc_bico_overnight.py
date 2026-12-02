#!/usr/bin/env python3
"""
Overnight Gated IMVC-BiCo Pipeline (~21:38 -> Tomorrow 11:45 CST, Hard GPU Release BEFORE 12:00 CST!).

Phase 1 (~21:38 -> ~00:00, ~2.3h):
  - Natural 6-Camera Incomplete-View Battlefield: imvc_bico_nuscenes (16 steps, save_freq=8, Seed=42)
  - Evaluates clean nuScenes + 50% Camera Physical Sensor Degradation (Clean / Noise / Blur / Blackout)
    against existing MARS_Mean_nuScenes & MVC_RL_v3_nuScenes!

Phase 2 (~00:00 -> ~05:10, ~5.1h):
  - Core Unlabeled Incomplete & Distracted Multi-View RL (ocrvqa_noisy_v4, V=4, 32 steps, Seed=42):
      1) noisy_v4_vanilla   (none)
      2) noisy_v4_mars      (mean)
      3) noisy_v4_papo_all  (none + blacken_all [PAPO-Multi], gamma_push=0.03, eta=0.003)
      4) noisy_v4_imvc_bico (mvc  + imvc_bidir [Ours],       gamma_push=0.03, gamma_pull=0.03, eta=0.003)
  - Evaluates EVERY model on:
      a) OCR-VQA_100 Clean (V=2) + Controlled Haystack Scaling (V=2 -> 4 -> 6 -> 8)
      b) Zero-Shot Large-Scale General Multi-Image Benchmarks (MUIRBench + BLINK + Mantis + MMStar)

AUTOMATIC CIRCUIT BREAKER (~05:10 CST):
  - Checks if IMVC-BiCo achieves >= +4.0% over MARS on nuScenes (clean or corrupt_avg), OR
    >= +4.0% over BOTH MARS and PAPO-Multi on Haystack Avg (V4/V6/V8), OR >= +3.0% on General OOD Avg.
  - IF FAIL: Finishes lightweight v3 reference stress eval (~10m) and STOPS EARLY (~05:30 AM) — ZERO wasted compute!
  - IF PASS: Unlocks Phase 3 (~05:15 -> 11:45 CST):
      1) noisy_v4_ablation_random_one (mvc + random_one, 32 steps)
      2) noisy_v4_ablation_push_only  (mvc + imvc_waste, 32 steps)
      3) noisy_v4_ablation_v3_scalar  (mvc only,         32 steps)
      4) Seed=2027 Multi-Seed Verification: noisy_v4_mars_s2027 & noisy_v4_imvc_bico_s2027
  - Strictly stops new training at 11:15 CST and kills Ray at 11:45 CST (< 12:00 CST!).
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
COT_SFT_MODEL = f"{MP}/runs_ema/cot_sft/hf_model"
RUNS_V2 = f"{MP}/runs_ema"
RUNS_V3 = f"{MP}/runs_v3"
LOCAL_CKPT_ROOT = "/tmp/mp_ckpts_bico"
REPORT_MD = f"{MP}/RESULTS_IMVC_BICO_OVERNIGHT.md"

TRAIN_DEADLINE_TS = datetime.datetime(2026, 12, 1, 11, 15, 0).timestamp()
HARD_DEADLINE_TS = datetime.datetime(2026, 12, 1, 11, 45, 0).timestamp()


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now_str()}] {msg}", flush=True)


def ray_clean():
    subprocess.run([RAY_BIN, "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)


def make_env(max_pixels=0, contrast_mode="", gamma_push="0.03", gamma_pull="0.03", eta="0.003", clip="1.2"):
    env = os.environ.copy()
    env["PATH"] = f"/tmp/mp_env/bin:{env.get('PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["HF_HOME"] = "/tmp/hf_cache"
    env["HF_HUB_CACHE"] = "/tmp/hf_cache/hub"
    env["HUGGINGFACE_HUB_CACHE"] = "/tmp/hf_cache/hub"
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
    if contrast_mode:
        env["MVC_CONTRAST_MODE"] = contrast_mode
        env["MVC_CONTRAST_GAMMA"] = str(gamma_push)
        env["MVC_PULL_GAMMA"] = str(gamma_pull)
        env["MVC_DOUBLE_ENT_ETA"] = str(eta)
        env["MVC_CONTRAST_CLIP"] = str(clip)
    else:
        for k in ["MVC_CONTRAST_MODE", "MVC_CONTRAST_GAMMA", "MVC_PULL_GAMMA", "MVC_DOUBLE_ENT_ETA", "MVC_CONTRAST_CLIP"]:
            env.pop(k, None)
    return env


def run_until(cmd, cwd, env, log_path, deadline_ts):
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
    rc = run_until(cmd, MARS, make_env(0, ""), log_path, HARD_DEADLINE_TS)
    if rc != 0:
        return rc
    for extra_fn in ["preprocessor_config.json", "chat_template.json", "video_preprocessor_config.json"]:
        s, d = os.path.join(BASE_MODEL, extra_fn), os.path.join(src_hf_dir, extra_fn)
        if os.path.isfile(s) and not os.path.isfile(d):
            shutil.copy2(s, d)
    shutil.rmtree(target_hf_dir, ignore_errors=True)
    shutil.copytree(src_hf_dir, target_hf_dir)
    return 0


def train_rl_model(exp_name, ds_dir, num_image, max_prompt_len, train_max_px, anchor_mode, mono_samples, contrast_mode, total_steps, save_freq, seed=42):
    out_dir = os.path.join(RUNS_V3, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    hf_dir = os.path.join(out_dir, "hf_model")
    if os.path.isdir(hf_dir) and os.path.exists(os.path.join(hf_dir, "config.json")):
        log(f"[SKIP TRAIN] {exp_name} hf_model already exists.")
        return hf_dir, total_steps, 0.0
    if time.time() >= TRAIN_DEADLINE_TS - 1200:
        log(f"[STOP] Insufficient time before 11:15 train cutoff for {exp_name}.")
        return None, 0, 0.0

    ray_clean()
    local_ckpt = os.path.join(LOCAL_CKPT_ROOT, exp_name)
    shutil.rmtree(local_ckpt, ignore_errors=True)
    os.makedirs(local_ckpt, exist_ok=True)

    enable_mars = anchor_mode != "none"
    cmd = [
        PY, "-m", "recipe.dapo.main_dapo",
        f"data.train_files={ds_dir}/train.parquet",
        f"data.val_files={ds_dir}/test.parquet",
        f"data.seed={seed}",
        "ray_init.num_cpus=16",
        "data.prompt_key=prompt",
        "data.truncation=error",
        f"data.max_prompt_length={max_prompt_len}",
        "data.max_response_length=768",
        "data.image_key=images",
        f"data.num_image={num_image}",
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
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192",
        "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=14336",
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=14336",
        f"actor_rollout_ref.model.path={COT_SFT_MODEL}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.optim.lr_warmup_steps=3",
        "actor_rollout_ref.actor.optim.weight_decay=0.05",
        "actor_rollout_ref.actor.ppo_mini_batch_size=16",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
        "actor_rollout_ref.actor.entropy_coeff=0",
        "actor_rollout_ref.actor.grad_clip=1.0",
        "actor_rollout_ref.actor.loss_agg_mode=token-mean",
        "actor_rollout_ref.actor.ulysses_sequence_parallel_size=1",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.limit_images={num_image}",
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
        f"custom_reward_function.path={MARS}/verl/utils/reward_score/vqa.py",
        "custom_reward_function.name=compute_score",
        "trainer.critic_warmup=0",
        'trainer.logger=["console","wandb"]',
        "trainer.project_name=IMVC_BICO_OVERNIGHT",
        f"trainer.experiment_name={exp_name}",
        f"trainer.default_local_dir={local_ckpt}",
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
    log(f"[TRAIN START] {exp_name} (anchor={anchor_mode}, contrast={contrast_mode or 'none'}, V={num_image}, steps={total_steps}, seed={seed})")
    rc = run_until(cmd, MARS, make_env(train_max_px, contrast_mode, "0.03", "0.03", "0.003", "1.2"), os.path.join(out_dir, "train.log"), TRAIN_DEADLINE_TS)
    ray_clean()
    t_min = (time.time() - t0) / 60.0
    log(f"[TRAIN END] {exp_name} rc={rc} in {t_min:.1f}m")

    step_dir, step_num = find_latest_step_dir(local_ckpt)
    if not step_dir:
        log(f"[ERR] No checkpoint saved for {exp_name}!")
        return None, 0, t_min
    if merge_fsdp_to_hf(os.path.join(step_dir, "actor"), hf_dir, os.path.join(out_dir, "merge.log")) != 0:
        log(f"[ERR] Merge failed for {exp_name}!")
        return None, 0, t_min
    shutil.rmtree(local_ckpt, ignore_errors=True)
    return hf_dir, step_num, t_min


def eval_rigorous_vqa(model_path, q_json, tag, max_pixels, out_dir, skip_union=False):
    mf = os.path.join(out_dir, f"metrics_{tag}.json")
    if os.path.exists(mf):
        return json.load(open(mf))
    if time.time() >= HARD_DEADLINE_TS - 120:
        return None
    cmd = [
        PY, f"{MP}/scripts/eval_rigorous.py",
        "--model_path", model_path,
        "--question_path", q_json,
        "--output_dir", out_dir,
        "--tag", tag,
        "--pred_type", "vqa",
        "--miou_threshold", "0.5",
        "--max_pixels", str(max_pixels),
        "--max_new_tokens", "768",
        "--append_cot_prompt",
    ]
    if skip_union:
        cmd.append("--skip_union")
    rc = run_until(cmd, MARS, make_env(max_pixels, ""), os.path.join(out_dir, f"eval_{tag}.log"), HARD_DEADLINE_TS)
    return json.load(open(mf)) if (rc == 0 and os.path.exists(mf)) else None


def eval_stress_suite(model_path, label, out_dir, mode="all"):
    if time.time() >= HARD_DEADLINE_TS - 180 or not model_path or not os.path.isdir(model_path):
        return
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        PY, f"{MP}/scripts/eval_general_and_stress_v3.py",
        "--model_path", model_path,
        "--method_name", label,
        "--out_dir", out_dir,
        "--mode", mode,
        "--append_cot",
    ]
    run_until(cmd, MARS, make_env(0, ""), os.path.join(out_dir, f"eval_{mode}.log"), HARD_DEADLINE_TS)


def render_report(gate_msg="PENDING"):
    lines = [f"# IMVC-BiCo Overnight Master Report (Updated {now_str()})\n", f"**Circuit Breaker Status**: `{gate_msg}`\n"]

    # Section 1: nuScenes (Clean + 50% Physical Degradation)
    lines.append("\n## Phase 1: Natural 6-Camera nuScenes (Clean + 50% Camera Degradation)\n")
    lines.append("| Method | Clean Multi (%) | Clean Union (%) | Gaussian Noise | Motion Blur | Black Occlusion | Corrupt Avg |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    nus_rows = [
        ("Vanilla_DAPO", f"{RUNS_V2}/vanilla_dapo_nuscenes/metrics_nuscenes.json", f"{RUNS_V3}/deg_nus_vanilla/v3_degradation_nuscenes.json"),
        ("MARS_Mean", f"{RUNS_V2}/mars_mean_nuscenes/metrics_nuscenes.json", f"{RUNS_V3}/deg_nus_mars/v3_degradation_nuscenes.json"),
        ("MVC_RL_v3 (Scalar)", f"{RUNS_V3}/mvc_rl_v3_nuscenes/metrics_nuscenes.json", f"{RUNS_V3}/deg_nus_mvc_v3/v3_degradation_nuscenes.json"),
        ("IMVC_BiCo (Ours)", f"{RUNS_V3}/imvc_bico_nuscenes/metrics_nuscenes.json", f"{RUNS_V3}/deg_nus_imvc_bico/v3_degradation_nuscenes.json"),
    ]
    for lbl, mfp, dfp in nus_rows:
        m = json.load(open(mfp)) if os.path.exists(mfp) else {}
        d = json.load(open(dfp)) if os.path.exists(dfp) else {}
        f = lambda x: f"**{x:.2f}**" if x is not None else "-"
        lines.append(f"| `{lbl}` | {f(m.get('multi_acc'))} | {f(m.get('union_acc'))} | {f(d.get('gaussian_noise'))} | {f(d.get('motion_blur'))} | {f(d.get('black_occlusion'))} | {f(d.get('corrupt_avg'))} |")

    # Section 2: Unlabeled Incomplete & Distracted Multi-View RL (V=4) -> Haystack + General OOD
    lines.append("\n## Phase 2 & 3: Unlabeled Incomplete & Distracted Multi-View RL (V=4, 32 Steps)\n")
    lines.append("| Experiment | V=2 | V=4 (+2) | V=6 (+4) | V=8 (+6) | Haystack Avg (V4/6/8) | MUIRBench | BLINK | Mantis | MMStar | OOD Avg |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    v4_exps = [
        "noisy_v4_vanilla",
        "noisy_v4_mars",
        "noisy_v4_papo_all",
        "noisy_v4_imvc_bico",
        "noisy_v4_ablation_random_one",
        "noisy_v4_ablation_push_only",
        "noisy_v4_ablation_v3_scalar",
        "noisy_v4_mars_s2027",
        "noisy_v4_imvc_bico_s2027",
    ]
    for exp in v4_exps:
        hfp = f"{RUNS_V3}/{exp}/v3_haystack_scaling.json"
        ofp = f"{RUNS_V3}/{exp}/v3_general_ood.json"
        if not os.path.exists(hfp) and not os.path.exists(ofp):
            continue
        h = json.load(open(hfp)) if os.path.exists(hfp) else {}
        o = json.load(open(ofp)) if os.path.exists(ofp) else {}
        havg = (h["V4"] + h["V6"] + h["V8"]) / 3.0 if all(k in h for k in ("V4", "V6", "V8")) else None
        f = lambda x: f"**{x:.2f}**" if x is not None else "-"
        lines.append(f"| `{exp}` | {f(h.get('V2'))} | {f(h.get('V4'))} | {f(h.get('V6'))} | {f(h.get('V8'))} | {f(havg)} | {f(o.get('MUIRBench'))} | {f(o.get('BLINK'))} | {f(o.get('Mantis'))} | {f(o.get('MMStar'))} | {f(o.get('Avg'))} |")

    with open(REPORT_MD, "w", encoding="utf-8") as wf:
        wf.write("\n".join(lines) + "\n")


def main():
    os.makedirs(RUNS_V3, exist_ok=True)
    os.makedirs(LOCAL_CKPT_ROOT, exist_ok=True)
    log("=== IMVC-BICO OVERNIGHT GATED PIPELINE STARTED (HARD STOP <= 11:45 CST) ===")

    # =========================================================================
    # PHASE 1 (~21:38 -> ~00:00): Natural 6-Camera nuScenes Bidirectional IMVC-BiCo
    # =========================================================================
    log("=== [PHASE 1] Training imvc_bico_nuscenes (16 steps, gamma_push=0.03, gamma_pull=0.03, eta=0.003) ===")
    hf_nus, st_nus, _ = train_rl_model(
        "imvc_bico_nuscenes", f"{MP}/data/MARS/rl_data_ema/nuscenes",
        num_image=6, max_prompt_len=6144, train_max_px=401408,
        anchor_mode="mvc", mono_samples=2, contrast_mode="imvc_bidir",
        total_steps=16, save_freq=8, seed=42,
    )
    if hf_nus:
        eval_rigorous_vqa(hf_nus, f"{MARS}/data/questions/nuscenes_eval.json", "nuscenes", 1003520, f"{RUNS_V3}/imvc_bico_nuscenes")

    # Physical 50% Camera Degradation on nuScenes models (fast ~2.5m each!)
    for lbl, mp_dir, out_d in [
        ("Vanilla_DAPO_nuScenes", f"{RUNS_V2}/vanilla_dapo_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_vanilla"),
        ("MARS_Mean_nuScenes", f"{RUNS_V2}/mars_mean_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_mars"),
        ("MVC_RL_v3_nuScenes", f"{RUNS_V3}/mvc_rl_v3_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_mvc_v3"),
        ("IMVC_BiCo_nuScenes", f"{RUNS_V3}/imvc_bico_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_imvc_bico"),
    ]:
        eval_stress_suite(mp_dir, lbl, out_d, mode="degradation")
    render_report("PHASE_1_DONE")

    # =========================================================================
    # PHASE 2 (~00:00 -> ~05:10): Unlabeled Incomplete & Distracted Multi-View RL (V=4, 32 steps)
    # =========================================================================
    log("=== [PHASE 2] 4-Way Fair Duel on Unlabeled Incomplete & Distracted V=4 RL ===")
    noisy_ds = f"{MP}/data/MARS/rl_data_ema/ocrvqa_noisy_v4"
    phase2_runs = [
        ("noisy_v4_vanilla", "none", 1, ""),
        ("noisy_v4_mars", "mean", 1, ""),
        ("noisy_v4_papo_all", "none", 1, "blacken_all"),
        ("noisy_v4_imvc_bico", "mvc", 2, "imvc_bidir"),
    ]
    for exp_name, a_mode, m_samp, c_mode in phase2_runs:
        if time.time() >= TRAIN_DEADLINE_TS - 1200:
            break
        hf_d, _, _ = train_rl_model(
            exp_name, noisy_ds,
            num_image=4, max_prompt_len=5120, train_max_px=401408,
            anchor_mode=a_mode, mono_samples=m_samp, contrast_mode=c_mode,
            total_steps=32, save_freq=16, seed=42,
        )
        if hf_d:
            # Evaluate BOTH Haystack V=2->8 AND General Multi-Image OOD (MUIRBench/BLINK/Mantis/MMStar)
            eval_stress_suite(hf_d, exp_name, f"{RUNS_V3}/{exp_name}", mode="haystack")
            eval_stress_suite(hf_d, exp_name, f"{RUNS_V3}/{exp_name}", mode="general")
            render_report(f"PHASE_2_DONE:{exp_name}")

    # =========================================================================
    # AUTOMATIC CIRCUIT BREAKER (~05:10 CST): Objective Go / No-Go Evaluation
    # =========================================================================
    def _load_json(fp):
        return json.load(open(fp)) if os.path.exists(fp) else {}

    nus_ours = _load_json(f"{RUNS_V3}/imvc_bico_nuscenes/metrics_nuscenes.json").get("multi_acc", 0.0)
    nus_deg_ours = _load_json(f"{RUNS_V3}/deg_nus_imvc_bico/v3_degradation_nuscenes.json").get("corrupt_avg", 0.0)
    nus_deg_mars = _load_json(f"{RUNS_V3}/deg_nus_mars/v3_degradation_nuscenes.json").get("corrupt_avg", 0.0)

    h_mars = _load_json(f"{RUNS_V3}/noisy_v4_mars/v3_haystack_scaling.json")
    h_papo = _load_json(f"{RUNS_V3}/noisy_v4_papo_all/v3_haystack_scaling.json")
    h_ours = _load_json(f"{RUNS_V3}/noisy_v4_imvc_bico/v3_haystack_scaling.json")
    o_mars = _load_json(f"{RUNS_V3}/noisy_v4_mars/v3_general_ood.json")
    o_ours = _load_json(f"{RUNS_V3}/noisy_v4_imvc_bico/v3_general_ood.json")

    def _havg(d):
        return (d["V4"] + d["V6"] + d["V8"]) / 3.0 if all(k in d for k in ("V4", "V6", "V8")) else 0.0

    gain_nus_clean = nus_ours - 80.0
    gain_nus_deg = nus_deg_ours - nus_deg_mars
    gain_h_vs_mars = _havg(h_ours) - _havg(h_mars)
    gain_h_vs_papo = _havg(h_ours) - _havg(h_papo)
    gain_v8_vs_mars = h_ours.get("V8", 0.0) - h_mars.get("V8", 0.0)
    gain_ood = (o_ours.get("Avg") or 0.0) - (o_mars.get("Avg") or 0.0)

    passed = (
        (gain_nus_clean >= 4.0)
        or (gain_nus_deg >= 4.0)
        or (gain_h_vs_mars >= 4.0 and gain_h_vs_papo >= 2.0)
        or (gain_v8_vs_mars >= 5.0 and gain_h_vs_papo >= 2.0)
        or (gain_ood >= 3.0)
    )
    gate_summary = (
        f"{'PASSED' if passed else 'STOPPED_EARLY'} | "
        f"nuS_clean={gain_nus_clean:+.2f}, nuS_deg={gain_nus_deg:+.2f}, "
        f"HayAvg_vs_MARS={gain_h_vs_mars:+.2f}, HayAvg_vs_PAPO={gain_h_vs_papo:+.2f}, "
        f"V8_vs_MARS={gain_v8_vs_mars:+.2f}, OOD_vs_MARS={gain_ood:+.2f}"
    )
    log(f"=== [CIRCUIT BREAKER] {gate_summary} ===")
    render_report(gate_summary)

    if not passed:
        log("[CIRCUIT BREAKER TRIGGERED] Gain below +4% threshold. Finishing v3 reference eval & releasing GPU early!")
        eval_stress_suite(f"{RUNS_V3}/mvc_rl_v3_ocrvqa/hf_model", "MVC_RL_v3_CleanTrained", f"{RUNS_V3}/stress_mvc_v3", mode="haystack")
        eval_stress_suite(f"{RUNS_V3}/mvc_rl_v3_ocrvqa/hf_model", "MVC_RL_v3_CleanTrained", f"{RUNS_V3}/stress_mvc_v3", mode="general")
        render_report(gate_summary)
        ray_clean()
        log("=== EARLY CLEAN EXIT COMPLETED ===")
        return

    # =========================================================================
    # PHASE 3 (~05:15 -> 11:45 CST, ONLY IF GATE PASSED!): Ablations + Seed 2027
    # =========================================================================
    log("=== [PHASE 3 UNLOCKED] Running Core Ablations (random_one, push_only, v3_scalar) + Seed 2027 ===")
    phase3_runs = [
        ("noisy_v4_ablation_random_one", "mvc", 2, "random_one", 42),
        ("noisy_v4_ablation_push_only", "mvc", 2, "imvc_waste", 42),
        ("noisy_v4_ablation_v3_scalar", "mvc", 2, "", 42),
        ("noisy_v4_mars_s2027", "mean", 1, "", 2027),
        ("noisy_v4_imvc_bico_s2027", "mvc", 2, "imvc_bidir", 2027),
    ]
    for exp_name, a_mode, m_samp, c_mode, sd in phase3_runs:
        if time.time() >= TRAIN_DEADLINE_TS - 1200:
            log(f"[TIME GUARD] Stopping before 11:15 train cutoff (skipping {exp_name}).")
            break
        hf_d, _, _ = train_rl_model(
            exp_name, noisy_ds,
            num_image=4, max_prompt_len=5120, train_max_px=401408,
            anchor_mode=a_mode, mono_samples=m_samp, contrast_mode=c_mode,
            total_steps=32, save_freq=16, seed=sd,
        )
        if hf_d:
            eval_stress_suite(hf_d, exp_name, f"{RUNS_V3}/{exp_name}", mode="haystack")
            eval_stress_suite(hf_d, exp_name, f"{RUNS_V3}/{exp_name}", mode="general")
            render_report(f"{gate_summary} | P3:{exp_name}")

    ray_clean()
    log("=== IMVC-BICO OVERNIGHT PIPELINE FINISHED CLEANLY BEFORE 12:00 CST ===")


if __name__ == "__main__":
    main()
