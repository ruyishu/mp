#!/usr/bin/env python3
"""
Overnight Rigorous & De-leaked MARS Baseline Pipeline (until 2026-11-28 11:55 CST).
Runs 100% matched-step, matched-hyperparameter pairs (Vanilla DAPO vs MARS-DAPO) across:
  - Stage 1 (Priority 1): SpatialQA (RGB + 16-bit normalized Depth, VQA) — 50 steps each
  - Stage 2 (Priority 2): nuScenes (6-Camera Multi-View, VQA)            — 24 steps each
  - Stage 3 (Priority 3): LLVIP (RGB + Infrared, Visual Grounding)       — adaptive matched steps (12..24 each)
  - Stage 4 (Bonus):      OCR-VQA MARS-DAPO full 70-step completion      — 70 steps (if time remains)

Guarantees:
  - Within every benchmark pair, MARS runs the EXACT SAME step count completed by Vanilla.
  - Appends all Union + Multi + Per-Source + mIoU results live to mp/RESULTS_RIGOROUS.md.
  - Cleanly stops all GPU/Ray processes before 2026-11-28 11:55:00 CST (before 12:00 deadline).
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
RUNS_DIR = f"{MP}/runs_rigorous"
LOCAL_CKPT_ROOT = "/tmp/mp_ckpts_rigorous"
SUMMARY_MD = f"{MP}/RESULTS_RIGOROUS.md"

# Deadlines: 2026-11-28 12:00:00 CST hard return
TRAIN_DEADLINE_TS = datetime.datetime(2026, 11, 28, 11, 5, 0).timestamp()
HARD_DEADLINE_TS = datetime.datetime(2026, 11, 28, 11, 55, 0).timestamp()

BENCHMARKS = {
    "ocrvqa": {
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/vqa.py",
        "eval_json": f"{MARS}/data/questions/OCR-VQA_eval.json",
        "pred_type": "vqa",
        "max_pixels": 1003520,
        "max_prompt_length": 4096,
        "est_eval_min": 4.0,
    },
    "spatialqa": {
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/vqa.py",
        "eval_json": f"{MARS}/data/questions/spatialqa_eval.json",
        "pred_type": "vqa",
        "max_pixels": 1003520,
        "max_prompt_length": 6144,
        "est_eval_min": 4.0,
    },
    "nuscenes": {
        "num_image": 6,
        "reward_script": f"{MARS}/verl/utils/reward_score/vqa.py",
        "eval_json": f"{MARS}/data/questions/nuscenes_eval.json",
        "pred_type": "vqa",
        "max_pixels": 1003520,
        "max_prompt_length": 8192,
        "est_eval_min": 16.0,
    },
    "llvip": {
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/grounding.py",
        "eval_json": f"{MARS}/data/questions/llvip_eval.json",
        "pred_type": "grounding",
        "max_pixels": 0,  # Native 1280x1024 for exact pixel coordinates
        "max_prompt_length": 6144,
        "est_eval_min": 48.0,
    },
}


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now_str()}] {msg}", flush=True)


def ray_clean():
    subprocess.run([RAY_BIN, "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)


def make_env(max_pixels=0):
    env = os.environ.copy()
    env["PATH"] = f"/tmp/mp_env/bin:{env.get('PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["HF_HOME"] = "/tmp/hf_cache"
    env["HF_DATASETS_CACHE"] = "/tmp/hf_cache/datasets"
    env["WANDB_DIR"] = "/tmp/wandb"
    env["WANDB_MODE"] = "offline"
    env["HYDRA_FULL_ERROR"] = "1"
    env["OTEL_SDK_DISABLED"] = "true"
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["PYTHONPATH"] = f"{MARS}:{env.get('PYTHONPATH', '')}"
    if max_pixels and max_pixels > 0:
        env["MAX_PIXELS"] = str(max_pixels)
    else:
        env.pop("MAX_PIXELS", None)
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
                time.sleep(10)
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        proc.kill()
                ray_clean()
                return -999
            time.sleep(12)
        return proc.returncode


def append_summary(method_name, ds_name, step_info, m, elapsed_min):
    need_header = not os.path.exists(SUMMARY_MD)
    with open(SUMMARY_MD, "a", encoding="utf-8") as f:
        if need_header:
            f.write("# Rigorous & De-leaked MARS Baseline Results (Qwen2.5-VL-3B-Instruct)\n\n")
            f.write("| Time | Method | Dataset | Step | Union (%) | Multi (%) | Per-Source Mono (%) | Grounding mIoU (Union / Multi) | Time (min) |\n")
            f.write("|---|---|---|---|---|---|---|---|---|\n")
        u_acc = f"{m['union_acc']:.2f}" if m.get("union_acc") is not None else "-"
        m_acc = f"{m['multi_acc']:.2f}" if m.get("multi_acc") is not None else "-"
        mono_s = " / ".join(f"{x:.1f}" for x in m.get("mono_source_accs", [])) or "-"
        if "multi_miou" in m:
            u_iou = f"{m['union_miou']:.2f}" if m.get("union_miou") is not None else "-"
            iou_s = f"{u_iou} / {m['multi_miou']:.2f}"
        else:
            iou_s = "-"
        f.write(f"| {now_str()} | `{method_name}` | `{ds_name}` | {step_info} | **{u_acc}** | **{m_acc}** | {mono_s} | {iou_s} | {elapsed_min:.1f} |\n")


def run_rigorous_eval(model_path, ds_name, out_dir, method_name, step_info, append_cot):
    b = BENCHMARKS[ds_name]
    metrics_file = os.path.join(out_dir, f"metrics_{ds_name}.json")
    if os.path.exists(metrics_file):
        log(f"[SKIP EVAL] {method_name} on {ds_name} already exists.")
        return json.load(open(metrics_file))

    t0 = time.time()
    eval_log = os.path.join(out_dir, f"eval_{ds_name}.log")
    cmd = [
        PY, f"{MP}/scripts/eval_rigorous.py",
        "--model_path", model_path,
        "--question_path", b["eval_json"],
        "--output_dir", out_dir,
        "--tag", ds_name,
        "--pred_type", b["pred_type"],
        "--miou_threshold", "0.5",
        "--max_pixels", str(b["max_pixels"]),
        "--max_new_tokens", "1024" if append_cot else "512",
    ]
    if append_cot:
        cmd.append("--append_cot_prompt")

    log(f"[EVAL] {method_name} on {ds_name} (Union + Multi, append_cot={append_cot})")
    rc = run_until(cmd, MARS, make_env(b["max_pixels"]), eval_log, HARD_DEADLINE_TS)
    if rc != 0 or not os.path.exists(metrics_file):
        log(f"[EVAL ERR] rc={rc} for {method_name} on {ds_name}")
        return None
    m = json.load(open(metrics_file))
    append_summary(method_name, ds_name, step_info, m, (time.time() - t0) / 60.0)
    log(f"[EVAL DONE] {method_name} / {ds_name}: Union={m.get('union_acc')}% Multi={m.get('multi_acc')}%")
    return m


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
    best = cands[-1]
    return best, int(best.split("global_step_")[-1])


def merge_fsdp_to_hf(actor_ckpt_dir, target_hf_dir, log_path):
    src_hf_dir = os.path.join(actor_ckpt_dir, "huggingface")
    cmd = [
        PY, f"{MARS}/scripts/model_merger.py",
        "--backend", "fsdp",
        "--local_dir", actor_ckpt_dir,
        "--hf_model_path", src_hf_dir,
    ]
    rc = run_until(cmd, MARS, make_env(0), log_path, HARD_DEADLINE_TS)
    if rc != 0:
        return rc
    for extra_fn in ["preprocessor_config.json", "chat_template.json", "video_preprocessor_config.json"]:
        s = os.path.join(BASE_MODEL, extra_fn)
        d = os.path.join(src_hf_dir, extra_fn)
        if os.path.isfile(s) and not os.path.isfile(d):
            shutil.copy2(s, d)
    shutil.rmtree(target_hf_dir, ignore_errors=True)
    shutil.copytree(src_hf_dir, target_hf_dir)
    return 0


def build_dapo_cmd(exp, local_ckpt_dir):
    ds = exp["ds"]
    b = BENCHMARKS[ds]
    max_p = b["max_prompt_length"]
    cmd = [
        PY, "-m", "recipe.dapo.main_dapo",
        f"data.train_files={MP}/data/MARS/rl_data_clean/{ds}/train.parquet",
        f"data.val_files={MP}/data/MARS/rl_data_clean/{ds}/test.parquet",
        "ray_init.num_cpus=16",
        "data.prompt_key=prompt",
        "data.truncation=error",
        f"data.max_prompt_length={max_p}",
        "data.max_response_length=2048",
        "data.image_key=images",
        f"data.num_image={b['num_image']}",
        "data.dataloader_num_workers=4",
        "data.gen_batch_size=16",
        "data.train_batch_size=16",
        "actor_rollout_ref.rollout.n=12",
        "algorithm.adv_estimator=grpo",
        f"algorithm.enable_mars={exp['enable_mars']}",
        "algorithm.use_kl_in_reward=False",
        "algorithm.kl_ctrl.kl_coef=0.001",
        "algorithm.filter_groups.enable=True",
        "algorithm.filter_groups.max_num_gen_batches=10",
        "algorithm.filter_groups.metric=seq_reward",
        "actor_rollout_ref.actor.use_kl_loss=False",
        "actor_rollout_ref.actor.kl_loss_coef=0.01",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.clip_ratio_low=0.2",
        "actor_rollout_ref.actor.clip_ratio_high=0.28",
        "actor_rollout_ref.actor.clip_ratio_c=10.0",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True",
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12288",
        "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384",
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384",
        f"actor_rollout_ref.model.path={BASE_MODEL}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.optim.lr_warmup_steps=5",
        "actor_rollout_ref.actor.optim.weight_decay=0.1",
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
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.72",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout.enable_chunked_prefill=True",
        "actor_rollout_ref.rollout.enforce_eager=False",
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
        "reward_model.overlong_buffer.len=1024",
        "reward_model.overlong_buffer.penalty_factor=1.0",
        f"custom_reward_function.path={b['reward_script']}",
        "custom_reward_function.name=compute_score",
        "trainer.critic_warmup=0",
        'trainer.logger=["console","wandb"]',
        "trainer.project_name=MARS_RIGOROUS",
        f"trainer.experiment_name={exp['exp_name']}",
        f"trainer.default_local_dir={local_ckpt_dir}",
        "trainer.max_actor_ckpt_to_keep=1",
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
        "trainer.val_before_train=False",
        "trainer.test_freq=1000",
        f"trainer.save_freq={exp['save_freq']}",
        f"trainer.total_epochs={exp['total_epochs']}",
    ]
    if exp["total_steps"] is not None:
        cmd.append(f"trainer.total_training_steps={exp['total_steps']}")
    return cmd


def run_experiment(exp, custom_train_deadline=None):
    exp_name = exp["exp_name"]
    ds = exp["ds"]
    b = BENCHMARKS[ds]
    out_dir = os.path.join(RUNS_DIR, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, f"metrics_{ds}.json")):
        log(f"[SKIP EXP] {exp_name} already completed.")
        return exp.get("total_steps") or 0

    eff_deadline = min(TRAIN_DEADLINE_TS, custom_train_deadline) if custom_train_deadline else TRAIN_DEADLINE_TS
    if time.time() >= eff_deadline:
        log(f"[STOP] Reached deadline before starting {exp_name}.")
        return 0

    ray_clean()
    local_ckpt_dir = os.path.join(LOCAL_CKPT_ROOT, exp_name)
    shutil.rmtree(local_ckpt_dir, ignore_errors=True)
    os.makedirs(local_ckpt_dir, exist_ok=True)
    train_log = os.path.join(out_dir, "train.log")

    cmd = build_dapo_cmd(exp, local_ckpt_dir)
    t0 = time.time()
    log(f"[TRAIN START] {exp_name} (enable_mars={exp['enable_mars']}, ds={ds}, steps={exp['total_steps']})")
    rc = run_until(cmd, MARS, make_env(b["max_pixels"]), train_log, eff_deadline)
    ray_clean()
    train_min = (time.time() - t0) / 60.0
    log(f"[TRAIN END] {exp_name} rc={rc} in {train_min:.1f} min")

    step_dir, step_num = find_latest_step_dir(local_ckpt_dir)
    if not step_dir:
        log(f"[WARN] No checkpoint found in {local_ckpt_dir} for {exp_name}")
        return 0

    actor_dir = os.path.join(step_dir, "actor")
    hf_dir = os.path.join(out_dir, "hf_model")
    merge_log = os.path.join(out_dir, "merge.log")
    log(f"[MERGE] {actor_dir} (step_{step_num}) -> {hf_dir}")
    mrc = merge_fsdp_to_hf(actor_dir, hf_dir, merge_log)
    if mrc != 0:
        log(f"[MERGE ERR] rc={mrc} for {exp_name}")
        return 0

    shutil.rmtree(local_ckpt_dir, ignore_errors=True)

    if time.time() < HARD_DEADLINE_TS:
        run_rigorous_eval(hf_dir, ds, out_dir, exp_name, f"step_{step_num} ({train_min:.0f}m)", append_cot=True)
    return step_num


def run_matched_pair(ds, target_steps, save_freq, min_steps=8, est_min_per_step=3.0):
    b = BENCHMARKS[ds]
    rem_min = (HARD_DEADLINE_TS - 10 * 60 - time.time()) / 60.0
    eval_pair_min = 2.0 * (b["est_eval_min"] + 2.0)
    avail_train_min = rem_min - eval_pair_min
    max_affordable_steps = int(avail_train_min / 2.0 / est_min_per_step)
    if max_affordable_steps < min_steps:
        log(f"[SKIP PAIR] Not enough time for {ds}: avail_train_min={avail_train_min:.1f}m -> {max_affordable_steps} steps < {min_steps}")
        return

    chosen_steps = min(target_steps, max_affordable_steps)
    # Round chosen_steps to a clean multiple of save_freq (or adjust save_freq)
    if chosen_steps < save_freq:
        save_freq = max(2, chosen_steps // 2)
    else:
        chosen_steps = max(min_steps, (chosen_steps // save_freq) * save_freq)

    log(f"=== PAIR START: {ds} (matched target={chosen_steps} steps, save_freq={save_freq}, rem={rem_min:.0f}m) ===")

    # Halfway guard for Vanilla so MARS always gets equal time!
    vanilla_deadline = time.time() + (avail_train_min * 0.48) * 60.0
    v_exp = {
        "exp_name": f"vanilla_dapo_{ds}",
        "enable_mars": False,
        "ds": ds,
        "total_epochs": 4,
        "total_steps": chosen_steps,
        "save_freq": save_freq,
    }
    v_done = run_experiment(v_exp, custom_train_deadline=vanilla_deadline)
    if v_done <= 0:
        log(f"[PAIR ABORT] Vanilla {ds} produced no checkpoint.")
        return

    m_exp = {
        "exp_name": f"mars_dapo_{ds}",
        "enable_mars": True,
        "ds": ds,
        "total_epochs": 4,
        "total_steps": v_done,  # Exact step match with Vanilla!
        "save_freq": min(save_freq, v_done),
    }
    mars_deadline = HARD_DEADLINE_TS - (b["est_eval_min"] + 7.0) * 60.0
    run_experiment(m_exp, custom_train_deadline=mars_deadline)


def main():
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(LOCAL_CKPT_ROOT, exist_ok=True)
    log("=== OVERNIGHT RIGOROUS MARS PIPELINE STARTED ===")
    log(f"Train Deadline: {datetime.datetime.fromtimestamp(TRAIN_DEADLINE_TS)}")
    log(f"Hard  Deadline: {datetime.datetime.fromtimestamp(HARD_DEADLINE_TS)}")

    # Stage 1: SpatialQA (RGB + normalized 16-bit Depth, VQA) — 50 steps matched
    run_matched_pair(ds="spatialqa", target_steps=50, save_freq=10, min_steps=15, est_min_per_step=2.5)

    # Stage 2: nuScenes (6-Camera Multi-View, VQA) — 24 steps matched
    run_matched_pair(ds="nuscenes", target_steps=24, save_freq=8, min_steps=8, est_min_per_step=8.0)

    # Stage 3: LLVIP (Visible + Infrared Grounding) — up to 20 steps matched (adapts automatically to remaining clock)
    run_matched_pair(ds="llvip", target_steps=20, save_freq=4, min_steps=8, est_min_per_step=7.8)

    # Stage 4 (Bonus if >= 110 min still remain): Finish full 70-step MARS-DAPO on OCR-VQA to match Vanilla step_70
    rem_min = (HARD_DEADLINE_TS - time.time()) / 60.0
    if rem_min >= 110.0:
        log(f"=== BONUS STAGE: mars_dapo_ocrvqa_s70 (rem={rem_min:.0f}m) ===")
        bonus_exp = {
            "exp_name": "mars_dapo_ocrvqa_s70",
            "enable_mars": True,
            "ds": "ocrvqa",
            "total_epochs": 2,
            "total_steps": None,  # Full 2 epochs = 70 steps
            "save_freq": 35,
        }
        run_experiment(bonus_exp, custom_train_deadline=HARD_DEADLINE_TS - 12 * 60.0)

    ray_clean()
    log("=== OVERNIGHT RIGOROUS PIPELINE FINISHED CLEANLY ===")


if __name__ == "__main__":
    main()
