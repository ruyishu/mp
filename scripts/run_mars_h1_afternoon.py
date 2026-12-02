#!/usr/bin/env python3
"""
Afternoon Single-H20 (96GB) MARS Reproduction Pipeline (until 2026-11-27 17:55 CST).
Two-tier deadline design so even the final task at 17:30 gets merged + evaluated cleanly before 18:00:
  - TRAIN_DEADLINE: 2026-11-27 17:28:00 CST (stops active training, keeps latest saved checkpoint)
  - HARD_DEADLINE : 2026-11-27 17:56:00 CST (reserves 28 min for merge + vLLM eval of last task, releases GPU before 18:00)

Schedule (~325 min total):
  1) mars_grpo_ocrvqa    (full 2 epochs = 8 steps, bs=128, n=14, OOM-fixed)   [~80 min]
  2) mars_dapo_spatialqa (40 steps, bs=16, n=12, save_freq=20)                [~95 min]
  3) mars_dapo_llvip     (up to 40 steps or 17:28 cutoff, save_freq=10)       [~125 min + merge & eval]
  4) mars_grpo_spatialqa / mars_grpo_llvip (bonus if ahead of schedule)
"""
import datetime
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import time

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
PY = "/tmp/mp_env/bin/python"
RAY_BIN = "/tmp/mp_env/bin/ray"
BASE_MODEL = f"{MP}/models/Qwen2.5-VL-3B-Instruct"
RUNS_DIR = f"{MP}/runs"
LOCAL_CKPT_ROOT = "/tmp/mp_ckpts"
SUMMARY_MD = f"{MP}/RESULTS_SUMMARY.md"

TRAIN_DEADLINE_TS = datetime.datetime(2026, 11, 27, 17, 28, 0).timestamp()
HARD_DEADLINE_TS = datetime.datetime(2026, 11, 27, 17, 56, 0).timestamp()

STAGES = [
    {
        "exp_name": "mars_grpo_ocrvqa",
        "algo": "grpo",
        "ds": "ocrvqa",
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/vqa.py",
        "eval_json": f"{MARS}/data/questions/OCR-VQA_eval.json",
        "pred_type": "vqa",
        "max_pixels": 0,
        "save_freq": 4,
        "total_epochs": 2,
        "total_steps": None,
        "eval_max_tokens": 1024,
    },
    {
        "exp_name": "mars_dapo_spatialqa",
        "algo": "dapo",
        "ds": "spatialqa",
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/vqa.py",
        "eval_json": f"{MARS}/data/questions/spatialqa_eval.json",
        "pred_type": "vqa",
        "max_pixels": 1003520,
        "save_freq": 10,
        "total_epochs": 2,
        "total_steps": 40,
        "eval_max_tokens": 1024,
    },
    {
        "exp_name": "mars_dapo_llvip",
        "algo": "dapo",
        "ds": "llvip",
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/grounding.py",
        "eval_json": f"{MARS}/data/questions/llvip_eval.json",
        "pred_type": "grounding",
        "max_pixels": 0,
        "save_freq": 8,
        "total_epochs": 2,
        "total_steps": 40,
        "eval_max_tokens": 1024,
    },
    {
        "exp_name": "mars_grpo_spatialqa",
        "algo": "grpo",
        "ds": "spatialqa",
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/vqa.py",
        "eval_json": f"{MARS}/data/questions/spatialqa_eval.json",
        "pred_type": "vqa",
        "max_pixels": 1003520,
        "save_freq": 5,
        "total_epochs": 2,
        "total_steps": None,
        "eval_max_tokens": 1024,
    },
]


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


def parse_eval_log(eval_log_path):
    txt = open(eval_log_path, "r", errors="replace").read()
    m_acc = re.search(r"Accuracy:\s*([0-9.]+)%", txt)
    m_iou = re.search(r"Avg miou:\s*([0-9.]+)", txt)
    m_all_acc = re.search(r"All_Samples_Acc@[0-9.]+:\s*([0-9.]+)%", txt)
    m_all_iou = re.search(r"All_Samples_Avg_mIoU:\s*([0-9.]+)", txt)
    return {
        "official_acc": float(m_acc.group(1)) if m_acc else None,
        "official_miou": float(m_iou.group(1)) if m_iou else None,
        "all_acc": float(m_all_acc.group(1)) if m_all_acc else None,
        "all_miou": float(m_all_iou.group(1)) if m_all_iou else None,
    }


def append_summary(exp_tag, ds_name, step_info, metrics, elapsed_min):
    need_header = not os.path.exists(SUMMARY_MD)
    with open(SUMMARY_MD, "a", encoding="utf-8") as f:
        if need_header:
            f.write("# MARS Single-H20 Reproduction Results\n\n")
            f.write("| Time | Method / Model | Dataset | Step | Official Acc (%) | Official mIoU | All-Sample Acc (%) | All-Sample mIoU | Time (min) |\n")
            f.write("|---|---|---|---|---|---|---|---|---|\n")
        oa = f"{metrics['official_acc']:.2f}" if metrics["official_acc"] is not None else "-"
        oi = f"{metrics['official_miou']:.3f}" if metrics["official_miou"] is not None else "-"
        aa = f"{metrics['all_acc']:.2f}" if metrics["all_acc"] is not None else "-"
        ai = f"{metrics['all_miou']:.4f}" if metrics["all_miou"] is not None else "-"
        f.write(f"| {now_str()} | `{exp_tag}` | `{ds_name}` | {step_info} | {oa} | {oi} | {aa} | {ai} | {elapsed_min:.1f} |\n")


def find_latest_step_dir(ckpt_dir):
    txt_tracker = os.path.join(ckpt_dir, "latest_checkpointed_iteration.txt")
    if os.path.exists(txt_tracker):
        st = open(txt_tracker).read().strip()
        cand = os.path.join(ckpt_dir, f"global_step_{st}")
        if os.path.isdir(cand):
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
        PY,
        f"{MARS}/scripts/model_merger.py",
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


def build_grpo_cmd(st, local_ckpt_dir):
    ds = st["ds"]
    cmd = [
        PY, "-m", "verl.trainer.main_ppo",
        "algorithm.adv_estimator=grpo",
        f"data.train_files={MP}/data/MARS/rl_data_local/{ds}/train.parquet",
        f"data.val_files={MP}/data/MARS/rl_data_local/{ds}/test.parquet",
        "ray_init.num_cpus=16",
        "data.train_batch_size=128",
        "data.max_prompt_length=4096",
        "data.max_response_length=2048",
        "data.filter_overlong_prompts=False",
        "data.truncation=error",
        "data.image_key=images",
        f"data.num_image={st['num_image']}",
        "data.dataloader_num_workers=4",
        f"custom_reward_function.path={st['reward_script']}",
        "custom_reward_function.name=compute_score",
        f"actor_rollout_ref.model.path={BASE_MODEL}",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.actor.ppo_mini_batch_size=32",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=6144",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2",
        "actor_rollout_ref.actor.entropy_from_logits_with_chunking=True",
        "actor_rollout_ref.actor.entropy_checkpointing=True",
        "actor_rollout_ref.actor.use_kl_loss=True",
        "actor_rollout_ref.actor.kl_loss_coef=0.001",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.entropy_coeff=0",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.fsdp_config.param_offload=True",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True",
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=12288",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.limit_images={st['num_image']}",
        "actor_rollout_ref.actor.loss_agg_mode=token-mean",
        "actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.65",
        "actor_rollout_ref.rollout.enable_chunked_prefill=True",
        "actor_rollout_ref.rollout.max_num_batched_tokens=16384",
        "actor_rollout_ref.rollout.enforce_eager=False",
        "actor_rollout_ref.rollout.free_cache_engine=True",
        "actor_rollout_ref.rollout.n=14",
        "actor_rollout_ref.rollout.temperature=1.0",
        "actor_rollout_ref.rollout.top_p=0.9",
        "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True",
        "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=12288",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4",
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        "algorithm.use_kl_in_reward=False",
        "trainer.critic_warmup=0",
        'trainer.logger=["console","wandb"]',
        "trainer.project_name=MARS_GRPO",
        f"trainer.experiment_name={st['exp_name']}",
        f"trainer.default_local_dir={local_ckpt_dir}",
        "trainer.max_actor_ckpt_to_keep=1",
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
        f"trainer.save_freq={st['save_freq']}",
        "trainer.test_freq=50",
        f"trainer.total_epochs={st['total_epochs']}",
    ]
    if st["total_steps"] is not None:
        cmd.append(f"trainer.total_training_steps={st['total_steps']}")
    return cmd


def build_dapo_cmd(st, local_ckpt_dir):
    ds = st["ds"]
    cmd = [
        PY, "-m", "recipe.dapo.main_dapo",
        f"data.train_files={MP}/data/MARS/rl_data_local/{ds}/train.parquet",
        f"data.val_files={MP}/data/MARS/rl_data_local/{ds}/test.parquet",
        "ray_init.num_cpus=16",
        "data.prompt_key=prompt",
        "data.truncation=error",
        "data.max_prompt_length=4096",
        "data.max_response_length=2048",
        "data.image_key=images",
        f"data.num_image={st['num_image']}",
        "data.dataloader_num_workers=4",
        "data.gen_batch_size=16",
        "data.train_batch_size=16",
        "actor_rollout_ref.rollout.n=12",
        "algorithm.adv_estimator=grpo",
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
        f"actor_rollout_ref.rollout.limit_images={st['num_image']}",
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
        f"custom_reward_function.path={st['reward_script']}",
        "custom_reward_function.name=compute_score",
        "trainer.critic_warmup=0",
        'trainer.logger=["console","wandb"]',
        "trainer.project_name=MARS_DAPO",
        f"trainer.experiment_name={st['exp_name']}",
        f"trainer.default_local_dir={local_ckpt_dir}",
        "trainer.max_actor_ckpt_to_keep=1",
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
        "trainer.val_before_train=True",
        "trainer.test_freq=1000",
        f"trainer.save_freq={st['save_freq']}",
        f"trainer.total_epochs={st['total_epochs']}",
    ]
    if st["total_steps"] is not None:
        cmd.append(f"trainer.total_training_steps={st['total_steps']}")
    return cmd


def run_stage(st):
    exp_name = st["exp_name"]
    ds = st["ds"]
    out_dir = os.path.join(RUNS_DIR, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    metrics_json = os.path.join(out_dir, f"eval_{ds}_metrics.json")
    if os.path.exists(metrics_json):
        log(f"[SKIP] {exp_name} already completed.")
        return

    if time.time() >= TRAIN_DEADLINE_TS:
        log(f"[STOP] Reached TRAIN_DEADLINE before starting {exp_name}.")
        return

    ray_clean()
    local_ckpt_dir = os.path.join(LOCAL_CKPT_ROOT, exp_name)
    os.makedirs(local_ckpt_dir, exist_ok=True)
    # Archive old failed train.log if no ckpts exist
    train_log = os.path.join(out_dir, "train.log")
    if os.path.exists(train_log) and not find_latest_step_dir(local_ckpt_dir)[0]:
        os.replace(train_log, os.path.join(out_dir, "train_prev_oom.log"))

    cmd = build_grpo_cmd(st, local_ckpt_dir) if st["algo"] == "grpo" else build_dapo_cmd(st, local_ckpt_dir)
    t0 = time.time()
    log(f"[TRAIN START] {exp_name} (algo={st['algo']}, ds={ds}, max_pixels={st['max_pixels']})")
    rc = run_until(cmd, MARS, make_env(st["max_pixels"]), train_log, TRAIN_DEADLINE_TS)
    ray_clean()
    train_min = (time.time() - t0) / 60.0
    log(f"[TRAIN END] {exp_name} rc={rc} in {train_min:.1f} min")

    step_dir, step_num = find_latest_step_dir(local_ckpt_dir)
    if not step_dir:
        log(f"[WARN] No checkpoint found in {local_ckpt_dir} for {exp_name}")
        return

    actor_dir = os.path.join(step_dir, "actor")
    hf_dir = os.path.join(out_dir, "hf_model")
    merge_log = os.path.join(out_dir, "merge.log")
    log(f"[MERGE] {actor_dir} (step_{step_num}) -> {hf_dir}")
    mrc = merge_fsdp_to_hf(actor_dir, hf_dir, merge_log)
    if mrc != 0:
        log(f"[MERGE ERR] rc={mrc} for {exp_name}")
        return

    shutil.rmtree(local_ckpt_dir, ignore_errors=True)

    if time.time() < HARD_DEADLINE_TS:
        t_ev = time.time()
        pred_json = os.path.join(out_dir, f"pred_{ds}.json")
        eval_log = os.path.join(out_dir, f"eval_{ds}.log")
        eval_cmd = [
            PY, f"{MP}/scripts/eval_vllm_fast.py",
            "--model_path", hf_dir,
            "--question_path", st["eval_json"],
            "--output_path", pred_json,
            "--pred_type", st["pred_type"],
            "--miou_threshold", "0.5",
            "--max_pixels", str(st["max_pixels"]),
            "--max_new_tokens", str(st["eval_max_tokens"]),
        ]
        log(f"[EVAL] {exp_name} (step_{step_num}) on {ds}")
        erc = run_until(eval_cmd, MARS, make_env(st["max_pixels"]), eval_log, HARD_DEADLINE_TS)
        if erc == 0:
            m = parse_eval_log(eval_log)
            json.dump(m, open(metrics_json, "w"), indent=2)
            append_summary(exp_name, ds, f"step_{step_num} ({train_min:.0f}m)", m, (time.time() - t_ev) / 60.0)
            log(f"[EVAL DONE] {exp_name}: {m}")
        else:
            log(f"[EVAL WARN] rc={erc} for {exp_name}")


def main():
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(LOCAL_CKPT_ROOT, exist_ok=True)
    log("=== MARS SINGLE-H20 AFTERNOON PIPELINE STARTED ===")
    log(f"Train Deadline: {datetime.datetime.fromtimestamp(TRAIN_DEADLINE_TS)}")
    log(f"Hard  Deadline: {datetime.datetime.fromtimestamp(HARD_DEADLINE_TS)}")

    # Stage 0: Evaluate rescued mars_dapo_nuscenes step_25 model if not yet logged
    nu_dir = os.path.join(RUNS_DIR, "mars_dapo_nuscenes")
    nu_hf = os.path.join(nu_dir, "hf_model_step25")
    nu_metrics = os.path.join(nu_dir, "eval_nuscenes_step25_metrics.json")
    if os.path.isdir(nu_hf) and not os.path.exists(nu_metrics) and time.time() < TRAIN_DEADLINE_TS:
        t_ev = time.time()
        pred_json = os.path.join(nu_dir, "pred_nuscenes_step25.json")
        eval_log = os.path.join(nu_dir, "eval_nuscenes_step25.log")
        if os.path.exists(pred_json) and os.path.getsize(pred_json) > 100:
            eval_cmd = [
                PY, f"{MARS}/evaluation/eval_qwen.py",
                "--data_path", pred_json,
                "--pred_type", "vqa",
                "--miou_threshold", "0.5",
            ]
        else:
            eval_cmd = [
                PY, f"{MP}/scripts/eval_vllm_fast.py",
                "--model_path", nu_hf,
                "--question_path", f"{MARS}/data/questions/nuscenes_eval.json",
                "--output_path", pred_json,
                "--pred_type", "vqa",
                "--miou_threshold", "0.5",
                "--max_pixels", "451584",
                "--max_new_tokens", "1024",
            ]
        log("[EVAL] mars_dapo_nuscenes (step_25) on nuscenes")
        erc = run_until(eval_cmd, MARS, make_env(451584), eval_log, TRAIN_DEADLINE_TS)
        if erc == 0:
            m = parse_eval_log(eval_log)
            json.dump(m, open(nu_metrics, "w"), indent=2)
            append_summary("mars_dapo_nuscenes", "nuscenes", "step_25", m, (time.time() - t_ev) / 60.0)
            log(f"[EVAL DONE] mars_dapo_nuscenes step_25: {m}")

    for st in STAGES:
        if time.time() >= TRAIN_DEADLINE_TS:
            break
        run_stage(st)

    ray_clean()
    log("=== AFTERNOON PIPELINE FINISHED CLEANLY ===")


if __name__ == "__main__":
    main()
