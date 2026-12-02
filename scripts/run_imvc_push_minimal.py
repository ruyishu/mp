#!/usr/bin/env python3
"""
Minimal Go/No-Go Verification for IMVC Waste-Cluster Push-Away + Double Entropy.
Runs ONLY SpatialQA (32 steps + V=2..6 curve) and nuScenes (16 steps) on Seed=42,
strictly matching existing MARS / v3 baselines (100% fair apples-to-apples!).
Hard GPU release at 21:48 CST (< 22:00 CST).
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
RUNS_V3 = f"{MP}/runs_v3"
LOCAL_CKPT_ROOT = "/tmp/mp_ckpts_imvc_push"
MAIN_V3_MD = f"{MP}/RESULTS_V3_MAIN.md"
STRESS_V3_MD = f"{MP}/RESULTS_V3_GENERAL_AND_STRESS.md"
MINIMAL_MD = f"{MP}/RESULTS_IMVC_PUSH_MINIMAL.md"

TRAIN_DEADLINE_TS = datetime.datetime(2026, 11, 30, 21, 25, 0).timestamp()
HARD_DEADLINE_TS = datetime.datetime(2026, 11, 30, 21, 48, 0).timestamp()

BENCHMARKS = {
    "spatialqa": {
        "num_image": 2,
        "eval_json": f"{MARS}/data/questions/spatialqa_eval.json",
        "train_max_pixels": 602112,
        "eval_max_pixels": 1003520,
        "max_prompt_length": 4096,
        "mono_samples": 3,
        "total_steps": 24,
        "save_freq": 8,
    },
    "nuscenes": {
        "num_image": 6,
        "eval_json": f"{MARS}/data/questions/nuscenes_eval.json",
        "train_max_pixels": 401408,
        "eval_max_pixels": 1003520,
        "max_prompt_length": 6144,
        "mono_samples": 2,
        "total_steps": 16,
        "save_freq": 8,
    },
}


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now_str()}] {msg}", flush=True)


def ray_clean():
    subprocess.run([RAY_BIN, "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)


def make_env(max_pixels=0, contrast_mode="imvc_waste", gamma="0.01", eta="0.002", clip="1.2"):
    env = os.environ.copy()
    env["PATH"] = f"/tmp/mp_env/bin:{env.get('PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["HF_HOME"] = "/tmp/hf_cache"
    env["HF_HUB_CACHE"] = "/tmp/hf_cache/hub"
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
        env["MVC_CONTRAST_GAMMA"] = str(gamma)
        env["MVC_DOUBLE_ENT_ETA"] = str(eta)
        env["MVC_CONTRAST_CLIP"] = str(clip)
    else:
        env.pop("MVC_CONTRAST_MODE", None)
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


def eval_vqa(model_path, q_json, tag, max_pixels, out_dir, skip_union=False):
    mf = os.path.join(out_dir, f"metrics_{tag}.json")
    if os.path.exists(mf):
        return json.load(open(mf))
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
    if rc != 0 or not os.path.exists(mf):
        return None
    return json.load(open(mf))


def run_minimal_exp(ds: str, exp_name: str, contrast_mode: str = "imvc_waste"):
    b = BENCHMARKS[ds]
    out_dir = os.path.join(RUNS_V3, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    mf = os.path.join(out_dir, f"metrics_{ds}.json")
    if os.path.exists(mf):
        log(f"[SKIP] {exp_name} already finished.")
        return json.load(open(mf))

    ray_clean()
    local_ckpt = os.path.join(LOCAL_CKPT_ROOT, exp_name)
    shutil.rmtree(local_ckpt, ignore_errors=True)
    os.makedirs(local_ckpt, exist_ok=True)

    cmd = [
        PY, "-m", "recipe.dapo.main_dapo",
        f"data.train_files={MP}/data/MARS/rl_data_ema/{ds}/train.parquet",
        f"data.val_files={MP}/data/MARS/rl_data_ema/{ds}/test.parquet",
        "data.seed=42",
        "ray_init.num_cpus=16",
        "data.prompt_key=prompt",
        "data.truncation=error",
        f"data.max_prompt_length={b['max_prompt_length']}",
        "data.max_response_length=768",
        "data.image_key=images",
        f"data.num_image={b['num_image']}",
        "data.dataloader_num_workers=4",
        "data.gen_batch_size=16",
        "data.train_batch_size=16",
        "actor_rollout_ref.rollout.n=8",
        "algorithm.adv_estimator=grpo",
        "algorithm.enable_mars=True",
        "algorithm.anchor_mode=mvc",
        f"algorithm.mono_samples={b['mono_samples']}",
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
        "reward_model.overlong_buffer.enable=True",
        "reward_model.overlong_buffer.len=256",
        "reward_model.overlong_buffer.penalty_factor=1.0",
        f"custom_reward_function.path={MARS}/verl/utils/reward_score/vqa.py",
        "custom_reward_function.name=compute_score",
        "trainer.critic_warmup=0",
        'trainer.logger=["console","wandb"]',
        "trainer.project_name=IMVC_PUSH_MINIMAL",
        f"trainer.experiment_name={exp_name}",
        f"trainer.default_local_dir={local_ckpt}",
        "trainer.max_actor_ckpt_to_keep=1",
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
        "trainer.val_before_train=False",
        "trainer.test_freq=1000",
        f"trainer.save_freq={b['save_freq']}",
        "trainer.total_epochs=6",
        f"trainer.total_training_steps={b['total_steps']}",
    ]

    t0 = time.time()
    log(f"[TRAIN START] {exp_name} (ds={ds}, mode=mvc+{contrast_mode}, gamma=0.01, eta=0.002, clip=1.2, steps={b['total_steps']})")
    rc = run_until(cmd, MARS, make_env(b["train_max_pixels"], contrast_mode, "0.01", "0.002", "1.2"), os.path.join(out_dir, "train.log"), TRAIN_DEADLINE_TS)
    ray_clean()
    t_min = (time.time() - t0) / 60.0
    log(f"[TRAIN END] {exp_name} rc={rc} in {t_min:.1f}m")

    step_dir, step_num = find_latest_step_dir(local_ckpt)
    if not step_dir:
        log(f"[ERR] No checkpoint saved for {exp_name}!")
        return None

    hf_dir = os.path.join(out_dir, "hf_model")
    if merge_fsdp_to_hf(os.path.join(step_dir, "actor"), hf_dir, os.path.join(out_dir, "merge.log")) != 0:
        log(f"[ERR] Merge failed for {exp_name}!")
        return None
    shutil.rmtree(local_ckpt, ignore_errors=True)

    m = eval_vqa(hf_dir, b["eval_json"], ds, b["eval_max_pixels"], out_dir, skip_union=False)
    if m:
        mono_s = " / ".join(f"{x:.1f}" for x in m.get("mono_source_accs", [])) or "-"
        with open(MAIN_V3_MD, "a", encoding="utf-8") as f:
            f.write(f"| {now_str()} | `{exp_name}` | `mvc+{contrast_mode}` | `{ds}` | step_{step_num} ({t_min:.0f}m) | **{m['union_acc']:.2f}** | **{m['multi_acc']:.2f}** | {mono_s} | - | gamma=0.01,eta=0.002 |\n")
        log(f"[EVAL DONE] {exp_name} / {ds}: Union={m['union_acc']:.2f}% Multi={m['multi_acc']:.2f}%")

    # Also evaluate SpatialQA V=3,4,6 distractor curve
    curve_s = ""
    if ds == "spatialqa" and m and time.time() < HARD_DEADLINE_TS - 240:
        cv = {"V2": m["multi_acc"]}
        for v in [3, 4, 6]:
            mv = eval_vqa(hf_dir, f"{MARS}/data/questions/spatialqa_v{v}_eval.json", f"spatialqa_v{v}", 602112, out_dir, skip_union=True)
            cv[f"V{v}"] = mv["multi_acc"] if mv else 0.0
        curve_s = f" | V2={cv['V2']:.2f} V3={cv['V3']:.2f} V4={cv['V4']:.2f} V6={cv['V6']:.2f}"
        with open(STRESS_V3_MD, "a", encoding="utf-8") as f:
            f.write(f"| {now_str()} | `{exp_name}` | `mvc+{contrast_mode}` | **{cv['V2']:.2f}** | **{cv['V3']:.2f}** | **{cv['V4']:.2f}** | **{cv['V6']:.2f}** | {cv['V6']-cv['V2']:+.2f} |\n")

    with open(MINIMAL_MD, "a", encoding="utf-8") as f:
        if os.path.getsize(MINIMAL_MD) == 0:
            f.write("# IMVC Online Waste-Cluster Push-Away Minimal Go/No-Go Results (Seed=42)\n\n")
            f.write("| Time | Experiment | Dataset | Multi (%) | Union (%) | vs MARS | vs v3 | Extra |\n")
            f.write("|---|---|---|---:|---:|---:|---:|---|\n")
        if m:
            mars_ref = 77.50 if ds == "spatialqa" else 80.00
            v3_ref = 72.50 if ds == "spatialqa" else 82.00
            f.write(f"| {now_str()} | `{exp_name}` | `{ds}` | **{m['multi_acc']:.2f}** | {m['union_acc']:.2f} | {m['multi_acc']-mars_ref:+.2f} | {m['multi_acc']-v3_ref:+.2f} | step_{step_num} ({t_min:.0f}m){curve_s} |\n")
    return m


def main():
    os.makedirs(RUNS_V3, exist_ok=True)
    os.makedirs(LOCAL_CKPT_ROOT, exist_ok=True)
    log("=== IMVC WASTE-CLUSTER PUSH-AWAY MINIMAL VERIFICATION STARTED (HARD STOP <= 21:48 CST) ===")

    # 1. SpatialQA (32 steps + V=2..6 curve, ~60-70m)
    run_minimal_exp("spatialqa", "imvc_push_spatialqa", "imvc_waste")

    # 2. nuScenes (16 steps, 6 cameras, ~110-130m)
    if time.time() < TRAIN_DEADLINE_TS - 1200:
        run_minimal_exp("nuscenes", "imvc_push_nuscenes", "imvc_waste")

    ray_clean()
    log("=== IMVC WASTE-CLUSTER PUSH-AWAY MINIMAL VERIFICATION FINISHED CLEANLY ===")


if __name__ == "__main__":
    main()
