#!/usr/bin/env python3
"""
Clean v5 Bugfix Verification Runner (`run_v5_bugfix_verify.py`):
  Stage 1 (~1.8h): `noisy_v4_imvc_push_v5` (32 steps, Seed=42 on `ocrvqa_noisy_v4`)
     - Exact apples-to-apples re-run against existing `noisy_v4_vanilla (62%)`, `noisy_v4_mars (57%)`,
       and `noisy_v4_papo_all (69%)` with ALL 5 bugs fixed!
     - Evaluates Haystack (V=2,4,6,8) + General OOD (MUIRBench, BLINK, Mantis, MMStar).
  Stage 2 (~1.9h, optional): `noisy_v4_imvc_bico_v5` (with fixed _c_ok Pull, gamma_pull=0.01)
     OR `wellposed_v4` 3-way comparison (`MARS` vs `PAPO-Multi` vs `IMVC-v5`).
"""
import argparse
import datetime
import glob
import json
import os
import shutil
import subprocess
import time

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
PY = "/tmp/mp_env/bin/python"
RAY_BIN = "/tmp/mp_env/bin/ray"
BASE_MODEL = f"{MP}/models/Qwen2.5-VL-3B-Instruct"
COT_SFT_MODEL = f"{MP}/runs_ema/cot_sft/hf_model"
RUNS_V3 = f"{MP}/runs_v3"
LOCAL_CKPT_ROOT = "/tmp/mp_ckpts_v5"
REPORT_MD = f"{MP}/RESULTS_V5_BUGFIX_VERIFY.md"


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now_str()}] {msg}", flush=True)


def ray_clean():
    subprocess.run([RAY_BIN, "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)


def make_env(max_pixels=0, contrast_mode="", gamma_push="0.03", gamma_pull="0.01", eta="0.003", clip="1.2"):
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


def run_cmd(cmd, cwd, env, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== START {now_str()} ===\nCMD: {' '.join(cmd)}\n\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        return proc.wait()


def find_latest_step_dir(ckpt_dir):
    cands = [p for p in glob.glob(os.path.join(ckpt_dir, "global_step_*")) if os.path.isdir(os.path.join(p, "actor"))]
    if not cands:
        return None, 0
    cands.sort(key=lambda p: int(p.split("global_step_")[-1]))
    return cands[-1], int(cands[-1].split("global_step_")[-1])


def merge_fsdp_to_hf(actor_ckpt_dir, target_hf_dir, log_path):
    src_hf_dir = os.path.join(actor_ckpt_dir, "huggingface")
    cmd = [PY, f"{MARS}/scripts/model_merger.py", "--backend", "fsdp", "--local_dir", actor_ckpt_dir, "--hf_model_path", src_hf_dir]
    rc = run_cmd(cmd, MARS, make_env(0, ""), log_path)
    if rc != 0:
        return rc
    for extra_fn in ["preprocessor_config.json", "chat_template.json", "video_preprocessor_config.json"]:
        s, d = os.path.join(BASE_MODEL, extra_fn), os.path.join(src_hf_dir, extra_fn)
        if os.path.isfile(s) and not os.path.isfile(d):
            shutil.copy2(s, d)
    shutil.rmtree(target_hf_dir, ignore_errors=True)
    shutil.copytree(src_hf_dir, target_hf_dir)
    return 0


def train_and_eval(exp_name, ds_sub, num_image, anchor_mode, mono_samples, contrast_mode, gamma_pull="0.01", total_steps=32, save_freq=16, seed=42):
    out_dir = os.path.join(RUNS_V3, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    hf_dir = os.path.join(out_dir, "hf_model")
    ds_dir = f"{MP}/data/MARS/rl_data_ema/{ds_sub}"

    if not (os.path.isdir(hf_dir) and os.path.exists(os.path.join(hf_dir, "config.json"))):
        ray_clean()
        local_ckpt = os.path.join(LOCAL_CKPT_ROOT, exp_name)
        shutil.rmtree(local_ckpt, ignore_errors=True)
        os.makedirs(local_ckpt, exist_ok=True)

        cmd = [
            PY, "-m", "recipe.dapo.main_dapo",
            f"data.train_files={ds_dir}/train.parquet",
            f"data.val_files={ds_dir}/test.parquet",
            "data.prompt_key=prompt",
            "data.truncation=error",
            "data.filter_overlong_prompts=False",
            "data.train_batch_size=16",
            "data.gen_batch_size=32",
            "data.max_prompt_length=5120",
            "data.max_response_length=2048",
            f"data.num_image={num_image}",
            f"+data.seed={seed}",
            "actor_rollout_ref.rollout.n=8",
            "algorithm.adv_estimator=grpo",
            "algorithm.use_kl_in_reward=False",
            "algorithm.kl_ctrl.kl_coef=0.0",
            "actor_rollout_ref.actor.use_kl_loss=True",
            "actor_rollout_ref.actor.kl_loss_coef=0.01",
            "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
            "actor_rollout_ref.actor.clip_ratio_low=0.2",
            "actor_rollout_ref.actor.clip_ratio_high=0.28",
            "actor_rollout_ref.actor.clip_ratio_c=10.0",
            "algorithm.filter_groups.enable=True",
            "algorithm.filter_groups.max_num_gen_batches=6",
            "algorithm.filter_groups.metric=seq_final_reward",
            "actor_rollout_ref.model.use_remove_padding=True",
            "actor_rollout_ref.actor.use_dynamic_bsz=True",
            "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True",
            "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True",
            "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384",
            "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384",
            "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384",
            f"actor_rollout_ref.model.path={COT_SFT_MODEL}",
            "actor_rollout_ref.model.enable_gradient_checkpointing=True",
            "actor_rollout_ref.actor.optim.lr=1e-6",
            "actor_rollout_ref.actor.optim.lr_warmup_steps=5",
            "actor_rollout_ref.actor.optim.weight_decay=0.1",
            "actor_rollout_ref.actor.ppo_mini_batch_size=16",
            "actor_rollout_ref.actor.fsdp_config.param_offload=True",
            "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
            "actor_rollout_ref.actor.entropy_coeff=0",
            "actor_rollout_ref.actor.grad_clip=1.0",
            "actor_rollout_ref.actor.loss_agg_mode=token-mean",
            "actor_rollout_ref.actor.ulysses_sequence_parallel_size=1",
            "actor_rollout_ref.rollout.gpu_memory_utilization=0.65",
            "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
            "actor_rollout_ref.rollout.enable_chunked_prefill=True",
            "actor_rollout_ref.rollout.max_num_batched_tokens=16384",
            "actor_rollout_ref.rollout.temperature=1.0",
            "actor_rollout_ref.rollout.top_p=1.0",
            "actor_rollout_ref.rollout.top_k=-1",
            "actor_rollout_ref.rollout.val_kwargs.temperature=0.0",
            "actor_rollout_ref.rollout.val_kwargs.top_p=1.0",
            "actor_rollout_ref.rollout.val_kwargs.top_k=-1",
            "actor_rollout_ref.rollout.val_kwargs.do_sample=False",
            "actor_rollout_ref.rollout.val_kwargs.n=1",
            "actor_rollout_ref.ref.fsdp_config.param_offload=True",
            "actor_rollout_ref.ref.ulysses_sequence_parallel_size=1",
            "reward_model.reward_manager=dapo",
            "reward_model.overlong_buffer.enable=True",
            "reward_model.overlong_buffer.len=1024",
            "reward_model.overlong_buffer.penalty_factor=1.0",
            'trainer.logger=["console"]',
            "trainer.project_name=IMVC_V5",
            f"trainer.experiment_name={exp_name}",
            "trainer.n_gpus_per_node=1",
            "trainer.nnodes=1",
            "trainer.val_before_train=False",
            "trainer.test_freq=-1",
            f"trainer.save_freq={save_freq}",
            f"trainer.total_training_steps={total_steps}",
            "trainer.total_epochs=15",
            f"trainer.default_local_dir={local_ckpt}",
            "trainer.resume_mode=disable",
            f"+algorithm.mono_anchor_mode={anchor_mode}",
            f"+algorithm.mono_samples_per_view={mono_samples}",
            "+algorithm.fmt_reward_max=0.5",
            "+algorithm.enable_deadlock_rescue=False",
        ]
        log(f"[TRAIN START] {exp_name} (ds={ds_sub}, anchor={anchor_mode}, contrast={contrast_mode})")
        t0 = time.time()
        rc = run_cmd(cmd, MARS, make_env(401408, contrast_mode, "0.03", gamma_pull, "0.003", "1.2"), os.path.join(out_dir, "train.log"))
        ray_clean()
        log(f"[TRAIN END] {exp_name} rc={rc} in {(time.time()-t0)/60:.1f}m")
        step_dir, step_n = find_latest_step_dir(local_ckpt)
        assert step_dir is not None, f"No checkpoint found in {local_ckpt}"
        mrc = merge_fsdp_to_hf(os.path.join(step_dir, "actor"), hf_dir, os.path.join(out_dir, "merge.log"))
        assert mrc == 0, f"Merge failed rc={mrc}"
        shutil.rmtree(local_ckpt, ignore_errors=True)

    # Evaluate Haystack + General OOD
    for mode, lfn in [("haystack", "eval_haystack.log"), ("general", "eval_general.log")]:
        ecmd = [
            PY, f"{MP}/scripts/eval_general_and_stress_v3.py",
            "--model_path", hf_dir,
            "--method_name", exp_name,
            "--out_dir", out_dir,
            "--mode", mode,
            "--append_cot",
        ]
        run_cmd(ecmd, MARS, make_env(0, ""), os.path.join(out_dir, lfn))
    ray_clean()
    h = json.load(open(os.path.join(out_dir, "v3_haystack_scaling.json"))) if os.path.exists(os.path.join(out_dir, "v3_haystack_scaling.json")) else {}
    g = json.load(open(os.path.join(out_dir, "v3_general_ood.json"))) if os.path.exists(os.path.join(out_dir, "v3_general_ood.json")) else {}
    log(f"[DONE] {exp_name}: haystack={h} | ood={g}")
    with open(REPORT_MD, "a", encoding="utf-8") as rf:
        rf.write(f"- `{exp_name}` ({now_str()}): Haystack={h} | OOD={g}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="push_then_bico", choices=["push_only", "push_then_bico", "wellposed_duel"])
    args = ap.parse_args()
    if args.suite in ("push_only", "push_then_bico"):
        train_and_eval("noisy_v4_imvc_push_v5", "ocrvqa_noisy_v4", 4, "mvc", 2, "imvc_waste", "0.0", 32, 16, 42)
    if args.suite == "push_then_bico":
        train_and_eval("noisy_v4_imvc_bico_v5", "ocrvqa_noisy_v4", 4, "mvc", 2, "imvc_bidir", "0.01", 32, 16, 42)
    elif args.suite == "wellposed_duel":
        train_and_eval("wellposed_v4_mars", "ocrvqa_wellposed_v4", 4, "mean", 1, "", "0.0", 32, 16, 42)
        train_and_eval("wellposed_v4_papo_all", "ocrvqa_wellposed_v4", 4, "none", 1, "blacken_all", "0.0", 32, 16, 42)
        train_and_eval("wellposed_v4_imvc_push_v5", "ocrvqa_wellposed_v4", 4, "mvc", 2, "imvc_waste", "0.0", 32, 16, 42)
