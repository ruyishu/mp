#!/usr/bin/env python3
"""
11-Hour Action Pipeline until Tonight 22:00 CST (Hard Release at 21:48 CST).
Executes in strict priority order with zero GPU waste:
  0) Seamlessly waits for currently running CoT_SFT_Native LLVIP eval to finish (~10m left) & logs it.
  1) Phase A (~2.9h, 11:08 -> 14:00): Upgraded MVC-CoRL (v4 = MVC-Anchor + High-Compactness Co-Training
     Teacher Guidance + Blind-View Distractor-Trap Suppression) on all 3 VQA benchmarks:
       - mvc_corl_v4_spatialqa (28 steps + V=2..6 curve)
       - mvc_corl_v4_ocrvqa    (32 steps, 100 & 73 items)
       - mvc_corl_v4_nuscenes  (16 steps, 6-camera)
     (Directly compares against all 12 v2 baselines AND v3 MVC-Anchor-Only ablation!)
  2) Phase B (~4.4h, 14:00 -> 18:25): LLVIP (3,463-item RGB+Infrared Grounding) Core 4-Way Comparison:
       - vanilla_dapo_llvip, mars_mean_llvip, anchor_max_llvip, mvc_corl_v4_llvip (16 matched steps each)
  3) Phase C (~1.3h, 18:25 -> 19:45, 0 Training!): Table 2 Zero-Shot General Multi-Image Benchmarks
     (MUIRBench 1,126 / BLINK / Mantis / MMStar) + Figure 2 Haystack V=2->8 & Sensor Noise/Blur/Occlusion!
  4) Phase D (~2.0h, 19:45 -> 21:48): Standard GRPO Plug-and-Play (GRPO / GRPO+MARS / GRPO+MVC-CoRL)
     + Multi-Seed Variance (Seed 2027), followed by strict clean GPU release BEFORE 22:00 CST!
"""
import datetime
import glob
import json
import numpy as np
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
COT_SFT_LLVIP_MODEL = f"{MP}/runs_ema/cot_sft_llvip/hf_model"

RUNS_V2 = f"{MP}/runs_ema"
RUNS_V3 = f"{MP}/runs_v3"
LOCAL_CKPT_ROOT = "/tmp/mp_ckpts_v4"

MAIN_V3_MD = f"{MP}/RESULTS_V3_MAIN.md"
STRESS_V3_MD = f"{MP}/RESULTS_V3_GENERAL_AND_STRESS.md"
ABL_V3_MD = f"{MP}/RESULTS_V3_ABLATION_AND_SCALE.md"

TRAIN_DEADLINE_TS = datetime.datetime(2026, 11, 30, 21, 22, 0).timestamp()
HARD_DEADLINE_TS = datetime.datetime(2026, 11, 30, 21, 48, 0).timestamp()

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
        "est_eval_min": 3.0,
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
        "est_eval_min": 13.0,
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
        "est_eval_min": 4.5,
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
        "est_eval_min": 22.0,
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


def append_main_v3(method_name, anchor_mode, ds_tag, step_info, m, note):
    with open(MAIN_V3_MD, "a", encoding="utf-8") as f:
        u_acc = f"{m['union_acc']:.2f}" if m.get("union_acc") is not None else "-"
        m_acc = f"{m['multi_acc']:.2f}" if m.get("multi_acc") is not None else "-"
        mono_s = " / ".join(f"{x:.1f}" for x in m.get("mono_source_accs", [])) or "-"
        if m.get("multi_miou") is not None:
            u_iou = f"{m['union_miou']:.2f}" if m.get("union_miou") is not None else "-"
            iou_s = f"{u_iou} / {m['multi_miou']:.2f}"
        else:
            iou_s = "-"
        f.write(f"| {now_str()} | `{method_name}` | `{anchor_mode}` | `{ds_tag}` | {step_info} | **{u_acc}** | **{m_acc}** | {mono_s} | {iou_s} | {note} |\n")


def append_abl_v3(section_tag, hdr, sep, row):
    existing = open(ABL_V3_MD, "r", encoding="utf-8").read() if os.path.exists(ABL_V3_MD) else ""
    with open(ABL_V3_MD, "a", encoding="utf-8") as f:
        if not existing:
            f.write("# MVC-RL / MVC-CoRL Ablation, Plug-and-Play GRPO/DAPO & Multi-Seed Results (Tables 3 & 4)\n\n")
        if f"## {section_tag}" not in existing:
            f.write(f"\n## {section_tag}\n\n{hdr}\n{sep}\n")
        f.write(row + "\n")


def eval_single(model_path, q_json, tag, pred_type, max_pixels, out_dir, method_name, anchor_mode, step_info, append_cot=True, skip_union=False, write_main=True):
    metrics_file = os.path.join(out_dir, f"metrics_{tag}.json")
    if os.path.exists(metrics_file):
        log(f"[SKIP EVAL] {method_name} on {tag} already exists.")
        return json.load(open(metrics_file))
    if time.time() >= HARD_DEADLINE_TS - 120:
        return None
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
    rc = run_until(cmd, MARS, make_env(max_pixels), eval_log, HARD_DEADLINE_TS)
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
        if time.time() >= HARD_DEADLINE_TS - 120:
            break
        mv = eval_single(model_path, f"{MARS}/data/questions/spatialqa_v{v}_eval.json", f"spatialqa_v{v}", "vqa", 602112, out_dir, method_name, anchor_mode, "curve", True, True, False)
        scores[f"V{v}"] = mv["multi_acc"] if mv else 0.0
    with open(done_fp, "w") as f:
        json.dump(scores, f, indent=2)
    with open(STRESS_V3_MD, "a", encoding="utf-8") as f:
        v2, v3, v4, v6 = scores.get("V2", 0), scores.get("V3", 0), scores.get("V4", 0), scores.get("V6", 0)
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


def build_rl_cmd(exp_name, ds, anchor_mode, total_steps, save_freq, local_ckpt_dir, seed=42, mono_override=None, rl_backbone="dapo"):
    b = BENCHMARKS[ds]
    enable_mars = anchor_mode != "none"
    if mono_override is not None:
        mono_samples = int(mono_override)
    elif anchor_mode in ("mvc", "mvc_nocal", "mvc_corl", "evidential"):
        mono_samples = 2 if ds in ("nuscenes", "llvip") else 3
    else:
        mono_samples = 1

    model_init_path = COT_SFT_LLVIP_MODEL if (ds == "llvip" and os.path.isdir(COT_SFT_LLVIP_MODEL)) else (COT_SFT_MODEL if os.path.isdir(COT_SFT_MODEL) else BASE_MODEL)
    max_resp_len = 512 if ds == "llvip" else 768

    is_dapo = (rl_backbone == "dapo")
    clip_high = 0.28 if is_dapo else 0.20
    fg_enable = True if is_dapo else False
    overlong_enable = True if is_dapo else False

    # Stable KL=0.005 & lr=1e-6 to preserve <think>-<answer> alignment without binary drift
    lr_val = "1e-6"
    kl_val = "0.005"
    rescue_flag = True if anchor_mode == "mvc_corl" else False
    max_gen_batches = 2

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
        f"algorithm.enable_deadlock_rescue={rescue_flag}",
        "algorithm.use_kl_in_reward=False",
        f"algorithm.kl_ctrl.kl_coef={kl_val}",
        f"algorithm.filter_groups.enable={fg_enable}",
        f"algorithm.filter_groups.max_num_gen_batches={max_gen_batches}",
        "algorithm.filter_groups.metric=seq_reward",
        "actor_rollout_ref.actor.use_kl_loss=True",
        f"actor_rollout_ref.actor.kl_loss_coef={kl_val}",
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
        f"actor_rollout_ref.actor.optim.lr={lr_val}",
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
        f"reward_model.overlong_buffer.enable={overlong_enable}",
        "reward_model.overlong_buffer.len=256",
        "reward_model.overlong_buffer.penalty_factor=1.0",
        f"custom_reward_function.path={b['reward_script']}",
        "custom_reward_function.name=compute_score",
        "trainer.critic_warmup=0",
        'trainer.logger=["console","wandb"]',
        "trainer.project_name=MVC_CORL_V4",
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


def run_rl_and_eval(exp_name, ds, anchor_mode, total_steps, save_freq, seed=42, mono_override=None, rl_backbone="dapo", write_main=True, run_curve=False, step_dl=None):
    b = BENCHMARKS[ds]
    out_dir = os.path.join(RUNS_V3, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    primary_tag = "ocrvqa_100" if ds == "ocrvqa" else ds

    if os.path.exists(os.path.join(out_dir, f"metrics_{primary_tag}.json")):
        log(f"[SKIP RL] {exp_name} already completed.")
        m1 = json.load(open(os.path.join(out_dir, f"metrics_{primary_tag}.json")))
        m2 = json.load(open(os.path.join(out_dir, "metrics_ocrvqa_73.json"))) if (ds == "ocrvqa" and os.path.exists(os.path.join(out_dir, "metrics_ocrvqa_73.json"))) else None
        return m1, m2, 0.0

    eff_dl = min(TRAIN_DEADLINE_TS, step_dl) if step_dl else TRAIN_DEADLINE_TS
    if time.time() >= eff_dl - 180:
        log(f"[STOP] Insufficient time before train deadline for {exp_name}.")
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
    rc = run_until(cmd, MARS, make_env(b["train_max_pixels"], w_log), train_log, eff_dl)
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
    if ds == "ocrvqa" and time.time() < HARD_DEADLINE_TS - 180:
        m2 = eval_single(hf_dir, b["eval_json_73"], "ocrvqa_73", "vqa", b["eval_max_pixels"], out_dir, exp_name, anchor_mode, f"step_{step_num} ({train_min:.0f}m)", True, False, write_main)
    if run_curve and time.time() < HARD_DEADLINE_TS - 300:
        run_spatialqa_curve(hf_dir, out_dir, exp_name, anchor_mode)
    return m1, m2, train_min


def wait_for_running_llvip_sft_eval(pid_eval: int):
    """Waits cleanly if CoT_SFT_Native LLVIP eval (PID 586972) is still running so 0 work is lost."""
    while pid_eval > 0 and os.path.exists(f"/proc/{pid_eval}"):
        log(f"[WAIT] Waiting for in-flight CoT_SFT_Native LLVIP eval PID {pid_eval} to finish...")
        time.sleep(15)
    m_fp = f"{RUNS_V3}/cot_sft_llvip/metrics_llvip.json"
    if os.path.exists(m_fp):
        cur_md = open(MAIN_V3_MD, "r", encoding="utf-8").read() if os.path.exists(MAIN_V3_MD) else ""
        if "`CoT_SFT_Native`" not in cur_md:
            append_main_v3("CoT_SFT_Native", "sft", "llvip", "1ep", json.load(open(m_fp)), "native-1280x1024")
            log("[OK] Logged completed CoT_SFT_Native LLVIP metrics to RESULTS_V3_MAIN.md")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait_pid", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(RUNS_V3, exist_ok=True)
    os.makedirs(LOCAL_CKPT_ROOT, exist_ok=True)
    log("=== 11-HOUR MVC-CORL (V4) ACTION PIPELINE STARTED (HARD STOP <= 21:48 CST) ===")

    if args.wait_pid > 0:
        while os.path.exists(f"/proc/{args.wait_pid}"):
            log(f"[WAIT] Waiting for in-flight eval PID {args.wait_pid} to finish...")
            time.sleep(10)

    # Ensure CoT_SFT_Native LLVIP eval and finishing mvc_corl_v4_ocrvqa evals (100 & 73) are 100% logged!
    if os.path.isdir(COT_SFT_LLVIP_MODEL):
        eval_single(COT_SFT_LLVIP_MODEL, BENCHMARKS["llvip"]["eval_json"], "llvip", "grounding", 0, f"{RUNS_V3}/cot_sft_llvip", "CoT_SFT_Native", "sft", "1ep", True, True, True)

    ocr_v4_hf = f"{RUNS_V3}/mvc_corl_v4_ocrvqa/hf_model"
    if os.path.isdir(ocr_v4_hf):
        eval_single(ocr_v4_hf, BENCHMARKS["ocrvqa"]["eval_json"], "ocrvqa_100", "vqa", BENCHMARKS["ocrvqa"]["eval_max_pixels"], f"{RUNS_V3}/mvc_corl_v4_ocrvqa", "mvc_corl_v4_ocrvqa", "mvc_corl", "step_32 (61m)", True, False, True)
        eval_single(ocr_v4_hf, BENCHMARKS["ocrvqa"]["eval_json_73"], "ocrvqa_73", "vqa", BENCHMARKS["ocrvqa"]["eval_max_pixels"], f"{RUNS_V3}/mvc_corl_v4_ocrvqa", "mvc_corl_v4_ocrvqa", "mvc_corl", "step_32 (61m)", True, False, True)

    # =========================================================================
    # PRIORITY 1 (~14:10 -> ~18:05): LLVIP (3,463 items, RGB+Infrared) Core Suite!
    # Run Vanilla, MARS, MVC-CoRL (fixed) first so Core 3-Way is guaranteed before 17:30, then Hard Max!
    # =========================================================================
    log("=== [PRIORITY 1] Running LLVIP (3,463-item RGB+Infrared Grounding) Core Suite ===")
    llvip_modes = [
        ("none", "vanilla_dapo_llvip"),
        ("mean", "mars_mean_llvip"),
        ("mvc_corl", "mvc_corl_v4_llvip"),
        ("max", "anchor_max_llvip"),
    ]
    llvip_4th_cutoff = datetime.datetime(2026, 11, 30, 17, 40, 0).timestamp()
    llvip_suite_end = datetime.datetime(2026, 11, 30, 18, 50, 0).timestamp()
    for idx_l, (mode_l, lbl_l) in enumerate(llvip_modes):
        if idx_l == 3 and time.time() >= llvip_4th_cutoff:
            log(f"[TIME GUARD] Skipping 4th LLVIP baseline {lbl_l} after 17:40 to protect Table 2 & GRPO!")
            break
        rem_l = len(llvip_modes) - idx_l
        avail_sec = max(2100.0, llvip_suite_end - time.time() - rem_l * 28.0 * 60.0)
        dl_l = time.time() + max(2400.0, (avail_sec / max(1, rem_l)) * 1.25)
        run_rl_and_eval(lbl_l, "llvip", mode_l, total_steps=16, save_freq=8, seed=42, step_dl=dl_l)

    # =========================================================================
    # PRIORITY 2 (~18:05 -> ~19:20, 0 Training!): Table 2 General Benchmarks + Fig 2 Stress!
    # =========================================================================
    log("=== [PRIORITY 2] Zero-Shot General Multi-Image Benchmarks (MUIRBench/BLINK/Mantis/MMStar) & Stress Tests ===")
    stress_models = [
        ("Base_Qwen2.5-VL-3B", BASE_MODEL, False, f"{RUNS_V3}/stress_base"),
        ("Vanilla_DAPO", f"{RUNS_V2}/vanilla_dapo_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_vanilla"),
        ("MARS_Mean", f"{RUNS_V2}/mars_mean_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_mars"),
        ("Hard_Max", f"{RUNS_V2}/anchor_max_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_max"),
        ("MVC_Anchor_v3", f"{RUNS_V3}/mvc_rl_v3_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_mvc_v3"),
        ("MVC_CoRL_v4_Ours", f"{RUNS_V3}/mvc_corl_v4_ocrvqa/hf_model", True, f"{RUNS_V3}/stress_mvc_corl_v4"),
    ]
    for m_label, m_path, use_cot, s_out in stress_models:
        if time.time() >= HARD_DEADLINE_TS - 300:
            break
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
            run_until(cmd_s, MARS, make_env(0), os.path.join(s_out, "stress_eval.log"), HARD_DEADLINE_TS)

    # In-domain nuScenes physical sensor degradation (Gaussian Noise / Blur / Blackout)
    for m_label, m_path, s_out in [
        ("Vanilla_DAPO_nuScenes", f"{RUNS_V2}/vanilla_dapo_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_vanilla"),
        ("MARS_Mean_nuScenes", f"{RUNS_V2}/mars_mean_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_mars"),
        ("Hard_Max_nuScenes", f"{RUNS_V2}/anchor_max_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_max"),
        ("MVC_RL_Ours_nuScenes", f"{RUNS_V3}/mvc_rl_v3_nuscenes/hf_model", f"{RUNS_V3}/deg_nus_mvc_v3"),
    ]:
        if time.time() >= HARD_DEADLINE_TS - 240:
            break
        if os.path.isdir(m_path):
            cmd_d = [
                PY, f"{MP}/scripts/eval_general_and_stress_v3.py",
                "--model_path", m_path,
                "--method_name", m_label,
                "--out_dir", s_out,
                "--mode", "degradation",
                "--append_cot",
            ]
            run_until(cmd_d, MARS, make_env(0), os.path.join(s_out, "deg_eval.log"), HARD_DEADLINE_TS)

    # =========================================================================
    # PRIORITY 3 (~19:20 -> 21:48): Standard GRPO Plug-and-Play + Fixed SpatialQA + Seed 2027
    # =========================================================================
    log("=== [PRIORITY 3] Standard GRPO Plug-and-Play & Fixed SpatialQA / Seed-2027 (Until 21:22 Train Cutoff) ===")
    for mode_g, name_g in [("none", "grpo_vanilla_ocrvqa"), ("mean", "grpo_mars_ocrvqa"), ("mvc_corl", "grpo_mvc_corl_ocrvqa")]:
        if time.time() >= TRAIN_DEADLINE_TS - 1200:
            break
        mg1, mg2, t_g = run_rl_and_eval(name_g, "ocrvqa", mode_g, total_steps=28, save_freq=14, seed=42, rl_backbone="grpo", write_main=False)
        if mg1:
            extra_s = f" (73: **{mg2['multi_acc']:.2f}%**)" if mg2 else ""
            append_abl_v3(
                "Table 3a: Plug-and-Play Generalization on Standard GRPO Backbone",
                "| Experiment | Backbone | Anchor | Dataset | Multi (%) | Union (%) | Note |",
                "|---|---|---|---|---:|---:|---|",
                f"| `{name_g}` | `GRPO` | `{mode_g}` | `ocrvqa` | **{mg1['multi_acc']:.2f}** | {mg1.get('union_acc', 0):.2f} | {t_g:.1f}m{extra_s} |",
            )

    # Re-run SpatialQA with binary-bias bug fixed if >= 45m remain before train cutoff
    if time.time() < TRAIN_DEADLINE_TS - 2700:
        run_rl_and_eval("mvc_corl_v4fix_spatialqa", "spatialqa", "mvc_corl", total_steps=24, save_freq=12, seed=42, run_curve=True)

    for mode_s, base_lbl in [("mean", "mars_mean"), ("mvc_corl", "mvc_corl_v4")]:
        if time.time() >= TRAIN_DEADLINE_TS - 1200:
            break
        exp_s = f"{base_lbl}_ocrvqa_s2027"
        ms1, ms2, _ = run_rl_and_eval(exp_s, "ocrvqa", mode_s, total_steps=28, save_freq=14, seed=2027, write_main=False)
        if ms1:
            append_abl_v3(
                "Table 3b: Multi-Seed Statistical Significance (Seed 2027 on OCR-VQA)",
                "| Experiment | Mode | Seed | OCR-VQA_100 (%) | OCR-VQA_73 (%) |",
                "|---|---|---:|---:|---:|",
                f"| `{exp_s}` | `{mode_s}` | 2027 | **{ms1['multi_acc']:.2f}** | **{ms2['multi_acc'] if ms2 else 0:.2f}** |",
            )

    ray_clean()
    log("=== 11-HOUR MVC-CORL (V4) PIPELINE FINISHED CLEANLY BEFORE 22:00 DEADLINE ===")


if __name__ == "__main__":
    main()
