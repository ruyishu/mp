#!/usr/bin/env python3
"""
Master 24-Hour Pipeline (v2) for Evidential Mono-Anchor (EMA) (until 2026-11-29 17:52 CST).
Resumes cleanly from already-completed Base & VQA CoT-SFT results, fixes:
  1) dapo_trainer.yaml Hydra data.seed & Deadlock Rescue multimodal prompt alignment
  2) Native-resolution (1280x1024) CoT-SFT checkpoint for LLVIP (cot_sft_llvip)
  3) Full 5-way matched comparison (none / mean / max / asterism / evidential) across ALL 4 benchmarks
     + SpatialQA Anti-Distractor Scaling Curve (V = 2, 3, 4, 6) + Seed-2027 variance runs.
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
COT_SFT_LLVIP_MODEL = f"{MP}/runs_ema/cot_sft_llvip/hf_model"
RUNS_DIR = f"{MP}/runs_ema"
LOCAL_CKPT_ROOT = "/tmp/mp_ckpts_ema"
MAIN_MD = f"{MP}/RESULTS_EMA_MAIN.md"
CURVE_MD = f"{MP}/RESULTS_DISTRACTOR_CURVE.md"

TRAIN_DEADLINE_TS = datetime.datetime(2026, 11, 29, 17, 10, 0).timestamp()
HARD_DEADLINE_TS = datetime.datetime(2026, 11, 29, 17, 52, 0).timestamp()

BENCHMARKS = {
    "spatialqa": {
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/vqa.py",
        "eval_json": f"{MARS}/data/questions/spatialqa_eval.json",
        "pred_type": "vqa",
        "train_max_pixels": 602112,
        "eval_max_pixels": 1003520,
        "max_prompt_length": 4096,
        "est_eval_min": 3.0,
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
        "est_eval_min": 13.0,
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
        "est_eval_min": 4.0,
        "skip_union_eval": False,
    },
    "llvip": {
        "num_image": 2,
        "reward_script": f"{MARS}/verl/utils/reward_score/grounding.py",
        "eval_json": f"{MARS}/data/questions/llvip_eval.json",
        "pred_type": "grounding",
        "train_max_pixels": 0,  # Native 1280x1024 for exact pixel-coordinate grounding
        "eval_max_pixels": 0,
        "max_prompt_length": 6144,
        "est_eval_min": 24.0,
        "skip_union_eval": True,  # Full 3463-item Multi Acc@0.5 & mIoU (~22 min instead of 74 min)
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
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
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
            time.sleep(10)
        return proc.returncode


def append_main_md(method_name, anchor_mode, ds_tag, step_info, m, elapsed_min):
    need_hdr = not os.path.exists(MAIN_MD)
    with open(MAIN_MD, "a", encoding="utf-8") as f:
        if need_hdr:
            f.write("# Evidential Mono-Anchor (EMA) Main Results (Qwen2.5-VL-3B)\n\n")
            f.write("| Time | Method | Anchor Mode | Benchmark | Step | Union (%) | Multi (%) | Per-Source Mono (%) | mIoU (U / M) | Eval (m) |\n")
            f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        u_acc = f"{m['union_acc']:.2f}" if m.get("union_acc") is not None else "-"
        m_acc = f"{m['multi_acc']:.2f}" if m.get("multi_acc") is not None else "-"
        mono_s = " / ".join(f"{x:.1f}" for x in m.get("mono_source_accs", [])) or "-"
        if m.get("multi_miou") is not None:
            u_iou = f"{m['union_miou']:.2f}" if m.get("union_miou") is not None else "-"
            iou_s = f"{u_iou} / {m['multi_miou']:.2f}"
        else:
            iou_s = "-"
        f.write(f"| {now_str()} | `{method_name}` | `{anchor_mode}` | `{ds_tag}` | {step_info} | **{u_acc}** | **{m_acc}** | {mono_s} | {iou_s} | {elapsed_min:.1f} |\n")


def clean_stale_llvip_sft_row():
    if not os.path.exists(MAIN_MD):
        return
    lines = open(MAIN_MD, "r", encoding="utf-8").readlines()
    kept = [ln for ln in lines if not ("`CoT_SFT`" in ln and "`llvip`" in ln and "**1.79**" in ln)]
    if len(kept) != len(lines):
        with open(MAIN_MD, "w", encoding="utf-8") as f:
            f.writelines(kept)
        log("[CLEAN] Removed stale downscaled CoT_SFT llvip (1.79%) row from RESULTS_EMA_MAIN.md")


def eval_single(model_path, q_json, tag, pred_type, max_pixels, out_dir, method_name, anchor_mode, step_info, append_cot, skip_union=False, write_main=True):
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
    log(f"[EVAL] {method_name} ({anchor_mode}) on {tag} (skip_union={skip_union})")
    rc = run_until(cmd, MARS, make_env(max_pixels), eval_log, HARD_DEADLINE_TS)
    if rc != 0 or not os.path.exists(metrics_file):
        log(f"[EVAL ERR] rc={rc} for {method_name} on {tag}")
        return None
    m = json.load(open(metrics_file))
    if write_main:
        append_main_md(method_name, anchor_mode, tag, step_info, m, (time.time() - t0) / 60.0)
    log(f"[EVAL DONE] {method_name} / {tag}: Union={m.get('union_acc')}% Multi={m.get('multi_acc')}%")
    return m


def run_distractor_curve(model_path, out_dir, method_name, anchor_mode, append_cot):
    curve_done_marker = os.path.join(out_dir, "distractor_curve_done.json")
    if os.path.exists(curve_done_marker):
        return json.load(open(curve_done_marker))

    scores = {}
    m2 = eval_single(
        model_path, f"{MARS}/data/questions/spatialqa_eval.json", "spatialqa", "vqa",
        1003520, out_dir, method_name, anchor_mode, "curve", append_cot, skip_union=False, write_main=False
    )
    scores["V2"] = m2["multi_acc"] if m2 else None
    for v in [3, 4, 6]:
        if time.time() >= HARD_DEADLINE_TS - 120:
            break
        mv = eval_single(
            model_path, f"{MARS}/data/questions/spatialqa_v{v}_eval.json", f"spatialqa_v{v}", "vqa",
            602112, out_dir, method_name, anchor_mode, "curve", append_cot, skip_union=True, write_main=False
        )
        scores[f"V{v}"] = mv["multi_acc"] if mv else None

    with open(curve_done_marker, "w") as f:
        json.dump(scores, f, indent=2)

    need_hdr = not os.path.exists(CURVE_MD)
    with open(CURVE_MD, "a", encoding="utf-8") as f:
        if need_hdr:
            f.write("# Anti-Distractor View Scaling Curve on SpatialQA (Multi-Source Accuracy %)\n\n")
            f.write("| Time | Method | Anchor Mode | V=2 (0 Corrupt) | V=3 (+1 Corrupt) | V=4 (+2 Corrupt) | V=6 (+4 Corrupt) | Drop (V2->V6) |\n")
            f.write("|---|---|---|---|---|---|---|---|\n")
        v2, v3, v4, v6 = scores.get("V2"), scores.get("V3"), scores.get("V4"), scores.get("V6")
        fmt = lambda x: f"**{x:.2f}**" if x is not None else "-"
        drop = f"{v6 - v2:+.2f}" if (v2 is not None and v6 is not None) else "-"
        f.write(f"| {now_str()} | `{method_name}` | `{anchor_mode}` | {fmt(v2)} | {fmt(v3)} | {fmt(v4)} | {fmt(v6)} | {drop} |\n")
    log(f"[CURVE DONE] {method_name}: {scores}")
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


def select_coldstart_model(ds):
    if ds == "llvip":
        if os.path.isdir(COT_SFT_LLVIP_MODEL):
            return COT_SFT_LLVIP_MODEL
        return BASE_MODEL
    if os.path.isdir(COT_SFT_MODEL):
        return COT_SFT_MODEL
    return BASE_MODEL


def build_rl_cmd(exp_name, ds, anchor_mode, total_steps, save_freq, local_ckpt_dir, seed=42):
    b = BENCHMARKS[ds]
    enable_mars = anchor_mode != "none"
    if anchor_mode == "evidential":
        mono_samples = 2 if ds in ("nuscenes", "llvip") else 3
    else:
        mono_samples = 1
    model_init_path = select_coldstart_model(ds)
    max_resp_len = 512 if ds == "llvip" else 768

    cmd = [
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
        "algorithm.enable_deadlock_rescue=True",
        "algorithm.use_kl_in_reward=False",
        "algorithm.kl_ctrl.kl_coef=0.005",
        "algorithm.filter_groups.enable=True",
        "algorithm.filter_groups.max_num_gen_batches=3",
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
        "reward_model.overlong_buffer.enable=True",
        "reward_model.overlong_buffer.len=256",
        "reward_model.overlong_buffer.penalty_factor=1.0",
        f"custom_reward_function.path={b['reward_script']}",
        "custom_reward_function.name=compute_score",
        "trainer.critic_warmup=0",
        'trainer.logger=["console","wandb"]',
        "trainer.project_name=EMA_MARS_30H",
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
    return cmd


def run_one_rl_exp(exp_name, ds, anchor_mode, total_steps, save_freq, seed=42, run_curve=False, step_deadline=None):
    b = BENCHMARKS[ds]
    out_dir = os.path.join(RUNS_DIR, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    primary_tag = "ocrvqa_100" if ds == "ocrvqa" else ds

    if os.path.exists(os.path.join(out_dir, f"metrics_{primary_tag}.json")):
        log(f"[SKIP EXP] {exp_name} already evaluated.")
        if run_curve and os.path.isdir(os.path.join(out_dir, "hf_model")):
            run_distractor_curve(os.path.join(out_dir, "hf_model"), out_dir, exp_name, anchor_mode, append_cot=True)
        return total_steps

    eff_dl = min(TRAIN_DEADLINE_TS, step_deadline) if step_deadline else TRAIN_DEADLINE_TS
    if time.time() >= eff_dl:
        log(f"[STOP] Reached train deadline before starting {exp_name}.")
        return 0

    ray_clean()
    local_ckpt_dir = os.path.join(LOCAL_CKPT_ROOT, exp_name)
    shutil.rmtree(local_ckpt_dir, ignore_errors=True)
    os.makedirs(local_ckpt_dir, exist_ok=True)
    train_log = os.path.join(out_dir, "train.log")

    cmd = build_rl_cmd(exp_name, ds, anchor_mode, total_steps, save_freq, local_ckpt_dir, seed=seed)
    t0 = time.time()
    log(f"[TRAIN START] {exp_name} (ds={ds}, mode={anchor_mode}, steps={total_steps}, seed={seed})")
    rc = run_until(cmd, MARS, make_env(b["train_max_pixels"]), train_log, eff_dl)
    ray_clean()
    train_min = (time.time() - t0) / 60.0
    log(f"[TRAIN END] {exp_name} rc={rc} in {train_min:.1f} min")

    step_dir, step_num = find_latest_step_dir(local_ckpt_dir)
    if not step_dir:
        log(f"[WARN] No checkpoint saved for {exp_name}")
        return 0

    actor_dir = os.path.join(step_dir, "actor")
    hf_dir = os.path.join(out_dir, "hf_model")
    merge_log = os.path.join(out_dir, "merge.log")
    log(f"[MERGE] {actor_dir} (step_{step_num}) -> {hf_dir}")
    if merge_fsdp_to_hf(actor_dir, hf_dir, merge_log) != 0:
        log(f"[MERGE ERR] Failed merging {exp_name}")
        return 0
    shutil.rmtree(local_ckpt_dir, ignore_errors=True)

    if time.time() < HARD_DEADLINE_TS:
        eval_single(
            hf_dir, b["eval_json"], primary_tag, b["pred_type"], b["eval_max_pixels"],
            out_dir, exp_name, anchor_mode, f"step_{step_num} ({train_min:.0f}m)",
            append_cot=True, skip_union=b["skip_union_eval"]
        )
        if ds == "ocrvqa" and time.time() < HARD_DEADLINE_TS - 180:
            eval_single(
                hf_dir, b["eval_json_73"], "ocrvqa_73", "vqa", b["eval_max_pixels"],
                out_dir, exp_name, anchor_mode, f"step_{step_num} ({train_min:.0f}m)", append_cot=True
            )
        if run_curve and time.time() < HARD_DEADLINE_TS - 300:
            run_distractor_curve(hf_dir, out_dir, exp_name, anchor_mode, append_cot=True)
    return step_num


def run_benchmark_suite(ds, modes, target_steps, save_freq, est_min_per_step, run_curve=False, seed=42, suffix=""):
    b = BENCHMARKS[ds]
    n_modes = len(modes)
    rem_min = (TRAIN_DEADLINE_TS - time.time()) / 60.0
    eval_total_min = n_modes * (b["est_eval_min"] + (7.0 if run_curve else 1.5))
    avail_train_min = rem_min - eval_total_min
    max_steps = int(avail_train_min / max(1, n_modes) / est_min_per_step)
    if max_steps < 8:
        log(f"[SKIP SUITE] Not enough time left for {ds}: avail_train={avail_train_min:.1f}m -> {max_steps} steps")
        return

    chosen_steps = min(target_steps, max_steps)
    chosen_steps = max(8, (chosen_steps // save_freq) * save_freq) if chosen_steps >= save_freq else chosen_steps
    eff_save = min(save_freq, chosen_steps)
    log(f"=== SUITE START: {ds} | modes={modes} | matched_steps={chosen_steps} | rem={rem_min:.0f}m ===")

    matched_steps = chosen_steps
    for i, mode in enumerate(modes):
        label_map = {
            "none": "vanilla_dapo",
            "mean": "mars_mean",
            "max": "anchor_max",
            "asterism": "asterism",
            "evidential": "ema_ours",
        }
        exp_name = f"{label_map[mode]}_{ds}{suffix}"
        modes_left = n_modes - i
        rem_suite_sec = max(300.0, (HARD_DEADLINE_TS - 10 * 60) - time.time() - modes_left * b["est_eval_min"] * 60.0)
        per_mode_dl = time.time() + (rem_suite_sec / modes_left) * 1.15
        done_st = run_one_rl_exp(
            exp_name=exp_name,
            ds=ds,
            anchor_mode=mode,
            total_steps=matched_steps,
            save_freq=eff_save,
            seed=seed,
            run_curve=run_curve,
            step_deadline=per_mode_dl,
        )
        if i == 0 and done_st > 0:
            matched_steps = done_st


def main():
    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(LOCAL_CKPT_ROOT, exist_ok=True)
    log("=== 24-HOUR EVIDENTIAL MONO-ANCHOR (EMA) MASTER PIPELINE (V2) STARTED ===")
    log(f"Train Deadline: {datetime.datetime.fromtimestamp(TRAIN_DEADLINE_TS)}")
    log(f"Hard  Deadline: {datetime.datetime.fromtimestamp(HARD_DEADLINE_TS)}")

    clean_stale_llvip_sft_row()

    # 1) Build native-resolution CoT-SFT specifically for LLVIP (~3.5 min; VQA CoT-SFT already done!)
    llvip_sft_log = os.path.join(RUNS_DIR, "cot_sft_llvip", "sft_train.log")
    if not os.path.isdir(COT_SFT_LLVIP_MODEL):
        log("[PHASE 1-LLVIP] Training native-resolution (1280x1024) CoT-SFT for LLVIP...")
        rc_llvip = run_until([PY, f"{MP}/scripts/train_llvip_sft_native.py"], MP, make_env(0), llvip_sft_log, TRAIN_DEADLINE_TS)
        log(f"[PHASE 1-LLVIP DONE] rc={rc_llvip}")

    # 2) Phase 2: SpatialQA (Balanced 1:1 RGB+Depth) — Full 5-Way Comparison + V=2,3,4,6 Distractor Curve!
    run_benchmark_suite(
        ds="spatialqa",
        modes=["none", "mean", "max", "asterism", "evidential"],
        target_steps=32,
        save_freq=8,
        est_min_per_step=1.5,
        run_curve=True,
        seed=42,
    )

    # 3) Phase 3: OCR-VQA (100-item Balanced + 73-item Official) — Full 5-Way Comparison!
    run_benchmark_suite(
        ds="ocrvqa",
        modes=["none", "mean", "max", "asterism", "evidential"],
        target_steps=32,
        save_freq=8,
        est_min_per_step=1.3,
        run_curve=False,
        seed=42,
    )

    # 4) Phase 4: nuScenes (6-Camera Multi-View) — Full 5-Way Comparison!
    run_benchmark_suite(
        ds="nuscenes",
        modes=["none", "mean", "max", "asterism", "evidential"],
        target_steps=24,
        save_freq=8,
        est_min_per_step=2.5,
        run_curve=False,
        seed=42,
    )

    # 5) Phase 5: LLVIP (Native 1280x1024 RGB + Infrared Grounding) — CoT_SFT_LLVIP Eval + Full 5-Way Comparison!
    if os.path.isdir(COT_SFT_LLVIP_MODEL):
        eval_single(
            COT_SFT_LLVIP_MODEL, BENCHMARKS["llvip"]["eval_json"], "llvip", "grounding", 0,
            os.path.join(RUNS_DIR, "cot_sft_llvip"), "CoT_SFT_Native", "sft", "1ep",
            append_cot=True, skip_union=True
        )
    run_benchmark_suite(
        ds="llvip",
        modes=["none", "mean", "max", "asterism", "evidential"],
        target_steps=24,
        save_freq=8,
        est_min_per_step=2.6,
        run_curve=False,
        seed=42,
    )

    # 6) Phase 6 (Multi-Seed Variance on SpatialQA + OCR-VQA if time remains before TRAIN_DEADLINE):
    if (TRAIN_DEADLINE_TS - time.time()) / 60.0 >= 90.0:
        run_benchmark_suite(
            ds="spatialqa",
            modes=["mean", "max", "evidential"],
            target_steps=32,
            save_freq=16,
            est_min_per_step=1.5,
            run_curve=True,
            seed=2027,
            suffix="_s2027",
        )
    if (TRAIN_DEADLINE_TS - time.time()) / 60.0 >= 80.0:
        run_benchmark_suite(
            ds="ocrvqa",
            modes=["mean", "max", "evidential"],
            target_steps=32,
            save_freq=16,
            est_min_per_step=1.3,
            run_curve=False,
            seed=2027,
            suffix="_s2027",
        )

    ray_clean()
    log("=== 24-HOUR EVIDENTIAL MONO-ANCHOR PIPELINE (V2) FINISHED CLEANLY ===")


if __name__ == "__main__":
    main()
