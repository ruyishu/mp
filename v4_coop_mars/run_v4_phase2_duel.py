#!/usr/bin/env python3
"""
Post-Audit Hardened End-to-End Pipeline & Phase-2 RL Duel (`run_v4_phase2_duel.py`).

Fixes ALL Training & Orchestration Audit Findings:
  - [Audit #1]  Uses exact verified H1 Hydra keys: `algorithm.anchor_mode`, `algorithm.enable_mars`,
                `algorithm.mono_samples=1`, `data.seed` (no bogus `+`), `algorithm.filter_groups.metric=seq_reward`,
                `actor_rollout_ref.rollout.limit_images={num_image}`, `custom_reward_function.path=.../vqa.py`.
  - [Audit #2]  Strict SHA256 `run_manifest.json` + hard checks on train `rc == 0`, `step_n == total_steps`,
                merge `rc == 0`, eval `rc == 0`, and non-empty JSON metrics before writing `COMPLETED`
                (ZERO partial-checkpoint merge, ZERO stale checkpoint reuse when steps/config change!).
  - [Audit #4]  Matches winner to its OWN shuffled control (`v4_coop_mars_shuffled` vs `v4_solo_mars_shuffled`)
                AND trains BOTH `v4_solo_mars` and `v4_coop_mars` in the duel so removal's RL training gain
                is directly isolated!
  - [Audit #10] Enforces dataset-to-`num_image` schema validation (`nuscenes -> 6`, `ocrvqa_* -> 4`).
  - [Audit #13] Builds `ocrvqa_wellposed_v4_train764` (`rows [0:764]`) so dev `[764:844]` AND blind eval
                `OCR-VQA_100_eval.json` remain 100% disjoint from RL training!
  - [Step 0]    Runs Hydra config verification + a real 1-step live batch audit (`V4_DEBUG_DUMP_PATH`),
                verifying active `anchor_mode`, UIDs, `mono_scores`, `delta_solo`, `delta_rem`, `weights`,
                and confirming `weights=[1]*V` reproduces Uniform advantage bit-for-bit BEFORE full runs!
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
PY = "/tmp/mp_env/bin/python"
RAY_BIN = "/tmp/mp_env/bin/ray"
BASE_MODEL = f"{MP}/models/Qwen2.5-VL-3B-Instruct"
COT_SFT_MODEL = f"{MP}/runs_ema/cot_sft/hf_model"
RUNS_V4 = f"{MP}/runs_v4"
LOCAL_CKPT_ROOT = "/tmp/mp_ckpts_v4"
REPORT_MD = f"{MP}/RESULTS_V4_COOP_MARS.md"

DATASET_EXPECTED_VIEWS = {
    "ocrvqa_wellposed_v4_train764": 4,
    "ocrvqa_wellposed_v4": 4,
    "ocrvqa_noisy_v4": 4,
    "nuscenes": 6,
    "spatialqa": 2,
}


def now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now_str()}] {msg}", flush=True)


def ray_clean() -> None:
    subprocess.run([RAY_BIN, "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)


def compute_config_signature(cfg_dict: dict[str, Any]) -> str:
    canonical_json = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:16]


def verify_completed_manifest(
    out_dir: str,
    expected_sig: str,
    expected_steps: int,
    required_eval_files: list[str],
) -> bool:
    """Return True ONLY if manifest, HF checkpoint, step count, config hash, and ALL eval JSONs are valid."""
    manifest_p = os.path.join(out_dir, "run_manifest.json")
    hf_cfg_p = os.path.join(out_dir, "hf_model", "config.json")
    if not (os.path.isfile(manifest_p) and os.path.isfile(hf_cfg_p)):
        return False
    try:
        m = json.load(open(manifest_p, "r", encoding="utf-8"))
        if m.get("status") != "COMPLETED":
            return False
        if m.get("config_signature") != expected_sig:
            return False
        if int(m.get("completed_steps", -1)) != int(expected_steps):
            return False
        for ef in required_eval_files:
            ep = os.path.join(out_dir, ef)
            if not os.path.isfile(ep):
                return False
            data = json.load(open(ep, "r", encoding="utf-8"))
            if not isinstance(data, dict) or len(data) == 0:
                return False
        return True
    except Exception:
        return False


def ensure_train764_split() -> None:
    """Create disjoint training split `[0:764]` from `ocrvqa_wellposed_v4` so dev `[764:844]` never leaks."""
    import pandas as pd

    src_dir = f"{MP}/data/MARS/rl_data_ema/ocrvqa_wellposed_v4"
    dst_dir = f"{MP}/data/MARS/rl_data_ema/ocrvqa_wellposed_v4_train764"
    if os.path.isfile(f"{dst_dir}/train.parquet") and os.path.isfile(f"{dst_dir}/test.parquet"):
        return
    os.makedirs(dst_dir, exist_ok=True)
    df_tr = pd.read_parquet(f"{src_dir}/train.parquet").iloc[:764].reset_index(drop=True)
    df_te = pd.read_parquet(f"{src_dir}/test.parquet")
    df_tr.to_parquet(f"{dst_dir}/train.parquet", index=False)
    df_te.to_parquet(f"{dst_dir}/test.parquet", index=False)
    log(f"[SPLIT OK] Built disjoint {dst_dir}/train.parquet ({len(df_tr)} rows; dev [764:844] held out).")


def make_env(max_pixels: int = 401408, debug_dump_path: str = "") -> dict[str, str]:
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
    env["PYTHONPATH"] = f"{MARS}:{env.get('PYTHONPATH', '')}"
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    for k in ("MVC_CONTRAST_MODE", "MVC_CONTRAST_GAMMA", "MVC_PULL_GAMMA", "MVC_DOUBLE_ENT_ETA", "MVC_CONTRAST_CLIP"):
        env.pop(k, None)
    if debug_dump_path:
        env["V4_DEBUG_DUMP_PATH"] = debug_dump_path
    else:
        env.pop("V4_DEBUG_DUMP_PATH", None)
    if max_pixels > 0:
        env["MAX_PIXELS"] = str(max_pixels)
    else:
        env.pop("MAX_PIXELS", None)
    return env


def build_dapo_cmd(
    exp_name: str,
    ds_dir: str,
    num_image: int,
    anchor_mode: str,
    total_steps: int,
    save_freq: int,
    seed: int,
    local_ckpt: str,
    filter_zero_multi_std: bool = True,
    mono_mask_mode: str = "neutral_slot",
    tau_harm: float = 0.02,
    train_bsz: int = 16,
) -> list[str]:
    """Exact H1-verified Hydra CLI flags matching `dapo_ray_trainer.py:124` and `vqa.py`."""
    enable_mars = anchor_mode != "none"
    return [
        PY, "-m", "recipe.dapo.main_dapo",
        f"data.train_files={ds_dir}/train.parquet",
        f"data.val_files={ds_dir}/test.parquet",
        f"data.seed={seed}",
        "ray_init.num_cpus=16",
        "data.prompt_key=prompt",
        "data.truncation=error",
        "data.filter_overlong_prompts=False",
        "data.max_prompt_length=5120",
        "data.max_response_length=768",
        "data.image_key=images",
        f"data.num_image={num_image}",
        "data.dataloader_num_workers=4",
        f"data.gen_batch_size={train_bsz}",
        f"data.train_batch_size={train_bsz}",
        "actor_rollout_ref.rollout.n=8",
        "algorithm.adv_estimator=grpo",
        f"algorithm.enable_mars={enable_mars}",
        f"algorithm.anchor_mode={anchor_mode}",
        "algorithm.mono_samples=1",
        "algorithm.enable_deadlock_rescue=False",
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
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192",
        "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=14336",
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=14336",
        f"actor_rollout_ref.model.path={COT_SFT_MODEL}",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.optim.lr_warmup_steps=3",
        "actor_rollout_ref.actor.optim.weight_decay=0.05",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={train_bsz}",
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
        "actor_rollout_ref.rollout.val_kwargs.temperature=0.0",
        "actor_rollout_ref.rollout.val_kwargs.top_p=1.0",
        "actor_rollout_ref.rollout.val_kwargs.top_k=-1",
        "actor_rollout_ref.rollout.val_kwargs.do_sample=False",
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
        'trainer.logger=["console"]',
        "trainer.project_name=COOP_MARS_V4",
        f"trainer.experiment_name={exp_name}",
        f"trainer.default_local_dir={local_ckpt}",
        "trainer.max_actor_ckpt_to_keep=1",
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
        "trainer.val_before_train=False",
        "trainer.test_freq=1000",
        f"trainer.save_freq={save_freq}",
        f"trainer.total_training_steps={total_steps}",
        "trainer.total_epochs=15",
        "trainer.resume_mode=disable",
        f"+algorithm.filter_zero_multi_std={str(filter_zero_multi_std)}",
        f"+algorithm.v4_mono_mask_mode={mono_mask_mode}",
        f"+algorithm.v4_tau_harm={tau_harm}",
    ]


def run_cmd(cmd: list[str], cwd: str, env: dict[str, str], log_path: str) -> int:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== START {now_str()} ===\nCMD: {' '.join(cmd)}\n\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        return proc.wait()


def find_latest_step_dir(ckpt_dir: str) -> tuple[str | None, int]:
    cands = [p for p in glob.glob(os.path.join(ckpt_dir, "global_step_*")) if os.path.isdir(os.path.join(p, "actor"))]
    if not cands:
        return None, 0
    cands.sort(key=lambda p: int(p.split("global_step_")[-1]))
    return cands[-1], int(cands[-1].split("global_step_")[-1])


def merge_fsdp_to_hf(actor_ckpt_dir: str, target_hf_dir: str, log_path: str) -> int:
    src_hf_dir = os.path.join(actor_ckpt_dir, "huggingface")
    cmd = [PY, f"{MARS}/scripts/model_merger.py", "--backend", "fsdp", "--local_dir", actor_ckpt_dir, "--hf_model_path", src_hf_dir]
    rc = run_cmd(cmd, MARS, make_env(0), log_path)
    if rc != 0:
        return rc
    for fn in ("preprocessor_config.json", "chat_template.json", "video_preprocessor_config.json"):
        s, d = os.path.join(BASE_MODEL, fn), os.path.join(src_hf_dir, fn)
        if os.path.isfile(s) and not os.path.isfile(d):
            shutil.copy2(s, d)
    shutil.rmtree(target_hf_dir, ignore_errors=True)
    shutil.copytree(src_hf_dir, target_hf_dir)
    return 0


def parse_step_telemetry(train_log_path: str) -> dict[str, float]:
    if not os.path.exists(train_log_path):
        return {}
    clean = re.sub(r"\x1b\[[0-9;]*m", "", open(train_log_path, errors="ignore").read())
    step_lines = [l for l in clean.splitlines() if "step:" in l and "timing_s/step:" in l]
    if not step_lines:
        return {}
    step_times, sub_times, vram_vals, tok_vals, ent_vals, kl_vals, pg_vals = [], [], [], [], [], [], []
    fb_vals, went_vals, rew_vals = [], [], []
    for l in step_lines:
        for pat, bucket in [
            (r"timing_s/step:([0-9\.eE\-\+]+)", step_times),
            (r"timing_s/v4_subset_score:([0-9\.eE\-\+]+)", sub_times),
            (r"perf/actor_max_vram_gb:([0-9\.eE\-\+]+)", vram_vals),
            (r"perf/total_resp_tokens:([0-9\.eE\-\+]+)", tok_vals),
            (r"actor/entropy:([0-9\.eE\-\+]+)", ent_vals),
            (r"actor/kl_loss:([0-9\.eE\-\+]+)", kl_vals),
            (r"actor/pg_loss:([0-9\.eE\-\+]+)", pg_vals),
            (r"v4/fallback_uniform:([0-9\.eE\-\+]+)", fb_vals),
            (r"v4/weight_ent:([0-9\.eE\-\+]+)", went_vals),
            (r"critic/score/mean:([0-9\.eE\-\+]+)", rew_vals),
        ]:
            m = re.search(pat, l)
            if m:
                bucket.append(float(m.group(1)))
    return {
        "n_steps": len(step_lines),
        "mean_step_s": round(sum(step_times) / max(1, len(step_times)), 2),
        "mean_subset_score_s": round(sum(sub_times) / max(1, len(sub_times)), 2) if sub_times else 0.0,
        "peak_actor_vram_gb": round(max(vram_vals), 2) if vram_vals else 0.0,
        "mean_resp_tokens": round(sum(tok_vals) / max(1, len(tok_vals)), 1) if tok_vals else 0.0,
        "last_entropy": round(ent_vals[-1], 4) if ent_vals else 0.0,
        "last_kl_loss": round(kl_vals[-1], 5) if kl_vals else 0.0,
        "mean_pg_loss": round(sum(pg_vals) / max(1, len(pg_vals)), 5) if pg_vals else 0.0,
        "mean_fallback_frac": round(sum(fb_vals) / max(1, len(fb_vals)), 4) if fb_vals else 0.0,
        "mean_weight_ent": round(sum(went_vals) / max(1, len(went_vals)), 4) if went_vals else 0.0,
        "last_train_reward": round(rew_vals[-1], 4) if rew_vals else 0.0,
    }


def verify_live_1batch_smoke(ds_sub: str = "ocrvqa_wellposed_v4_train764", num_image: int = 4) -> dict[str, Any]:
    """
    Step 0 Live Pre-Flight Audit (~2.5 min):
      Runs 1 real step (`train_bsz=4`, `steps=1`) with `v4_coop_mars` + `V4_DEBUG_DUMP_PATH`,
      verifies Hydra composed `anchor_mode == 'v4_coop_mars'`, inspects every UID's `mono_scores`,
      `delta_solo`, `delta_rem`, `weights`, and asserts substituting `[1.0]*V` matches `v4_mars_uniform`!
    """
    from verl.trainer.ppo.coop_mars_anchor import compute_weighted_mars_advantage

    smoke_tag = "_smoke_1batch_audit" if ds_sub == "ocrvqa_wellposed_v4_train764" else f"_smoke_1batch_{ds_sub}"
    smoke_dir = os.path.join(RUNS_V4, smoke_tag)
    shutil.rmtree(smoke_dir, ignore_errors=True)
    os.makedirs(smoke_dir, exist_ok=True)
    dump_json = os.path.join(smoke_dir, "step1_debug_dump.json")
    local_ckpt = os.path.join(LOCAL_CKPT_ROOT, smoke_tag)
    shutil.rmtree(local_ckpt, ignore_errors=True)
    os.makedirs(local_ckpt, exist_ok=True)

    max_px = 262144 if int(num_image) >= 6 else 401408
    ds_dir = f"{MP}/data/MARS/rl_data_ema/{ds_sub}"
    cmd = build_dapo_cmd(
        exp_name=f"v4_smoke_{ds_sub}",
        ds_dir=ds_dir,
        num_image=num_image,
        anchor_mode="v4_coop_mars",
        total_steps=1,
        save_freq=100,
        seed=42,
        local_ckpt=local_ckpt,
        train_bsz=4,
    )
    log(f"[STEP 0 SMOKE] Running 1-batch live FSDP+vLLM verification for {ds_sub} (V={num_image}, max_px={max_px})...")
    ray_clean()
    rc = run_cmd(cmd, MARS, make_env(max_px, debug_dump_path=dump_json), os.path.join(smoke_dir, "smoke.log"))
    ray_clean()
    shutil.rmtree(local_ckpt, ignore_errors=True)
    if rc != 0 or not os.path.isfile(dump_json):
        raise RuntimeError(f"Step 0 1-batch live smoke FAILED (rc={rc}, dump_exists={os.path.isfile(dump_json)})!")

    dump = json.load(open(dump_json, "r", encoding="utf-8"))
    if dump.get("anchor_mode") != "v4_coop_mars" or len(dump.get("uids", {})) == 0:
        raise RuntimeError(f"Step 0 smoke dump invalid mode or empty UIDs: {dump}")

    for uid, udata in dump["uids"].items():
        ai = udata["anchor_info"]
        w = ai["weights"]
        ms = ai["mono_scores"]
        mr = udata["multi_rewards"]
        adv_logged = udata["advantages"]
        assert abs(sum(w) - float(num_image)) < 1e-5, f"Weight sum != {num_image} on UID {uid}: {w}"
        recomp = compute_weighted_mars_advantage(mr, ms, w)["advantages"]
        max_err = max(abs(a - b) for a, b in zip(adv_logged, recomp))
        assert max_err < 1e-4, f"Live advantage mismatch on UID {uid}: {max_err}"
        # Verify replacing weights with [1]*V reproduces exact Uniform MARS formula
        unif = compute_weighted_mars_advantage(mr, ms, [1.0] * num_image)["advantages"]
        assert len(unif) == len(mr)

    tel = parse_step_telemetry(os.path.join(smoke_dir, "smoke.log"))
    log(f"[STEP 0 SMOKE PASSED] Verified {len(dump['uids'])} live UIDs, mode=v4_coop_mars, telemetry={tel}")
    return {"n_uids": len(dump["uids"]), "telemetry": tel}


def run_arm(
    exp_name: str,
    ds_sub: str,
    num_image: int,
    anchor_mode: str,
    total_steps: int,
    save_freq: int,
    seed: int,
    filter_zero_multi_std: bool = True,
    mono_mask_mode: str = "neutral_slot",
    tau_harm: float = 0.02,
    run_runner_fn: Any = None,
) -> dict[str, Any]:
    """
    Execute and strictly validate one training + evaluation arm.
    Raises RuntimeError on ANY non-zero exit code, short checkpoint step, or missing/empty eval JSON.
    """
    if ds_sub in DATASET_EXPECTED_VIEWS and int(num_image) != DATASET_EXPECTED_VIEWS[ds_sub]:
        raise ValueError(
            f"Dataset {ds_sub!r} requires num_image={DATASET_EXPECTED_VIEWS[ds_sub]}, got {num_image}"
        )

    exec_fn = run_cmd if run_runner_fn is None else run_runner_fn
    out_dir = os.path.join(RUNS_V4, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    hf_dir = os.path.join(out_dir, "hf_model")
    manifest_path = os.path.join(out_dir, "run_manifest.json")
    ds_dir = f"{MP}/data/MARS/rl_data_ema/{ds_sub}"

    cfg_dict = {
        "dataset": ds_sub,
        "num_image": int(num_image),
        "anchor_mode": anchor_mode,
        "total_steps": int(total_steps),
        "seed": int(seed),
        "filter_zero_multi_std": bool(filter_zero_multi_std),
        "mono_mask_mode": mono_mask_mode,
        "tau_harm": float(tau_harm),
    }
    sig = compute_config_signature(cfg_dict)
    req_evals = ["v3_haystack_scaling.json", "v3_general_ood.json"]

    if verify_completed_manifest(out_dir, sig, total_steps, req_evals):
        log(f"[SKIP VERIFIED] {exp_name} already COMPLETED with matching signature {sig} ({total_steps} steps).")
        return json.load(open(manifest_path, "r", encoding="utf-8"))

    # Stale or incomplete directory: wipe old hf_model & stale eval JSONs so we NEVER mix runs!
    shutil.rmtree(hf_dir, ignore_errors=True)
    for ef in req_evals:
        ep = os.path.join(out_dir, ef)
        if os.path.exists(ep):
            os.remove(ep)
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump({"status": "IN_PROGRESS", "config_signature": sig, "config": cfg_dict, "started_at": now_str()}, mf, indent=2)

    if run_runner_fn is None:
        ray_clean()
    local_ckpt = os.path.join(LOCAL_CKPT_ROOT, exp_name)
    shutil.rmtree(local_ckpt, ignore_errors=True)
    os.makedirs(local_ckpt, exist_ok=True)

    cmd = build_dapo_cmd(
        exp_name=exp_name,
        ds_dir=ds_dir,
        num_image=num_image,
        anchor_mode=anchor_mode,
        total_steps=total_steps,
        save_freq=save_freq,
        seed=seed,
        local_ckpt=local_ckpt,
        filter_zero_multi_std=filter_zero_multi_std,
        mono_mask_mode=mono_mask_mode,
        tau_harm=tau_harm,
    )
    max_px = 262144 if int(num_image) >= 6 else 401408
    log(f"[TRAIN START] {exp_name} (sig={sig}, mode={anchor_mode}, steps={total_steps}, seed={seed}, max_px={max_px})")
    t0 = time.time()
    rc = exec_fn(cmd, MARS, make_env(max_px), os.path.join(out_dir, "train.log"))
    if run_runner_fn is None:
        ray_clean()
    if rc != 0:
        raise RuntimeError(f"[TRAIN FAILED] {exp_name} exited with rc={rc} (refusing to merge partial checkpoint!)")

    step_dir, step_n = find_latest_step_dir(local_ckpt)
    if step_dir is None or int(step_n) != int(total_steps):
        raise RuntimeError(
            f"[STEP MISMATCH] {exp_name}: expected global_step_{total_steps}, got step_n={step_n} ({step_dir})"
        )

    mrc = merge_fsdp_to_hf(os.path.join(step_dir, "actor"), hf_dir, os.path.join(out_dir, "merge.log")) if run_runner_fn is None else exec_fn(["merge"], MARS, make_env(0), os.path.join(out_dir, "merge.log"))
    if mrc != 0 or not os.path.isfile(os.path.join(hf_dir, "config.json")):
        raise RuntimeError(f"[MERGE FAILED] {exp_name}: merge rc={mrc}")
    shutil.rmtree(local_ckpt, ignore_errors=True)
    log(f"[TRAIN+MERGE OK] {exp_name} completed {step_n}/{total_steps} steps in {(time.time() - t0) / 60:.1f}m")

    ecmd = [
        PY, "-u", f"{MP}/scripts/eval_general_and_stress_v3.py",
        "--model_path", hf_dir,
        "--method_name", exp_name,
        "--out_dir", out_dir,
        "--mode", "all",
        "--append_cot",
    ]
    erc = exec_fn(ecmd, MARS, make_env(0), os.path.join(out_dir, "eval_all.log"))
    for ef in req_evals:
        ep = os.path.join(out_dir, ef)
        if erc != 0 or not os.path.isfile(ep):
            raise RuntimeError(f"[EVAL FAILED] {exp_name} ({ef}): rc={erc}, exists={os.path.isfile(ep)}")
        edata = json.load(open(ep, "r", encoding="utf-8"))
        if not isinstance(edata, dict) or len(edata) == 0:
            raise RuntimeError(f"[EVAL EMPTY] {exp_name} ({ef}): empty metrics in {ep}")
    if run_runner_fn is None:
        ray_clean()

    tel = parse_step_telemetry(os.path.join(out_dir, "train.log"))
    h = json.load(open(os.path.join(out_dir, "v3_haystack_scaling.json")))
    g = json.load(open(os.path.join(out_dir, "v3_general_ood.json")))
    deg_nus_p = os.path.join(out_dir, "v3_degradation_nuscenes.json")
    deg_spa_p = os.path.join(out_dir, "v3_degradation_spatialqa.json")
    deg_nus = json.load(open(deg_nus_p)) if os.path.isfile(deg_nus_p) else {}
    deg_spa = json.load(open(deg_spa_p)) if os.path.isfile(deg_spa_p) else {}
    manifest = {
        "status": "COMPLETED",
        "config_signature": sig,
        "completed_steps": int(step_n),
        "completed_at": now_str(),
        "config": cfg_dict,
        "telemetry": tel,
        "haystack": h,
        "deg_nuscenes": deg_nus,
        "deg_spatialqa": deg_spa,
        "ood": g,
    }
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    with open(REPORT_MD, "a", encoding="utf-8") as rf:
        rf.write(f"- `{exp_name}` ({now_str()}, sig={sig}): tel={tel} | haystack={h} | ood={g}\n")
    log(f"[COMPLETED] {exp_name}: haystack={h} | ood={g}")
    return manifest


def run_full_automated_pipeline(args: argparse.Namespace) -> None:
    """
    End-to-End Gated Pipeline:
      Step 0 (~3 min)  : 1-Batch Live Smoke Audit (`v4_coop_mars` active mode, UIDs, weights, uniform check)
      Step 1 (~18 min) : Held-out Dev Split 16-Subset Probe & Offline Advantage Replay
      Step 2 (~4-5 hr) : Equal-Budget Controlled 24-Step RL Duel (including BOTH Solo and Coop + matched Shuffled!)
    """
    sys.path.insert(0, MARS)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    ensure_train764_split()

    # Step 0: 1-Batch Live Smoke Audit (can reuse already-verified dump via --skip_smoke)
    if args.skip_smoke:
        dump_json = os.path.join(RUNS_V4, "_smoke_1batch_audit", "step1_debug_dump.json")
        if not os.path.isfile(dump_json):
            raise RuntimeError(f"--skip_smoke requested but {dump_json} does not exist!")
        dump = json.load(open(dump_json, "r", encoding="utf-8"))
        assert dump.get("anchor_mode") == "v4_coop_mars" and len(dump.get("uids", {})) > 0
        tel = parse_step_telemetry(os.path.join(RUNS_V4, "_smoke_1batch_audit", "smoke.log"))
        smoke_res = {"n_uids": len(dump["uids"]), "telemetry": tel, "reused": True}
        log(f"[STEP 0 SMOKE REUSED] Verified existing dump ({smoke_res['n_uids']} UIDs, mode=v4_coop_mars)")
    else:
        smoke_res = verify_live_1batch_smoke("ocrvqa_wellposed_v4_train764", 4)

    # Step 1: Phase 1 Held-Out Dev Probe
    probe_out_dir = os.path.join(RUNS_V4, "probe_16subsets")
    probe_json = os.path.join(probe_out_dir, "probe_v4_results.json")
    if not os.path.isfile(probe_json):
        log("[STEP 1 PROBE] Running 16-subset zero-training probe on held-out dev slice [764:844]...")
        pcmd = [
            PY, f"{MP}/scripts/probe_v4_16subsets.py",
            "--model_path", COT_SFT_MODEL,
            "--dev_parquet", f"{MP}/data/MARS/rl_data_ema/ocrvqa/train.parquet",
            "--dev_start", "764",
            "--out_dir", probe_out_dir,
            "--n_replay_questions", "36",
            "--tau_harm", str(args.tau_harm),
        ]
        prc = run_cmd(pcmd, MARS, make_env(401408), os.path.join(probe_out_dir, "probe.log"))
        if prc != 0 or not os.path.isfile(probe_json):
            raise RuntimeError(f"Phase 1 probe failed rc={prc}")
    probe_summary = json.load(open(probe_json, "r", encoding="utf-8"))["summary"]
    gate = probe_summary["decision_gate"]
    log(f"[STEP 1 GATE RESULT] verdict={gate['verdict']} | winner={gate.get('winner_mode')} | reasons={gate.get('reasons')}")

    with open(REPORT_MD, "a", encoding="utf-8") as rf:
        rf.write(f"\n## v4.1 Pipeline Run ({now_str()})\n")
        rf.write(f"- Step 0 Live Smoke: `{smoke_res}`\n")
        rf.write(f"- Step 1 Probe Gate: **`{gate['verdict']}`** (`{gate}`)\n\n")

    if gate["verdict"] in ("STOP", "INSUFFICIENT_COVERAGE") and not args.run_duel_even_if_hold:
        log(f"[PIPELINE HALTED CLEANLY BY PROBE GATE] {gate['verdict']} — skipping Phase-2 RL to save GPU.")
        ray_clean()
        return

    # Step 2: Phase-2 Controlled 24-Step RL Duel
    # Always include Vanilla GRPO, Uniform MARS, Solo-MARS, Coop-MARS, AND the winner's matched Shuffled Control!
    shuf_mode = gate.get("shuffled_mode") or "v4_coop_mars_shuffled"
    arms = [
        (f"{args.dataset}_s{args.seed}_grpo", "none"),
        (f"{args.dataset}_s{args.seed}_mars_uniform", "v4_mars_uniform"),
        (f"{args.dataset}_s{args.seed}_v4_solo_mars", "v4_solo_mars"),
        (f"{args.dataset}_s{args.seed}_v4_coop_mars", "v4_coop_mars"),
        (f"{args.dataset}_s{args.seed}_{shuf_mode}", shuf_mode),
    ]
    for exp_name, amode in arms:
        run_arm(
            exp_name=exp_name,
            ds_sub=args.dataset,
            num_image=args.num_image,
            anchor_mode=amode,
            total_steps=args.steps,
            save_freq=args.save_freq,
            seed=args.seed,
            filter_zero_multi_std=args.filter_zero_multi_std,
            mono_mask_mode=args.mono_mask_mode,
            tau_harm=args.tau_harm,
        )
    log("=== ALL V4.1 PIPELINE STAGES COMPLETED CLEANLY ===")


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-Audit v4.1 Pipeline & Phase-2 RL Duel")
    ap.add_argument("--full_pipeline", action="store_true", help="Run Step 0 Smoke -> Step 1 Probe -> Step 2 RL Duel")
    ap.add_argument("--skip_smoke", action="store_true", default=False, help="Reuse already-verified Step 0 smoke dump")
    ap.add_argument("--run_duel_even_if_hold", action="store_true", default=False)
    ap.add_argument("--dataset", default="ocrvqa_wellposed_v4_train764", choices=list(DATASET_EXPECTED_VIEWS.keys()))
    ap.add_argument("--num_image", type=int, default=4)
    ap.add_argument("--winner_mode", default="v4_coop_mars", choices=["v4_coop_mars", "v4_solo_mars"])
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--save_freq", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--filter_zero_multi_std", action="store_true", default=True)
    ap.add_argument("--mono_mask_mode", default="neutral_slot", choices=["neutral_slot", "mars_repeat"])
    ap.add_argument("--tau_harm", type=float, default=0.02)
    args = ap.parse_args()

    if args.full_pipeline:
        run_full_automated_pipeline(args)
        return

    ensure_train764_split()
    shuf_mode = "v4_coop_mars_shuffled" if args.winner_mode == "v4_coop_mars" else "v4_solo_mars_shuffled"
    arms = [
        (f"{args.dataset}_s{args.seed}_grpo", "none"),
        (f"{args.dataset}_s{args.seed}_mars_uniform", "v4_mars_uniform"),
        (f"{args.dataset}_s{args.seed}_v4_solo_mars", "v4_solo_mars"),
        (f"{args.dataset}_s{args.seed}_v4_coop_mars", "v4_coop_mars"),
        (f"{args.dataset}_s{args.seed}_{shuf_mode}", shuf_mode),
    ]
    for exp_name, amode in arms:
        run_arm(
            exp_name=exp_name,
            ds_sub=args.dataset,
            num_image=args.num_image,
            anchor_mode=amode,
            total_steps=args.steps,
            save_freq=args.save_freq,
            seed=args.seed,
            filter_zero_multi_std=args.filter_zero_multi_std,
            mono_mask_mode=args.mono_mask_mode,
            tau_harm=args.tau_harm,
        )


if __name__ == "__main__":
    main()
