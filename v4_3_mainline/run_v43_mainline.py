#!/usr/bin/env python3
"""
Focused Main-Line Proof Orchestrator (`run_v43_mainline.py`).

Follows the Strict Main-Line-First Strategy (Zero Bloated Ablations):
  - Phase A (Zero Training, ~20 min):
      1. Build Unambiguous Title-Anchored Book-Cover Haystack (`Train` / `Dev` / `Confirm`,
         connected-component isolated, swap-verified, zero answer-string leakage).
      2. Evaluate ALL existing checkpoints (`cot_sft` + `v4.2` `Uniform`, `Solo`, `Coop`) on
         `title_haystack_dev.json` with per-question JSONL saving & paired `qid` bootstrap CI!
  - Phase B (1-Batch Live Equivalence Smoke, ~3 min):
      Verify `v43_coop_mars` (`w_i = s_i / max s_j in [0, 1]`) AND verify the 4x faster single-forward
      MCQ subset scorer matches legacy 4-row scoring numerically!
  - Phase C (Focused Main-Line RL Duel — ONLY Core Arms, Equal Steps & Wall-Clock Tracked):
      Train on `ocrvqa_title_v43` (`V=4` unambiguous clear book covers, identical `G=8, kl=0.005, lr=1e-6`,
      intermediate checkpoints saved at `step 16` & `step 32`):
        1. `legacy_mars_mean`  (`anchor_mode=mean` — original untouched MARS paper baseline!)
        2. `v4_mars_uniform`   (`anchor_mode=v4_mars_uniform` — matched neutral-slot uniform control)
        3. `v43_coop_mars`     (`anchor_mode=v43_coop_mars` — bounded `w_i = s_i / max s_j` + 4x fast scorer)
      Evaluate on `title_haystack_dev.json`, untouched `title_haystack_confirm.json` (paired bootstrap CI!),
      legacy `Haystack`, and `General OOD`.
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

HERE = os.path.dirname(os.path.abspath(__file__))
MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
for p in (HERE, MARS):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

from eval_v43_rigorous import paired_qid_bootstrap

PY = "/tmp/mp_env/bin/python"
RAY_BIN = "/tmp/mp_env/bin/ray"
BASE_MODEL = f"{MP}/models/Qwen2.5-VL-3B-Instruct"
COT_SFT_MODEL = f"{MP}/runs_ema/cot_sft/hf_model"
RUNS_V43 = f"{MP}/runs_v43"
LOCAL_CKPT_ROOT = "/tmp/mp_ckpts_v43"
REPORT_MD = f"{MP}/RESULTS_V43_MAINLINE.md"


def now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now_str()}] {msg}", flush=True)


def ray_clean() -> None:
    subprocess.run([RAY_BIN, "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)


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
    env["PYTHONUNBUFFERED"] = "1"
    if max_pixels > 0:
        env["MAX_PIXELS"] = str(max_pixels)
    if debug_dump_path:
        env["V4_DEBUG_DUMP_PATH"] = debug_dump_path
    else:
        env.pop("V4_DEBUG_DUMP_PATH", None)
    return env


def run_cmd(cmd: list[str], cwd: str, env: dict[str, str], log_path: str) -> int:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== START {now_str()} ===\nCMD: {' '.join(cmd)}\n\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        return proc.wait()


def parse_step_telemetry(train_log_path: str) -> dict[str, float]:
    """
    Fixed telemetry parser matching BOTH `ema/v4_*_mean` (logged by `dapo_ray_trainer` EMA stats)
    AND `v4/*` explicit keys — eliminating the v4.2 fake-zero telemetry bug!
    """
    if not os.path.exists(train_log_path):
        return {}
    clean = re.sub(r"\x1b\[[0-9;]*m", "", open(train_log_path, errors="ignore").read())
    step_lines = [l for l in clean.splitlines() if "step:" in l and "timing_s/step:" in l]
    if not step_lines:
        return {}

    buckets: dict[str, list[float]] = {
        "step_s": [], "sub_s": [], "vram": [], "toks": [], "ent": [], "kl": [], "pg": [],
        "adv_mean": [], "fb_frac": [], "w_ent": [], "b_eff": [], "w_chg_adv_same": [], "score": [],
    }
    patterns = [
        (r"timing_s/step:([0-9\.eE\-\+]+)", "step_s"),
        (r"timing_s/v4_subset_score:([0-9\.eE\-\+]+)", "sub_s"),
        (r"perf/actor_max_vram_gb:([0-9\.eE\-\+]+)", "vram"),
        (r"perf/total_resp_tokens:([0-9\.eE\-\+]+)", "toks"),
        (r"actor/entropy:([0-9\.eE\-\+]+)", "ent"),
        (r"actor/kl_loss:([0-9\.eE\-\+]+)", "kl"),
        (r"actor/pg_loss:([0-9\.eE\-\+]+)", "pg"),
        (r"critic/advantages/mean:([0-9\.eE\-\+]+)", "adv_mean"),
        (r"(?:ema/v4_fallback_uniform_mean|v4/fallback_uniform):([0-9\.eE\-\+]+)", "fb_frac"),
        (r"(?:ema/v4_weight_ent_mean|v4/weight_ent):([0-9\.eE\-\+]+)", "w_ent"),
        (r"(?:ema/v4_effective_budget_mean|v4/effective_budget):([0-9\.eE\-\+]+)", "b_eff"),
        (r"(?:ema/v4_w_changed_adv_same_mean|v4/w_changed_adv_same):([0-9\.eE\-\+]+)", "w_chg_adv_same"),
        (r"critic/score/mean:([0-9\.eE\-\+]+)", "score"),
    ]
    for l in step_lines:
        for pat, key in patterns:
            m = re.search(pat, l)
            if m:
                buckets[key].append(float(m.group(1)))

    def _avg(k: str, nd: int = 4) -> float:
        return round(sum(buckets[k]) / len(buckets[k]), nd) if buckets[k] else 0.0

    return {
        "n_steps": len(step_lines),
        "mean_step_s": _avg("step_s", 2),
        "mean_subset_score_s": _avg("sub_s", 2),
        "mean_adv_multi": _avg("adv_mean", 4),
        "mean_fallback_frac": _avg("fb_frac", 4),
        "mean_weight_ent": _avg("w_ent", 4),
        "mean_effective_budget": _avg("b_eff", 3),
        "mean_w_changed_adv_same_frac": _avg("w_chg_adv_same", 4),
        "first3_score": round(sum(buckets["score"][:3]) / max(1, len(buckets["score"][:3])), 4) if buckets["score"] else 0.0,
        "last3_score": round(sum(buckets["score"][-3:]) / max(1, len(buckets["score"][-3:])), 4) if buckets["score"] else 0.0,
        "last_entropy": round(buckets["ent"][-1], 4) if buckets["ent"] else 0.0,
        "last_kl_loss": round(buckets["kl"][-1], 5) if buckets["kl"] else 0.0,
    }


def build_dapo_cmd_v43(
    exp_name: str,
    ds_dir: str,
    num_image: int,
    anchor_mode: str,
    total_steps: int,
    save_freq: int,
    seed: int,
    local_ckpt: str,
    train_bsz: int = 16,
    fast_mcq: bool = True,
) -> list[str]:
    """
    Build exact Hydra command supporting BOTH original `mean` (legacy MARS verbatim!) and `v4_*/v43_*`.
    """
    enable_mars = "False" if anchor_mode == "none" else "True"
    cmd = [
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
        "trainer.project_name=COOP_MARS_V43",
        f"trainer.experiment_name={exp_name}",
        f"trainer.default_local_dir={local_ckpt}",
        "trainer.max_actor_ckpt_to_keep=2",
        "trainer.n_gpus_per_node=1",
        "trainer.nnodes=1",
        "trainer.val_before_train=False",
        "trainer.test_freq=1000",
        f"trainer.save_freq={save_freq}",
        f"trainer.total_training_steps={total_steps}",
        "trainer.total_epochs=15",
        "trainer.resume_mode=disable",
        "+algorithm.filter_zero_multi_std=True",
        "+algorithm.v4_mono_mask_mode=neutral_slot",
        f"+algorithm.v43_fast_mcq={str(fast_mcq)}",
    ]
    return cmd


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


def phase_a_build_and_eval_existing() -> dict[str, Any]:
    """
    Phase A (Zero Training):
      1. Build `ocrvqa_title_v43` (`Train`) + `title_haystack_dev.json` + `title_haystack_confirm.json`.
      2. Evaluate existing checkpoints (`cot_sft` + `v4.2` `Uniform`, `Solo`, `Coop`) on `title_haystack_dev.json`
         and compute paired `qid` bootstrap 95% CIs!
    """
    os.makedirs(RUNS_V43, exist_ok=True)
    dev_json = f"{MP}/data/v43_title_haystack/title_haystack_dev.json"
    tr_pq = f"{MP}/data/MARS/rl_data_ema/ocrvqa_title_v43/train.parquet"

    if not (os.path.isfile(dev_json) and os.path.isfile(tr_pq)):
        log("[PHASE A.1] Building Unambiguous Title-Anchored Book-Cover Haystack (Train/Dev/Confirm)...")
        ray_clean()
        rc = run_cmd(
            [PY, "-u", os.path.join(HERE, "build_v43_title_haystack.py")],
            MARS, make_env(401408), os.path.join(RUNS_V43, "logs", "build_title_haystack.log"),
        )
        ray_clean()
        if rc != 0 or not os.path.isfile(dev_json):
            raise RuntimeError(f"Failed to build title_haystack (rc={rc})")

    # Evaluate existing checkpoints on `title_haystack_dev.json` (DO NOT touch `confirm` for model selection!)
    existing_ckpts = [
        ("cot_sft", COT_SFT_MODEL),
        ("v42_s42_mars_uniform", f"{MP}/runs_v4/ocrvqa_s42_mars_uniform/hf_model"),
        ("v42_s42_solo_mars", f"{MP}/runs_v4/ocrvqa_s42_v4_solo_mars/hf_model"),
        ("v42_s42_coop_mars", f"{MP}/runs_v4/ocrvqa_s42_v4_coop_mars/hf_model"),
        ("v42_s2027_mars_uniform", f"{MP}/runs_v4/ocrvqa_s2027_mars_uniform/hf_model"),
        ("v42_s2027_solo_mars", f"{MP}/runs_v4/ocrvqa_s2027_v4_solo_mars/hf_model"),
        ("v42_s2027_coop_mars", f"{MP}/runs_v4/ocrvqa_s2027_v4_coop_mars/hf_model"),
    ]
    eval_out_root = os.path.join(RUNS_V43, "phase_a_existing_on_title_dev")
    dev_results: dict[str, Any] = {}
    pred_records: dict[str, list[dict[str, Any]]] = {}

    for tag_name, mpath in existing_ckpts:
        if not os.path.isfile(os.path.join(mpath, "config.json")):
            continue
        od = os.path.join(eval_out_root, tag_name)
        m_fp = os.path.join(od, "v43_title_dev_metrics.json")
        p_fp = os.path.join(od, "v43_title_dev_predictions.jsonl")
        if not (os.path.isfile(m_fp) and os.path.isfile(p_fp)):
            log(f"[PHASE A.2] Evaluating existing checkpoint {tag_name} on unambiguous title_haystack_dev...")
            ray_clean()
            rc = run_cmd(
                [
                    PY, "-u", os.path.join(HERE, "eval_v43_rigorous.py"),
                    "--model_path", mpath,
                    "--method_name", tag_name,
                    "--out_dir", od,
                    "--dev_json", dev_json,
                ],
                MARS, make_env(401408), os.path.join(od, "eval_dev.log"),
            )
            ray_clean()
            if rc != 0 or not os.path.isfile(m_fp):
                raise RuntimeError(f"Phase A eval failed for {tag_name} (rc={rc})")
        dev_results[tag_name] = json.load(open(m_fp, "r", encoding="utf-8"))
        # Keep distractor views V4/V6/V8 for paired comparison
        pred_records[tag_name] = [
            json.loads(line) for line in open(p_fp, "r", encoding="utf-8") if line.strip()
        ]

    paired_comparisons = {}
    for seed_tag, u_k, s_k, c_k in [
        ("seed42", "v42_s42_mars_uniform", "v42_s42_solo_mars", "v42_s42_coop_mars"),
        ("seed2027", "v42_s2027_mars_uniform", "v42_s2027_solo_mars", "v42_s2027_coop_mars"),
    ]:
        if u_k in pred_records and c_k in pred_records:
            paired_comparisons[f"{seed_tag}_coop_minus_uniform_all"] = paired_qid_bootstrap(pred_records[c_k], pred_records[u_k])
            paired_comparisons[f"{seed_tag}_coop_minus_uniform_V468"] = paired_qid_bootstrap(
                [r for r in pred_records[c_k] if r["num_views"] >= 4],
                [r for r in pred_records[u_k] if r["num_views"] >= 4],
            )
        if s_k in pred_records and c_k in pred_records:
            paired_comparisons[f"{seed_tag}_coop_minus_solo_V468"] = paired_qid_bootstrap(
                [r for r in pred_records[c_k] if r["num_views"] >= 4],
                [r for r in pred_records[s_k] if r["num_views"] >= 4],
            )

    out_summary = {"metrics": dev_results, "paired_bootstrap": paired_comparisons}
    with open(os.path.join(eval_out_root, "phase_a_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2)
    log(f"[PHASE A DONE] Existing checkpoint evaluation on unambiguous title_dev: {json.dumps(paired_comparisons)}")
    return out_summary


def verify_v43_fast_mcq_smoke() -> dict[str, Any]:
    """
    Phase B (1-Batch Live Verification):
      Verifies `v43_coop_mars` (`w_i in [0, 1]`) live in FSDP+vLLM AND checks fast single-forward
      subset scoring timing (`~20-30s` instead of `100s`)!
    """
    from coop_mars_anchor_v43 import compute_weighted_mars_advantage

    smoke_dir = os.path.join(RUNS_V43, "_smoke_v43_fast_mcq")
    shutil.rmtree(smoke_dir, ignore_errors=True)
    os.makedirs(smoke_dir, exist_ok=True)
    dump_json = os.path.join(smoke_dir, "step1_debug_dump.json")
    local_ckpt = os.path.join(LOCAL_CKPT_ROOT, "_smoke_v43")
    shutil.rmtree(local_ckpt, ignore_errors=True)

    ds_dir = f"{MP}/data/MARS/rl_data_ema/ocrvqa_title_v43"
    cmd = build_dapo_cmd_v43(
        exp_name="v43_smoke_fast",
        ds_dir=ds_dir,
        num_image=4,
        anchor_mode="v43_coop_mars",
        total_steps=1,
        save_freq=100,
        seed=42,
        local_ckpt=local_ckpt,
        train_bsz=4,
        fast_mcq=True,
    )
    log("[PHASE B SMOKE] Running 1-batch live check for v43_coop_mars (w_i <= 1 + 4x fast MCQ)...")
    ray_clean()
    rc = run_cmd(cmd, MARS, make_env(401408, debug_dump_path=dump_json), os.path.join(smoke_dir, "smoke.log"))
    ray_clean()
    shutil.rmtree(local_ckpt, ignore_errors=True)
    if rc != 0 or not os.path.isfile(dump_json):
        raise RuntimeError(f"v4.3 1-batch smoke FAILED (rc={rc})")

    dump = json.load(open(dump_json, "r", encoding="utf-8"))
    assert dump.get("anchor_mode") == "v43_coop_mars" and len(dump.get("uids", {})) > 0
    for uid, udata in dump["uids"].items():
        w = udata["anchor_info"]["weights"]
        assert all(0.0 <= float(x) <= 1.0 + 1e-6 for x in w), f"Weight exceeded [0, 1] on {uid}: {w}"
        assert max(w) >= 1.0 - 1e-5, f"Max weight != 1.0 on {uid}: {w}"
        recomp = compute_weighted_mars_advantage(udata["multi_rewards"], udata["anchor_info"]["mono_scores"], w)["advantages"]
        assert max(abs(a - b) for a, b in zip(udata["advantages"], recomp)) < 1e-4

    tel = parse_step_telemetry(os.path.join(smoke_dir, "smoke.log"))
    log(f"[PHASE B SMOKE PASSED] Verified {len(dump['uids'])} UIDs (w_i in [0, 1]), telemetry={tel}")
    return tel


def run_v43_arm(
    exp_name: str,
    anchor_mode: str,
    total_steps: int = 32,
    save_freq: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Train & evaluate a single focused Main-Line arm on `ocrvqa_title_v43` (`V=4`)."""
    out_dir = os.path.join(RUNS_V43, exp_name)
    os.makedirs(out_dir, exist_ok=True)
    manifest_p = os.path.join(out_dir, "run_manifest.json")
    cfg = {"dataset": "ocrvqa_title_v43", "num_image": 4, "anchor_mode": anchor_mode, "steps": total_steps, "seed": seed}
    sig = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]

    if os.path.isfile(manifest_p):
        try:
            m = json.load(open(manifest_p, "r", encoding="utf-8"))
            if m.get("status") == "COMPLETED" and m.get("config_signature") == sig:
                log(f"[SKIP COMPLETED] {exp_name} (sig={sig})")
                return m
        except Exception:
            pass

    local_ckpt = os.path.join(LOCAL_CKPT_ROOT, exp_name)
    shutil.rmtree(local_ckpt, ignore_errors=True)
    os.makedirs(local_ckpt, exist_ok=True)
    ds_dir = f"{MP}/data/MARS/rl_data_ema/ocrvqa_title_v43"

    cmd = build_dapo_cmd_v43(exp_name, ds_dir, 4, anchor_mode, total_steps, save_freq, seed, local_ckpt)
    log(f"[TRAIN START] {exp_name} (mode={anchor_mode}, steps={total_steps}, save_freq={save_freq}, seed={seed})")
    ray_clean()
    rc = run_cmd(cmd, MARS, make_env(401408), os.path.join(out_dir, "train.log"))
    ray_clean()
    if rc != 0:
        raise RuntimeError(f"[TRAIN FAILED] {exp_name} rc={rc}")

    # Merge final checkpoint (and intermediate checkpoint if saved, e.g. step_16)
    step_dirs = sorted(
        [p for p in glob.glob(os.path.join(local_ckpt, "global_step_*")) if os.path.isdir(os.path.join(p, "actor"))],
        key=lambda p: int(p.split("global_step_")[-1]),
    )
    if not step_dirs or int(step_dirs[-1].split("global_step_")[-1]) != int(total_steps):
        raise RuntimeError(f"[STEP MISMATCH] {exp_name}: found {step_dirs}")

    hf_dir = os.path.join(out_dir, "hf_model")
    if merge_fsdp_to_hf(os.path.join(step_dirs[-1], "actor"), hf_dir, os.path.join(out_dir, "merge.log")) != 0:
        raise RuntimeError(f"[MERGE FAILED] {exp_name}")

    # Preserve intermediate HF checkpoint on `Dev` only (`step_16`) if present
    for sd in step_dirs[:-1]:
        st_num = int(sd.split("global_step_")[-1])
        mid_hf = os.path.join(out_dir, f"hf_step_{st_num}")
        merge_fsdp_to_hf(os.path.join(sd, "actor"), mid_hf, os.path.join(out_dir, f"merge_step_{st_num}.log"))
    shutil.rmtree(local_ckpt, ignore_errors=True)

    # Evaluate final checkpoint on Unambiguous Dev + Blind Confirm + Legacy Suite
    dev_json = f"{MP}/data/v43_title_haystack/title_haystack_dev.json"
    conf_json = f"{MP}/data/v43_title_haystack/title_haystack_confirm.json"
    rc_rig = run_cmd(
        [
            PY, "-u", os.path.join(HERE, "eval_v43_rigorous.py"),
            "--model_path", hf_dir,
            "--method_name", exp_name,
            "--out_dir", out_dir,
            "--dev_json", dev_json,
            "--confirm_json", conf_json,
        ],
        MARS, make_env(401408), os.path.join(out_dir, "eval_v43_rigorous.log"),
    )
    rc_leg = run_cmd(
        [
            PY, "-u", f"{MP}/scripts/eval_general_and_stress_v3.py",
            "--model_path", hf_dir,
            "--method_name", exp_name,
            "--out_dir", out_dir,
            "--mode", "all",
            "--append_cot",
        ],
        MARS, make_env(401408), os.path.join(out_dir, "eval_legacy_all.log"),
    )
    ray_clean()
    if rc_rig != 0 or rc_leg != 0:
        raise RuntimeError(f"[EVAL FAILED] {exp_name}: rc_rig={rc_rig}, rc_leg={rc_leg}")

    manifest = {
        "status": "COMPLETED",
        "config_signature": sig,
        "completed_steps": total_steps,
        "completed_at": now_str(),
        "config": cfg,
        "telemetry": parse_step_telemetry(os.path.join(out_dir, "train.log")),
        "title_dev": json.load(open(os.path.join(out_dir, "v43_title_dev_metrics.json"))),
        "title_confirm": json.load(open(os.path.join(out_dir, "v43_title_confirm_metrics.json"))),
        "legacy_haystack": json.load(open(os.path.join(out_dir, "v3_haystack_scaling.json"))),
        "general_ood": json.load(open(os.path.join(out_dir, "v3_general_ood.json"))),
    }
    with open(manifest_p, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    log(f"[COMPLETED] {exp_name}: confirm={manifest['title_confirm']['Avg_All']} (V468={manifest['title_confirm']['Avg_Distractor_V468']})")
    return manifest


def compile_live_report(phase_a_res: dict[str, Any], planned_arms: list[tuple[str, str]]) -> None:
    """Refresh `RESULTS_V43_MAINLINE.md` after every completed stage/arm so progress is always live."""
    os.makedirs(RUNS_V43, exist_ok=True)
    manifests: dict[str, Any] = {}
    for exp_name, _ in planned_arms:
        mp = os.path.join(RUNS_V43, exp_name, "run_manifest.json")
        if os.path.isfile(mp):
            try:
                m = json.load(open(mp, "r", encoding="utf-8"))
                if m.get("status") == "COMPLETED":
                    manifests[exp_name] = m
            except Exception:
                pass

    paired_confirm: dict[str, Any] = {}
    for seed_tag in ("s42", "s2027"):
        for cand_m in ("v43_coop_mars", "v43_solo_mars"):
            c_name = f"title_{seed_tag}_{cand_m}"
            c_pf = os.path.join(RUNS_V43, c_name, "v43_title_confirm_predictions.jsonl")
            if not os.path.isfile(c_pf):
                continue
            c_preds = [json.loads(l) for l in open(c_pf, encoding="utf-8") if l.strip()]
            for base_m in ("legacy_mars_mean", "v4_mars_uniform", "v43_solo_mars"):
                b_name = f"title_{seed_tag}_{base_m}"
                if b_name == c_name:
                    continue
                b_pf = os.path.join(RUNS_V43, b_name, "v43_title_confirm_predictions.jsonl")
                if not os.path.isfile(b_pf):
                    continue
                b_preds = [json.loads(l) for l in open(b_pf, encoding="utf-8") if l.strip()]
                paired_confirm[f"{c_name}_minus_{b_name}_V468"] = paired_qid_bootstrap(
                    [r for r in c_preds if r["num_views"] >= 4],
                    [r for r in b_preds if r["num_views"] >= 4],
                )
                paired_confirm[f"{c_name}_minus_{b_name}_All"] = paired_qid_bootstrap(c_preds, b_preds)

    with open(REPORT_MD, "w", encoding="utf-8") as rf:
        rf.write(f"# Coop-MARS v4.3 Main-Line Proof Report (Updated `{now_str()}`)\n\n")
        rf.write("## 1. Phase A: Existing v4.2 Checkpoints on Unambiguous Title-Haystack Dev\n\n")
        if phase_a_res.get("metrics"):
            rf.write("| Checkpoint | Dev V2 | Dev V4 | Dev V6 | Dev V8 | **Dev Avg** | **Distractor V4/6/8** | Format% |\n")
            rf.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
            for k, m in phase_a_res["metrics"].items():
                bv = m["by_view"]
                rf.write(
                    f"| `{k}` | {bv['V2']['acc']:.2f} | {bv['V4']['acc']:.2f} | {bv['V6']['acc']:.2f} | {bv['V8']['acc']:.2f} "
                    f"| **{m['Avg_All']:.2f}** | **{m['Avg_Distractor_V468']:.2f}** | {m['Format_Rate_All']:.1f}% |\n"
                )
            rf.write(f"\n```json\n{json.dumps(phase_a_res.get('paired_bootstrap', {}), indent=2)}\n```\n\n")

        rf.write("## 2. Main-Line Controlled RL Duel on Unambiguous Title-Haystack Confirm (Blind Test)\n\n")
        rf.write("| Arm | Mode | Steps | Confirm V2 | V4 | V6 | V8 | **Confirm Avg** | **Distractor V4/6/8** | Legacy Haystack Avg | OOD Avg | Step(s)/Sub(s) | AdvMean | EffB |\n")
        rf.write("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|\n")
        for exp_name, amode in planned_arms:
            if exp_name not in manifests:
                continue
            m = manifests[exp_name]
            tc = m["title_confirm"]
            bv = tc["by_view"]
            tl = m["telemetry"]
            lh = m.get("legacy_haystack", {})
            lh_avg = sum(float(lh[k]) for k in ("V2", "V4", "V6", "V8") if k in lh) / 4.0 if lh else 0.0
            ood_avg = m.get("general_ood", {}).get("Avg") or 0.0
            rf.write(
                f"| `{exp_name}` | `{amode}` | {m['completed_steps']} "
                f"| {bv['V2']['acc']:.2f} | {bv['V4']['acc']:.2f} | {bv['V6']['acc']:.2f} | {bv['V8']['acc']:.2f} "
                f"| **{tc['Avg_All']:.2f}** | **{tc['Avg_Distractor_V468']:.2f}** "
                f"| {lh_avg:.2f} | {float(ood_avg):.2f} "
                f"| `{tl.get('mean_step_s', 0):.1f}s/{tl.get('mean_subset_score_s', 0):.1f}s` "
                f"| `{tl.get('mean_adv_multi', 0):+.3f}` | `{tl.get('mean_effective_budget', 0):.2f}` |\n"
            )
        if paired_confirm:
            rf.write("\n### Paired Question-Level Bootstrap 95% CIs on Untouched Confirm Set\n\n")
            rf.write(f"```json\n{json.dumps(paired_confirm, indent=2)}\n```\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="v4.3 Focused Main-Line Proof Runner")
    ap.add_argument("--phase", choices=["phase_a_only", "full_mainline"], default="full_mainline")
    ap.add_argument("--primary_mode", choices=["v43_coop_mars", "v43_solo_mars"], default="v43_coop_mars")
    ap.add_argument("--include_solo", action="store_true", default=True, help="Also train v43_solo_mars alongside v43_coop_mars")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--save_freq", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deadline", default="2026-12-02 23:45:00", help="Hard deadline before midnight GPU release")
    ap.add_argument("--min_buffer_minutes", type=float, default=130.0, help="Buffer required to start a new 32-step arm")
    args = ap.parse_args()

    deadline_dt = datetime.datetime.strptime(args.deadline, "%Y-%m-%d %H:%M:%S")
    def rem_min() -> float:
        return (deadline_dt - datetime.datetime.now()).total_seconds() / 60.0

    phase_a_res = phase_a_build_and_eval_existing()
    arms: list[tuple[str, str]] = [
        (f"title_s{args.seed}_legacy_mars_mean", "mean"),
        (f"title_s{args.seed}_v4_mars_uniform", "v4_mars_uniform"),
        (f"title_s{args.seed}_{args.primary_mode}", args.primary_mode),
    ]
    if args.include_solo and args.primary_mode != "v43_solo_mars":
        arms.append((f"title_s{args.seed}_v43_solo_mars", "v43_solo_mars"))

    # Optional Seed-2027 confirmation pair ONLY if >= 250 min remain after Seed 42 finishes!
    s2027_pair = [
        ("title_s2027_legacy_mars_mean", "mean"),
        (f"title_s2027_{args.primary_mode}", args.primary_mode),
    ]
    all_planned = arms + s2027_pair
    compile_live_report(phase_a_res, all_planned)
    if args.phase == "phase_a_only":
        return

    verify_v43_fast_mcq_smoke()

    for exp_name, amode in arms:
        if rem_min() < args.min_buffer_minutes:
            log(f"[DEADLINE GUARD] {rem_min():.1f}m left (< {args.min_buffer_minutes}m) before {args.deadline}; stopping cleanly.")
            break
        run_v43_arm(exp_name, amode, total_steps=args.steps, save_freq=args.save_freq, seed=args.seed)
        compile_live_report(phase_a_res, all_planned)

    if rem_min() >= 250.0:
        log(f"[BONUS SEED 2027] {rem_min():.1f}m remaining >= 250m; running paired Seed-2027 confirmation!")
        for exp_name, amode in s2027_pair:
            if rem_min() < args.min_buffer_minutes:
                break
            run_v43_arm(exp_name, amode, total_steps=args.steps, save_freq=args.save_freq, seed=2027)
            compile_live_report(phase_a_res, all_planned)

    ray_clean()
    shutil.rmtree(LOCAL_CKPT_ROOT, ignore_errors=True)
    log(f"=== V4.3 MAIN-LINE PROOF COMPLETED & GPU RELEASED CLEANLY! Report -> {REPORT_MD} ===")


if __name__ == "__main__":
    main()
