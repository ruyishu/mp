#!/usr/bin/env python3
"""
Post-Audit Hardened Integration Patcher (`trainer_integration_v4.py`).

Fixes ALL trainer-level audit findings:
  - Supports all 5 v4 modes: `v4_mars_uniform`, `v4_solo_mars`, `v4_solo_mars_shuffled`,
    `v4_coop_mars`, `v4_coop_mars_shuffled`.
  - Sets `"weights": None` initially for non-uniform v4 modes and asserts 100% UID coverage after
    chunked subset scoring (ZERO silent fallback to uniform or vanilla GRPO on missing UIDs).
  - Shares masked `multi_modal_inputs` per `(prompt, mask)` and scores in small prompt chunks (`chunk=4`).
  - Records worker peak GPU VRAM (`perf/actor_max_vram_gb` in `dp_actor.py`), response token count,
    subset scoring wall-clock, `v4/fallback_uniform_frac`, and optional 1-step debug dump
    (`V4_DEBUG_DUMP_PATH`) for live batch verification.
"""
from __future__ import annotations

import json
import os
import py_compile
import shutil

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"

V4_MODES_TUPLE_STR = '("v4_mars_uniform", "v4_solo_mars", "v4_solo_mars_shuffled", "v4_coop_mars", "v4_coop_mars_shuffled")'
V4_SUBSET_MODES_STR = '("v4_solo_mars", "v4_solo_mars_shuffled", "v4_coop_mars", "v4_coop_mars_shuffled")'


def install_v4_modules(src_dir: str) -> None:
    ppo_dir = f"{MARS}/verl/trainer/ppo"
    for fn in ("coop_mars_anchor.py", "subset_prob_scorer.py"):
        src = os.path.join(src_dir, fn)
        dst = os.path.join(ppo_dir, fn)
        shutil.copy2(src, dst)
        py_compile.compile(dst, doraise=True)
        print(f"[OK] Installed & compiled {dst}")


def patch_evidential_anchor() -> None:
    ev_path = f"{MARS}/verl/trainer/ppo/evidential_anchor.py"
    bak = ev_path + ".bak_pre_v4_coop"
    if os.path.exists(bak):
        shutil.copy2(bak, ev_path)
    else:
        shutil.copy2(ev_path, bak)

    src = open(ev_path, "r", encoding="utf-8").read()
    src = src.replace(
        "  - 'asterism'   : Max mono-source anchor + trajectory log-prob ratio reweighting",
        "  - 'asterism'   : Legacy sequence-level approximation ONLY (NOT original token-level CICA)",
    )

    anchor_target = """    scores = token_level_rewards.sum(dim=-1)
    device = scores.device
    bsz = scores.shape[0]"""

    anchor_replacement = """    # V4_COOP_MARS_DISPATCH: isolated routing with strict UID & weight verification
    if isinstance(mono_info, dict):
        _sample_vals = [v for k, v in mono_info.items() if isinstance(v, dict) and str(v.get("mode", "")).startswith("v4_")]
        if _sample_vals:
            from verl.trainer.ppo.coop_mars_anchor import compute_coop_mars_batch_advantage

            return compute_coop_mars_batch_advantage(
                token_level_rewards=token_level_rewards,
                response_mask=response_mask,
                index=index,
                mono_info=mono_info,
                epsilon=epsilon,
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            )

    scores = token_level_rewards.sum(dim=-1)
    device = scores.device
    bsz = scores.shape[0]"""

    assert anchor_target in src, "Expected anchor_target in evidential_anchor.py"
    src = src.replace(anchor_target, anchor_replacement, 1)
    open(ev_path, "w", encoding="utf-8").write(src)
    py_compile.compile(ev_path, doraise=True)
    print(f"[OK] Patched & compiled {ev_path}")


def patch_dp_actor_vram_metric() -> None:
    ac_path = f"{MARS}/verl/workers/actor/dp_actor.py"
    bak = ac_path + ".bak_pre_v4_coop"
    if os.path.exists(bak):
        shutil.copy2(bak, ac_path)
    else:
        shutil.copy2(ac_path, bak)

    src = open(ac_path, "r", encoding="utf-8").read()
    target = 'mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}'
    repl = (
        'mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item(), '
        '"perf/actor_max_vram_gb": (float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0)}'
    )
    if target in src:
        src = src.replace(target, repl, 1)
    open(ac_path, "w", encoding="utf-8").write(src)
    py_compile.compile(ac_path, doraise=True)
    print(f"[OK] Patched & compiled {ac_path} (worker VRAM telemetry)")


def patch_dapo_ray_trainer() -> None:
    tr_path = f"{MARS}/recipe/dapo/dapo_ray_trainer.py"
    bak = tr_path + ".bak_pre_v4_coop"
    if os.path.exists(bak):
        shutil.copy2(bak, tr_path)
    else:
        shutil.copy2(tr_path, bak)

    src = open(tr_path, "r", encoding="utf-8").read()

    # 1. Fixed-slot neutral-canvas mono probing for v4_* modes
    target_else_mono = """                            else:
                                new_multimodal_data.append({"image": [chosen_img for _ in range(len(src_imgs))]})
                                new_raw_prompt_ids.append(_cur_mono_rids[sub_index])"""
    v4_mono_branch = """                            elif str(anchor_mode).startswith("v4_") and str(self.config.algorithm.get("v4_mono_mask_mode", "neutral_slot")) == "neutral_slot":
                                from verl.trainer.ppo.subset_prob_scorer import make_neutral_canvas

                                if len(src_imgs) != num_image:
                                    raise ValueError(f"[v4 mono probe] Image count mismatch: len(src_imgs)={len(src_imgs)} != data.num_image={num_image}")
                                _slot_imgs = [
                                    src_imgs[_si] if _si == view_idx else make_neutral_canvas(src_imgs[_si], "mean_gray")
                                    for _si in range(len(src_imgs))
                                ]
                                new_multimodal_data.append({"image": _slot_imgs})
                                new_raw_prompt_ids.append(_cur_mono_rids[sub_index])
                            else:
                                new_multimodal_data.append({"image": [chosen_img for _ in range(len(src_imgs))]})
                                new_raw_prompt_ids.append(_cur_mono_rids[sub_index])"""
    assert target_else_mono in src, "Expected target_else_mono in dapo_ray_trainer.py"
    src = src.replace(target_else_mono, v4_mono_branch, 1)

    # 2. Store mono_scores WITHOUT fake default weights on non-uniform v4 modes (`weights=None` forces strict check!)
    target_branch = '                            if anchor_mode in ("mean", "max", "asterism"):'
    v4_branch = f'''                            if anchor_mode in {V4_MODES_TUPLE_STR}:
                                v_scores = mono_score_raw[base_off : base_off + num_image].detach().float().cpu().tolist()
                                mono_score_dict[u_id] = {{
                                    "mode": anchor_mode,
                                    "mono_scores": v_scores,
                                    "weights": ([1.0] * num_image if anchor_mode == "v4_mars_uniform" else None),
                                }}
                            elif anchor_mode in ("mean", "max", "asterism"):'''
    assert target_branch in src, "Expected target_branch in dapo_ray_trainer.py"
    src = src.replace(target_branch, v4_branch, 1)

    # 3. Clean symmetric group filter for v4_* modes
    target_filter = '                        if anchor_mode in ("none", "mvc", "mvc_nocal", "mvc_corl"):'
    v4_filter = f'''                        _v4_modes = {V4_MODES_TUPLE_STR}
                        if anchor_mode in _v4_modes:
                            _filt_zero = bool(self.config.algorithm.get("filter_zero_multi_std", True))
                            if _filt_zero:
                                kept_prompt_uids = [
                                    uid for uid, std in prompt_uid2metric_std.items()
                                    if std > 1e-6 or len(prompt_uid2metric_vals[uid]) == 1
                                ]
                                if not kept_prompt_uids:
                                    kept_prompt_uids = list(prompt_uid2metric_std.keys())[:1]
                            else:
                                kept_prompt_uids = list(prompt_uid2metric_std.keys())
                        elif anchor_mode in ("none", "mvc", "mvc_nocal", "mvc_corl"):'''
    assert target_filter in src, "Expected target_filter in dapo_ray_trainer.py"
    src = src.replace(target_filter, v4_filter, 1)

    # 4. Chunked subset scoring on unique kept prompts + strict UID assertion + optional debug JSON dump
    target_adv_block = '                    with marked_timer("adv", timing_raw, "brown"):'
    v4_subset_block = f'''                    if anchor_mode in {V4_MODES_TUPLE_STR}:
                        if not isinstance(mono_score, dict):
                            raise RuntimeError(f"[v4] Expected dict mono_score for mode={{anchor_mode}}, got {{type(mono_score)}}")
                        _seen_u = {{}}
                        _uniq_idxs = []
                        _uniq_uids = []
                        for _bi, _bu in enumerate(batch.non_tensor_batch["uid"]):
                            if _bu not in _seen_u:
                                _seen_u[_bu] = True
                                _uniq_idxs.append(_bi)
                                _uniq_uids.append(_bu)
                            if _bu not in mono_score:
                                raise RuntimeError(f"[v4] Kept batch UID {{_bu!r}} missing from mono_score_dict!")

                        if anchor_mode in {V4_SUBSET_MODES_STR}:
                            with marked_timer("v4_subset_score", timing_raw, "purple"):
                                from verl.trainer.ppo.coop_mars_anchor import compute_anchor_weights, compute_solo_and_removal
                                from verl.trainer.ppo.subset_prob_scorer import score_verl_subsets_chunked

                                _uniq_batch = batch[_uniq_idxs]
                                _p_len = _uniq_batch.batch["prompts"].shape[1]
                                _uniq_p_batch = deepcopy(_uniq_batch)
                                _uniq_p_batch.batch["input_ids"] = _uniq_batch.batch["prompts"]
                                _uniq_p_batch.batch["attention_mask"] = _uniq_batch.batch["attention_mask"][:, :_p_len]
                                if _uniq_batch.batch["position_ids"].ndim == 3:
                                    _uniq_p_batch.batch["position_ids"] = _uniq_batch.batch["position_ids"][:, :, :_p_len]
                                else:
                                    _uniq_p_batch.batch["position_ids"] = _uniq_batch.batch["position_ids"][:, :_p_len]

                                _n_img_v4 = int(self.config.data.num_image)
                                _dp_ws = max(1, int(self.config.trainer.n_gpus_per_node) * int(self.config.trainer.nnodes))
                                _v4_utils = score_verl_subsets_chunked(
                                    actor_rollout_wg=self.actor_rollout_wg,
                                    prompt_batch=_uniq_p_batch,
                                    tokenizer=self.tokenizer,
                                    num_views=_n_img_v4,
                                    subset_mode=anchor_mode,
                                    dp_world_size=_dp_ws,
                                    chunk_prompts=4,
                                )
                                for _ui, _uid in enumerate(_uniq_uids):
                                    _u_sub = _v4_utils[_ui]
                                    if anchor_mode in ("v4_solo_mars", "v4_solo_mars_shuffled"):
                                        _u_emp = float(_u_sub[0])
                                        _d_solo = [float(_u_sub[1 << _vi]) - _u_emp for _vi in range(_n_img_v4)]
                                        _d_rem = [0.0] * _n_img_v4
                                    else:
                                        _d_solo, _d_rem = compute_solo_and_removal(_u_sub, _n_img_v4)
                                    _shuf_seed = int(self.global_steps * 100003 + _ui * 997 + 42)
                                    _winfo = compute_anchor_weights(
                                        delta_solo=_d_solo,
                                        delta_rem=_d_rem,
                                        mode=anchor_mode,
                                        solo_mix=float(self.config.algorithm.get("v4_solo_mix", 0.5)),
                                        min_signal=float(self.config.algorithm.get("v4_min_signal", 0.02)),
                                        shuffle_seed=_shuf_seed,
                                    )
                                    mono_score[_uid]["weights"] = _winfo["weights"]
                                    mono_score[_uid]["alpha"] = _winfo["alpha"]
                                    mono_score[_uid]["delta_solo"] = _winfo["delta_solo"]
                                    mono_score[_uid]["delta_rem"] = _winfo["delta_rem"]
                                    mono_score[_uid]["fallback_uniform"] = _winfo["fallback_uniform"]
                                    ema_step_stats.setdefault("v4_delta_solo", []).extend(_winfo["delta_solo"])
                                    ema_step_stats.setdefault("v4_delta_rem", []).extend(_winfo["delta_rem"])
                                    ema_step_stats.setdefault("v4_weight_ent", []).append(_winfo["weight_entropy"])
                                    ema_step_stats.setdefault("v4_fallback_uniform", []).append(1.0 if _winfo["fallback_uniform"] else 0.0)
                                    ema_step_stats.setdefault("v4_neg_rem_frac", []).append(
                                        float(_winfo["neg_rem_count"]) / float(max(1, _n_img_v4))
                                    )
                                del _uniq_p_batch, _uniq_batch

                        # Final strict check: zero None weights allowed in batch
                        for _uid in _uniq_uids:
                            if mono_score[_uid].get("weights") is None:
                                raise RuntimeError(f"[v4] Weights still None after subset scoring for UID={{_uid!r}}")

                    with marked_timer("adv", timing_raw, "brown"):'''
    assert target_adv_block in src, "Expected target_adv_block in dapo_ray_trainer.py"
    src = src.replace(target_adv_block, v4_subset_block, 1)

    # 5. Optional V4_DEBUG_DUMP_PATH right after compute_advantage for 1-batch live audit!
    target_after_adv = """                        batch = compute_advantage(
                            batch,
                            mono_score,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                        )"""
    v4_after_adv = target_after_adv + """
                        _dbg_p = os.environ.get("V4_DEBUG_DUMP_PATH", "").strip()
                        if _dbg_p and self.global_steps <= 1 and str(anchor_mode).startswith("v4_"):
                            import json as _js_dbg
                            _dump_uids = {}
                            _b_scores = batch.batch["token_level_rewards"].sum(dim=-1).detach().float().cpu().tolist()
                            _b_advs = batch.batch["advantages"][:, 0].detach().float().cpu().tolist()
                            for _ri, _ru in enumerate(batch.non_tensor_batch["uid"]):
                                _d_ent = _dump_uids.setdefault(str(_ru), {
                                    "mode": anchor_mode,
                                    "multi_rewards": [],
                                    "advantages": [],
                                    "anchor_info": mono_score.get(_ru, {}),
                                })
                                _d_ent["multi_rewards"].append(round(float(_b_scores[_ri]), 5))
                                _d_ent["advantages"].append(round(float(_b_advs[_ri]), 6))
                            with open(_dbg_p, "w", encoding="utf-8") as _dfp:
                                _js_dbg.dump({"step": int(self.global_steps), "anchor_mode": anchor_mode, "uids": _dump_uids}, _dfp, indent=2)
"""
    assert target_after_adv in src, "Expected target_after_adv in dapo_ray_trainer.py"
    src = src.replace(target_after_adv, v4_after_adv, 1)

    # 6. Strictly disable Push/Pull contrastive auxiliary loss for all v4_* modes
    target_contrast = '                    _mvc_c_mode = os.environ.get("MVC_CONTRAST_MODE", "").strip()'
    v4_contrast = (
        '                    _mvc_c_mode = "" if str(anchor_mode).startswith("v4_") '
        'else os.environ.get("MVC_CONTRAST_MODE", "").strip()'
    )
    assert target_contrast in src, "Expected target_contrast in dapo_ray_trainer.py"
    src = src.replace(target_contrast, v4_contrast, 1)

    # 7. Log v4 metrics + response token count
    target_metrics = '                    metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))'
    v4_metrics = '''                    if str(anchor_mode).startswith("v4_"):
                        for _mk, _mv in list(ema_step_stats.items()):
                            if _mk.startswith("v4_") and _mv:
                                metrics[f"v4/{_mk[3:]}"] = float(np.mean(_mv))
                        metrics["perf/total_resp_tokens"] = float(batch.batch["response_mask"].sum().item())
                    metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))'''
    if target_metrics in src:
        src = src.replace(target_metrics, v4_metrics, 1)

    open(tr_path, "w", encoding="utf-8").write(src)
    py_compile.compile(tr_path, doraise=True)
    print(f"[OK] Patched & compiled {tr_path}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    install_v4_modules(here)
    patch_evidential_anchor()
    patch_dp_actor_vram_metric()
    patch_dapo_ray_trainer()
    print("=== V4.1 POST-AUDIT HARDENED TRAINER INTEGRATION COMPLETED CLEANLY ===")
