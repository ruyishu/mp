#!/usr/bin/env python3
"""
v4.3 Main-Line Hardened Trainer Integration (`trainer_integration_v43.py`).

Upgrades over v4.2:
  1. Installs `coop_mars_anchor_v43.py` (as `coop_mars_anchor.py`) and `subset_prob_scorer_v43.py`
     (as `subset_prob_scorer.py`) into `MARS/verl/trainer/ppo/`.
  2. Supports ALL v4.3 modes (`v43_coop_mars`, `v43_solo_mars`, `v43_coop_mars_shuffled`,
     `v43_solo_mars_shuffled`, `v43_budget_matched_uniform`, `v43_mono_reward_gate`) PLUS
     `v4_mars_uniform` AND original `legacy_mars_mean` (`anchor_mode=mean`, untouched original branch!).
  3. Patches `dp_actor.py` + `fsdp_workers.py` with the 1-forward candidate log-prob fast path
     (`v43_cand_token_ids` -> `v43_cand_log_probs`), cutting MCQ subset scoring from 40 rows to 10 rows
     (`~4x` speedup: `100s/step -> ~25s/step`) without changing `compute_log_prob`'s return tuple!
  4. Logs rich v4.3 telemetry (`ema/v4_effective_budget_mean`, `ema/v4_w_changed_adv_same_mean`,
     `ema/v4_fallback_uniform_mean`, `ema/v4_weight_ent_mean`).
"""
from __future__ import annotations

import os
import py_compile
import shutil

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"

ALL_V43_MODES_STR = (
    '("v4_mars_uniform", "v4_solo_mars", "v4_solo_mars_shuffled", "v4_coop_mars", "v4_coop_mars_shuffled", '
    '"v43_solo_mars", "v43_solo_mars_shuffled", "v43_coop_mars", "v43_coop_mars_shuffled", '
    '"v43_budget_matched_uniform", "v43_mono_reward_gate")'
)
SUBSET_V43_MODES_STR = (
    '("v4_solo_mars", "v4_solo_mars_shuffled", "v4_coop_mars", "v4_coop_mars_shuffled", '
    '"v43_solo_mars", "v43_solo_mars_shuffled", "v43_coop_mars", "v43_coop_mars_shuffled", '
    '"v43_budget_matched_uniform")'
)


def install_v43_modules(src_dir: str) -> None:
    ppo_dir = f"{MARS}/verl/trainer/ppo"
    mapping = [
        ("coop_mars_anchor_v43.py", "coop_mars_anchor.py"),
        ("subset_prob_scorer_v43.py", "subset_prob_scorer.py"),
    ]
    for src_fn, dst_fn in mapping:
        src = os.path.join(src_dir, src_fn)
        dst = os.path.join(ppo_dir, dst_fn)
        shutil.copy2(src, dst)
        py_compile.compile(dst, doraise=True)
        print(f"[OK] Installed & compiled {dst} (from {src_fn})")


def patch_evidential_anchor() -> None:
    ev_path = f"{MARS}/verl/trainer/ppo/evidential_anchor.py"
    bak = ev_path + ".bak_pre_v4_coop"
    if os.path.exists(bak):
        shutil.copy2(bak, ev_path)
    else:
        shutil.copy2(ev_path, bak)

    src = open(ev_path, "r", encoding="utf-8").read()
    anchor_target = """    scores = token_level_rewards.sum(dim=-1)
    device = scores.device
    bsz = scores.shape[0]"""

    anchor_replacement = """    # V43_COOP_MARS_DISPATCH: isolated routing for all v4_* and v43_* modes
    if isinstance(mono_info, dict):
        _sample_vals = [
            v for k, v in mono_info.items()
            if isinstance(v, dict) and str(v.get("mode", "")).startswith(("v4_", "v43_"))
        ]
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


def patch_dp_actor_and_fsdp_workers() -> None:
    # 1) Patch dp_actor.py: worker VRAM telemetry + 1-forward MCQ candidate log-prob extraction
    ac_path = f"{MARS}/verl/workers/actor/dp_actor.py"
    bak = ac_path + ".bak_pre_v4_coop"
    if os.path.exists(bak):
        shutil.copy2(bak, ac_path)
    else:
        shutil.copy2(ac_path, bak)

    src = open(ac_path, "r", encoding="utf-8").read()

    # 1a. Worker peak VRAM metric
    t_vram = 'mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item()}'
    r_vram = (
        'mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item(), '
        '"perf/actor_max_vram_gb": (float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0)}'
    )
    if t_vram in src:
        src = src.replace(t_vram, r_vram, 1)

    # 1b. Inside _forward_micro_batch: capture exact candidate log-probs at `<answer>` last token!
    t_logits = """                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)"""
    r_logits = """                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    if "v43_cand_token_ids" in micro_batch and not self.use_ulysses_sp:
                        _last_idx = (cu_seqlens[1:] - 1).to(torch.long)
                        _last_lp = torch.log_softmax(logits_rmpad[_last_idx].float(), dim=-1)
                        self._micro_v43_cand_lps = _last_lp.gather(-1, micro_batch["v43_cand_token_ids"].to(_last_lp.device))
                    else:
                        self._micro_v43_cand_lps = None
                    logits_rmpad.div_(temperature)"""
    assert t_logits in src, "Expected logits_rmpad block in dp_actor.py"
    src = src.replace(t_logits, r_logits, 1)

    # 1c. Inside compute_log_prob: pass `v43_cand_token_ids` through micro-batching & dynamic restore
    t_sel = """        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]"""
    r_sel = """        _has_v43_cands = "v43_cand_token_ids" in data.batch.keys()
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"] + (["v43_cand_token_ids"] if _has_v43_cands else [])"""
    assert t_sel in src, "Expected select_keys in dp_actor.py compute_log_prob"
    src = src.replace(t_sel, r_sel, 1)

    t_loop = """        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)"""
    r_loop = """        log_probs_lst = []
        entropy_lst = []
        v43_cand_lst = []
        self._last_v43_cand_lps = None
        for micro_batch in micro_batches:
            self._micro_v43_cand_lps = None
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy
                )
            log_probs_lst.append(log_probs)
            if _has_v43_cands and getattr(self, "_micro_v43_cand_lps", None) is not None:
                v43_cand_lst.append(self._micro_v43_cand_lps)
            if calculate_entropy:
                entropy_lst.append(entropy)"""
    assert t_loop in src, "Expected micro_batch loop in dp_actor.py compute_log_prob"
    src = src.replace(t_loop, r_loop, 1)

    t_ret = """        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)

        return log_probs, entropys"""
    r_ret = """        if _has_v43_cands and len(v43_cand_lst) > 0:
            _v43_cat = torch.concat(v43_cand_lst, dim=0)
            if use_dynamic_bsz:
                _v43_cat = restore_dynamic_batch(_v43_cat, batch_idx_list)
            self._last_v43_cand_lps = _v43_cat

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)

        return log_probs, entropys"""
    assert t_ret in src, "Expected return block in dp_actor.py compute_log_prob"
    src = src.replace(t_ret, r_ret, 1)

    open(ac_path, "w", encoding="utf-8").write(src)
    py_compile.compile(ac_path, doraise=True)
    print(f"[OK] Patched & compiled {ac_path} (4x fast single-forward MCQ candidate logprobs)")

    # 2) Patch fsdp_workers.py to attach `v43_cand_log_probs` into output DataProto
    fw_path = f"{MARS}/verl/workers/fsdp_workers.py"
    fw_bak = fw_path + ".bak_pre_v43"
    if os.path.exists(fw_bak):
        shutil.copy2(fw_bak, fw_path)
    else:
        shutil.copy2(fw_path, fw_bak)

    fw_src = open(fw_path, "r", encoding="utf-8").read()
    t_fw = """            with adapter_ctx:
                output, entropys = self.actor.compute_log_prob(data=data, calculate_entropy=True)
            output = DataProto.from_dict(
                tensors={"old_log_probs": output, "entropys": entropys},
                meta_info={"temperature": self.config.rollout.temperature},
            )"""
    r_fw = """            with adapter_ctx:
                output, entropys = self.actor.compute_log_prob(data=data, calculate_entropy=True)
            _out_tensors = {"old_log_probs": output, "entropys": entropys}
            if getattr(self.actor, "_last_v43_cand_lps", None) is not None:
                _out_tensors["v43_cand_log_probs"] = self.actor._last_v43_cand_lps
                self.actor._last_v43_cand_lps = None
            output = DataProto.from_dict(
                tensors=_out_tensors,
                meta_info={"temperature": self.config.rollout.temperature},
            )"""
    assert t_fw in fw_src, "Expected compute_log_prob dict wrap in fsdp_workers.py"
    fw_src = fw_src.replace(t_fw, r_fw, 1)
    open(fw_path, "w", encoding="utf-8").write(fw_src)
    py_compile.compile(fw_path, doraise=True)
    print(f"[OK] Patched & compiled {fw_path}")


def patch_dapo_ray_trainer() -> None:
    tr_path = f"{MARS}/recipe/dapo/dapo_ray_trainer.py"
    bak = tr_path + ".bak_pre_v4_coop"
    if os.path.exists(bak):
        shutil.copy2(bak, tr_path)
    else:
        shutil.copy2(tr_path, bak)

    src = open(tr_path, "r", encoding="utf-8").read()

    # 1. Fixed-slot neutral-canvas mono probing for v4_* and v43_* modes (original `mean` stays untouched!)
    target_else_mono = """                            else:
                                new_multimodal_data.append({"image": [chosen_img for _ in range(len(src_imgs))]})
                                new_raw_prompt_ids.append(_cur_mono_rids[sub_index])"""
    v43_mono_branch = """                            elif str(anchor_mode).startswith(("v4_", "v43_")) and str(self.config.algorithm.get("v4_mono_mask_mode", "neutral_slot")) == "neutral_slot":
                                from verl.trainer.ppo.subset_prob_scorer import make_neutral_canvas

                                if len(src_imgs) != num_image:
                                    raise ValueError(f"[v43 mono probe] Image count mismatch: {len(src_imgs)} != {num_image}")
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
    src = src.replace(target_else_mono, v43_mono_branch, 1)

    # 2. Store mono_scores (with immediate free weights for v4_mars_uniform and v43_mono_reward_gate)
    target_branch = '                            if anchor_mode in ("mean", "max", "asterism"):'
    v43_branch = f'''                            if anchor_mode in {ALL_V43_MODES_STR}:
                                v_scores = mono_score_raw[base_off : base_off + num_image].detach().float().cpu().tolist()
                                if anchor_mode == "v4_mars_uniform":
                                    _init_w = [1.0] * num_image
                                elif anchor_mode == "v43_mono_reward_gate":
                                    from verl.trainer.ppo.coop_mars_anchor import compute_anchor_weights as _caw_free
                                    _init_w = _caw_free([0.0]*num_image, [0.0]*num_image, mode="v43_mono_reward_gate", mono_rewards=v_scores)["weights"]
                                else:
                                    _init_w = None
                                mono_score_dict[u_id] = {{
                                    "mode": anchor_mode,
                                    "mono_scores": v_scores,
                                    "weights": _init_w,
                                }}
                            elif anchor_mode in ("mean", "max", "asterism"):'''
    assert target_branch in src, "Expected target_branch in dapo_ray_trainer.py"
    src = src.replace(target_branch, v43_branch, 1)

    # 3. Clean symmetric group filter for v4_* and v43_* modes
    target_filter = '                        if anchor_mode in ("none", "mvc", "mvc_nocal", "mvc_corl"):'
    v43_filter = f'''                        if anchor_mode in {ALL_V43_MODES_STR}:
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
    src = src.replace(target_filter, v43_filter, 1)

    # 4. Fast single-forward subset scoring + v4.3 telemetry
    target_adv_block = '                    with marked_timer("adv", timing_raw, "brown"):'
    v43_subset_block = f'''                    if anchor_mode in {ALL_V43_MODES_STR}:
                        if not isinstance(mono_score, dict):
                            raise RuntimeError(f"[v43] Expected dict mono_score for mode={{anchor_mode}}, got {{type(mono_score)}}")
                        _seen_u = {{}}
                        _uniq_idxs, _uniq_uids = [], []
                        for _bi, _bu in enumerate(batch.non_tensor_batch["uid"]):
                            if _bu not in _seen_u:
                                _seen_u[_bu] = True
                                _uniq_idxs.append(_bi)
                                _uniq_uids.append(_bu)
                            if _bu not in mono_score:
                                raise RuntimeError(f"[v43] Kept batch UID {{_bu!r}} missing from mono_score_dict!")

                        if anchor_mode in {SUBSET_V43_MODES_STR}:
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
                                _fast_mcq = bool(self.config.algorithm.get("v43_fast_mcq", True))
                                _v4_utils = score_verl_subsets_chunked(
                                    actor_rollout_wg=self.actor_rollout_wg,
                                    prompt_batch=_uniq_p_batch,
                                    tokenizer=self.tokenizer,
                                    num_views=_n_img_v4,
                                    subset_mode=anchor_mode,
                                    dp_world_size=_dp_ws,
                                    chunk_prompts=4,
                                    fast_single_forward_mcq=_fast_mcq,
                                )
                                for _ui, _uid in enumerate(_uniq_uids):
                                    _u_sub = _v4_utils[_ui]
                                    if "solo" in anchor_mode:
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
                                        mono_rewards=mono_score[_uid]["mono_scores"],
                                        shuffle_seed=_shuf_seed,
                                    )
                                    mono_score[_uid]["weights"] = _winfo["weights"]
                                    mono_score[_uid]["alpha"] = _winfo["alpha"]
                                    mono_score[_uid]["effective_budget"] = _winfo["effective_budget"]
                                    mono_score[_uid]["delta_solo"] = _winfo["delta_solo"]
                                    mono_score[_uid]["delta_rem"] = _winfo["delta_rem"]
                                    mono_score[_uid]["fallback_uniform"] = _winfo["fallback_uniform"]
                                    ema_step_stats.setdefault("v4_delta_solo", []).extend(_winfo["delta_solo"])
                                    ema_step_stats.setdefault("v4_delta_rem", []).extend(_winfo["delta_rem"])
                                    ema_step_stats.setdefault("v4_weight_ent", []).append(_winfo["weight_entropy"])
                                    ema_step_stats.setdefault("v4_effective_budget", []).append(_winfo["effective_budget"])
                                    ema_step_stats.setdefault("v4_fallback_uniform", []).append(1.0 if _winfo["fallback_uniform"] else 0.0)
                                    ema_step_stats.setdefault("v4_neg_rem_frac", []).append(
                                        float(_winfo["neg_rem_count"]) / float(max(1, _n_img_v4))
                                    )
                                del _uniq_p_batch, _uniq_batch

                        # Record Reviewer's pure-chaining / flat-mono invariance rate per unique prompt!
                        from verl.trainer.ppo.coop_mars_anchor import compute_weighted_mars_advantage as _cwma_diag
                        _raw_s_all = batch.batch["token_level_rewards"].sum(dim=-1).detach().float().cpu().tolist()
                        _u2r = {{}}
                        for _ri, _ru in enumerate(batch.non_tensor_batch["uid"]):
                            _u2r.setdefault(_ru, []).append(_raw_s_all[_ri])
                        for _uid in _uniq_uids:
                            if mono_score[_uid].get("weights") is None:
                                raise RuntimeError(f"[v43] Weights still None after subset scoring for UID={{_uid!r}}")
                            _dres = _cwma_diag(_u2r[_uid], mono_score[_uid]["mono_scores"], mono_score[_uid]["weights"])
                            ema_step_stats.setdefault("v4_w_changed_adv_same", []).append(
                                1.0 if _dres["weight_changed_but_adv_unchanged"] else 0.0
                            )

                    with marked_timer("adv", timing_raw, "brown"):'''
    assert target_adv_block in src, "Expected target_adv_block in dapo_ray_trainer.py"
    src = src.replace(target_adv_block, v43_subset_block, 1)

    # 5. Optional V4_DEBUG_DUMP_PATH for live 1-batch smoke verification
    target_after_adv = """                        batch = compute_advantage(
                            batch,
                            mono_score,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                        )"""
    v43_after_adv = target_after_adv + """
                        _dbg_p = os.environ.get("V4_DEBUG_DUMP_PATH", "").strip()
                        if _dbg_p and self.global_steps <= 1 and str(anchor_mode).startswith(("v4_", "v43_")):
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
    src = src.replace(target_after_adv, v43_after_adv, 1)

    # 6. Disable Push/Pull contrastive auxiliary loss for all v4_*/v43_* modes
    target_contrast = '                    _mvc_c_mode = os.environ.get("MVC_CONTRAST_MODE", "").strip()'
    v43_contrast = (
        '                    _mvc_c_mode = "" if str(anchor_mode).startswith(("v4_", "v43_")) '
        'else os.environ.get("MVC_CONTRAST_MODE", "").strip()'
    )
    assert target_contrast in src, "Expected target_contrast in dapo_ray_trainer.py"
    src = src.replace(target_contrast, v43_contrast, 1)

    # 7. Log response token count & explicit v4 metrics
    target_metrics = '                    metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))'
    v43_metrics = '''                    if str(anchor_mode).startswith(("v4_", "v43_")):
                        for _mk, _mv in list(ema_step_stats.items()):
                            if _mk.startswith("v4_") and _mv:
                                metrics[f"v4/{_mk[3:]}"] = float(np.mean(_mv))
                    metrics["perf/total_resp_tokens"] = float(batch.batch["response_mask"].sum().item())
                    metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))'''
    if target_metrics in src:
        src = src.replace(target_metrics, v43_metrics, 1)

    open(tr_path, "w", encoding="utf-8").write(src)
    py_compile.compile(tr_path, doraise=True)
    print(f"[OK] Patched & compiled {tr_path}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    install_v43_modules(here)
    patch_evidential_anchor()
    patch_dp_actor_and_fsdp_workers()
    patch_dapo_ray_trainer()
    print("=== V4.3 HARDENED TRAINER INTEGRATION COMPLETED CLEANLY ===")
