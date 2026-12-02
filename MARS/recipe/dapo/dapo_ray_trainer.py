# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import uuid
from collections import defaultdict
from copy import deepcopy
from pprint import pprint

import numpy as np
import os
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)
from verl.trainer.ppo.ray_trainer import (
    AdvantageEstimator,
    RayPPOTrainer,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.utils.profiler import marked_timer


class RayDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        timing_raw = defaultdict(float)
        batch = None
        mono_score_dict = {}
        mono_rescue_dict = {}
        ema_step_stats = defaultdict(list)
        num_prompt_in_batch = 0
        num_gen_batches = 0
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}

                do_profile = (
                    self.global_steps in self.config.trainer.profile_steps
                    if self.config.trainer.profile_steps is not None
                    else False
                )
                with marked_timer("start_profile", timing_raw):
                    if do_profile:
                        self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
                        if self.use_reference_policy:
                            self.ref_policy_wg.start_profile()
                        if self.use_critic:
                            self.critic_wg.start_profile()
                        if self.use_rm:
                            self.rm_wg.start_profile()

                new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                new_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
                )
                num_gen_batches += 1

                anchor_mode = str(self.config.algorithm.get("anchor_mode", "mean" if self.config.algorithm.get("enable_mars", True) else "none"))
                if not self.config.algorithm.get("enable_mars", True) and "anchor_mode" not in self.config.algorithm:
                    anchor_mode = "none"
                mono_samples = int(self.config.algorithm.get("mono_samples", 3)) if anchor_mode in ("evidential", "mvc", "mvc_nocal", "mvc_corl") else 1
                is_grounding_task = "grounding" in str(self.config.custom_reward_function.get("path", ""))
                fmt_max_val = 0.75 if is_grounding_task else 0.50

                mono_score = None
                if anchor_mode != "none":
                    with torch.no_grad():
                        from verl.trainer.ppo.evidential_anchor import build_evidential_view_anchor, build_mvc_view_anchor
                        mono_batch = deepcopy(new_batch)
                        mono_gen_batch = mono_batch.pop(
                            batch_keys=["input_ids", "attention_mask", "position_ids"],
                            non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
                        )
                        num_image = int(self.config.data.num_image)
                        total_rep = num_image * mono_samples
                        mono_gen_batch = mono_gen_batch.repeat(repeat_times=total_rep, interleave=True)

                        def _trim_vision_placeholders(_rids, _keep_n: int):
                            _r = list(_rids.tolist() if hasattr(_rids, "tolist") else _rids)
                            _out = []
                            _seen = 0
                            _i = 0
                            _L = len(_r)
                            while _i < _L:
                                if _i + 2 < _L and _r[_i] == 151652 and _r[_i + 1] == 151655 and _r[_i + 2] == 151653:
                                    _seen += 1
                                    if _seen <= _keep_n:
                                        _out.extend([151652, 151655, 151653])
                                    _i += 3
                                else:
                                    _out.append(_r[_i])
                                    _i += 1
                            return _out

                        _orig_rids = new_batch.non_tensor_batch.get("raw_prompt_ids", None)
                        _prompt_texts_cur = [
                            self.tokenizer.decode(
                                (_orig_rids[_pi].tolist() if hasattr(_orig_rids[_pi], "tolist") else _orig_rids[_pi]),
                                skip_special_tokens=True,
                            )
                            if _orig_rids is not None
                            else ""
                            for _pi in range(len(new_batch.batch))
                        ]

                        new_multimodal_data = []
                        new_raw_prompt_ids = []
                        _cur_mono_rids = mono_gen_batch.non_tensor_batch["raw_prompt_ids"]
                        for sub_index, item in enumerate(mono_gen_batch.non_tensor_batch["multi_modal_data"]):
                            p_idx = sub_index // total_rep
                            view_idx = (sub_index // mono_samples) % num_image
                            src_imgs = item["image"]
                            chosen_img = src_imgs[min(view_idx, len(src_imgs) - 1)]
                            if anchor_mode in ("mvc", "mvc_nocal", "mvc_corl"):
                                _pt_low = _prompt_texts_cur[min(p_idx, len(_prompt_texts_cur) - 1)].lower()
                                _is_pair_eq = ("not the same" in _pt_low) or ("two books" in _pt_low and "same" in _pt_low)
                                _k_keep = min(len(src_imgs), 2 if _is_pair_eq else 1)
                                new_multimodal_data.append({"image": [chosen_img] * _k_keep})
                                new_raw_prompt_ids.append(_trim_vision_placeholders(_cur_mono_rids[sub_index], _k_keep))
                            elif str(anchor_mode).startswith(("v4_", "v43_")) and str(self.config.algorithm.get("v4_mono_mask_mode", "neutral_slot")) == "neutral_slot":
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
                                new_raw_prompt_ids.append(_cur_mono_rids[sub_index])
                        mono_gen_batch.non_tensor_batch["multi_modal_data"] = np.array(new_multimodal_data, dtype=object)
                        mono_gen_batch.non_tensor_batch["raw_prompt_ids"] = np.array(new_raw_prompt_ids, dtype=object)
                        del new_multimodal_data, new_raw_prompt_ids

                        if anchor_mode in ("evidential", "mvc", "mvc_nocal", "mvc_corl") and mono_samples > 1:
                            mono_gen_batch.meta_info["do_sample"] = True
                            mono_gen_batch.meta_info["return_seq_logprob"] = True
                            mono_gen_batch.meta_info["sampling_kwargs"] = {
                                "temperature": 0.75,
                                "top_p": 0.92,
                                "top_k": -1,
                                "max_tokens": min(512, int(self.config.data.max_response_length)),
                                "logprobs": 1,
                                "n": 1,
                            }
                        else:
                            mono_gen_batch.meta_info["do_sample"] = False
                            mono_gen_batch.meta_info["return_seq_logprob"] = (anchor_mode in ("asterism", "evidential", "mvc", "mvc_nocal", "mvc_corl"))
                            if anchor_mode in ("asterism", "evidential", "mvc", "mvc_nocal", "mvc_corl"):
                                mono_gen_batch.meta_info["sampling_kwargs"] = {
                                    "temperature": 0,
                                    "top_p": 1.0,
                                    "top_k": -1,
                                    "max_tokens": int(self.config.data.max_response_length),
                                    "logprobs": 1,
                                    "n": 1,
                                }

                        mono_gen_batch_output = self.actor_rollout_wg.generate_sequences(mono_gen_batch)
                        mono_batch = mono_batch.repeat(repeat_times=total_rep, interleave=True)
                        mono_batch = mono_batch.union(mono_gen_batch_output)
                        mono_reward_result = self.reward_fn(mono_batch, return_dict=True)
                        mono_reward_tensor = mono_reward_result["reward_tensor"]
                        mono_score_raw = mono_reward_tensor.sum(dim=-1)
                        assert not torch.isnan(mono_score_raw).any(), "exist nan value."

                        seq_lps = mono_batch.non_tensor_batch.get("seq_mean_logprob", np.full(len(mono_score_raw), -0.25, dtype=np.float32))
                        ans_lps = mono_batch.non_tensor_batch.get("ans_mean_logprob", seq_lps)
                        decoded_mono = self.tokenizer.batch_decode(mono_batch.batch["responses"], skip_special_tokens=True)

                        n_prompts_cur = len(new_batch.batch)
                        for p_i in range(n_prompts_cur):
                            u_id = new_batch.non_tensor_batch["uid"][p_i]
                            base_off = p_i * total_rep
                            if anchor_mode in ("v4_mars_uniform", "v4_solo_mars", "v4_solo_mars_shuffled", "v4_coop_mars", "v4_coop_mars_shuffled", "v43_solo_mars", "v43_solo_mars_shuffled", "v43_coop_mars", "v43_coop_mars_shuffled", "v43_budget_matched_uniform", "v43_mono_reward_gate"):
                                v_scores = mono_score_raw[base_off : base_off + num_image].detach().float().cpu().tolist()
                                if anchor_mode == "v4_mars_uniform":
                                    _init_w = [1.0] * num_image
                                elif anchor_mode == "v43_mono_reward_gate":
                                    from verl.trainer.ppo.coop_mars_anchor import compute_anchor_weights as _caw_free
                                    _init_w = _caw_free([0.0]*num_image, [0.0]*num_image, mode="v43_mono_reward_gate", mono_rewards=v_scores)["weights"]
                                else:
                                    _init_w = None
                                mono_score_dict[u_id] = {
                                    "mode": anchor_mode,
                                    "mono_scores": v_scores,
                                    "weights": _init_w,
                                }
                            elif anchor_mode in ("mean", "max", "asterism"):
                                v_scores = mono_score_raw[base_off : base_off + num_image]
                                v_lps = seq_lps[base_off : base_off + num_image]
                                best_vi = int(torch.argmax(v_scores).item())
                                mono_score_dict[u_id] = {
                                    "mode": anchor_mode,
                                    "scores": v_scores.detach().clone(),
                                    "best_logprob": float(v_lps[best_vi]),
                                }
                            elif anchor_mode in ("mvc", "mvc_nocal", "mvc_corl"):
                                v_tot_scores, v_texts, v_ans_confs = [], [], []
                                for vi in range(num_image):
                                    s_list, t_list, c_list = [], [], []
                                    for mi in range(mono_samples):
                                        g_idx = base_off + vi * mono_samples + mi
                                        s_list.append(float(mono_score_raw[g_idx].item()))
                                        t_list.append(decoded_mono[g_idx])
                                        c_list.append(float(np.exp(np.clip(float(ans_lps[g_idx]), -5.0, 0.0))))
                                    v_tot_scores.append(s_list)
                                    v_texts.append(t_list)
                                    v_ans_confs.append(c_list)
                                mvc_info = build_mvc_view_anchor(
                                    v_tot_scores, v_texts, v_ans_confs,
                                    fmt_max=fmt_max_val,
                                    chance_calibrate=(anchor_mode in ("mvc", "mvc_corl")),
                                    mode_tag=anchor_mode,
                                    prompt_text=_prompt_texts_cur[p_i] if p_i < len(_prompt_texts_cur) else "",
                                )
                                mono_score_dict[u_id] = mvc_info
                                if (
                                    anchor_mode == "mvc_corl"
                                    and self.config.algorithm.get("enable_deadlock_rescue", True)
                                    and mvc_info.get("teacher_view", -1) >= 0
                                    and mvc_info.get("teacher_sample_in_view", -1) >= 0
                                ):
                                    _tg_idx = base_off + mvc_info["teacher_view"] * mono_samples + mvc_info["teacher_sample_in_view"]
                                    _m_rlen = mono_batch.batch["responses"].shape[1]
                                    mono_rescue_dict[u_id] = {
                                        "responses": mono_batch.batch["responses"][_tg_idx].detach().clone(),
                                        "resp_attn_mask": mono_batch.batch["attention_mask"][_tg_idx, -_m_rlen:].detach().clone(),
                                        "token_level_scores": mono_reward_tensor[_tg_idx].detach().clone(),
                                        "score_sum": float(mvc_info["teacher_score"]),
                                    }
                                ema_step_stats["phi_fused"].append(mvc_info["phi_fused"])
                                ema_step_stats["active_views"].append(float(mvc_info["active_views"]))
                                ema_step_stats["compactness"].append(mvc_info["mean_compactness"])
                                ema_step_stats["c_tilde"].append(mvc_info["mean_c_tilde"])
                                _wlog = os.environ.get("MVC_WEIGHT_LOG_PATH", "")
                                if _wlog and self.global_steps <= 12:
                                    try:
                                        import json as _js
                                        with open(_wlog, "a", encoding="utf-8") as _wf:
                                            print(_js.dumps({"step": int(self.global_steps), "phi_fused": round(mvc_info["phi_fused"], 4), "view_records": mvc_info["view_records"]}), file=_wf)
                                    except Exception:
                                        pass
                            elif anchor_mode == "evidential":
                                v_tot_scores, v_texts, v_confs = [], [], []
                                best_sample_score = -1.0
                                best_sample_global_idx = -1
                                for vi in range(num_image):
                                    s_list, t_list, c_list = [], [], []
                                    for mi in range(mono_samples):
                                        g_idx = base_off + vi * mono_samples + mi
                                        sc = float(mono_score_raw[g_idx].item())
                                        lp = float(seq_lps[g_idx])
                                        s_list.append(sc)
                                        t_list.append(decoded_mono[g_idx])
                                        c_list.append(float(np.exp(np.clip(lp, -5.0, 0.0))))
                                        if sc > best_sample_score and "<answer>" in decoded_mono[g_idx] and "</answer>" in decoded_mono[g_idx]:
                                            best_sample_score = sc
                                            best_sample_global_idx = g_idx
                                    v_tot_scores.append(s_list)
                                    v_texts.append(t_list)
                                    v_confs.append(c_list)
                                ev_info = build_evidential_view_anchor(
                                    v_tot_scores, v_texts, v_confs, fmt_max=fmt_max_val
                                )
                                mono_score_dict[u_id] = ev_info
                                ema_step_stats["b_pos"].append(ev_info["b_pos"])
                                ema_step_stats["u_fused"].append(ev_info["u_fused"])
                                ema_step_stats["conflict"].append(ev_info["conflict"])
                                # Cache winning trajectory tensors for Deadlock Rescue if confident
                                if (
                                    self.config.algorithm.get("enable_deadlock_rescue", True)
                                    and ev_info["b_pos"] >= 0.32
                                    and best_sample_score >= (fmt_max_val + 0.75)
                                    and best_sample_global_idx >= 0
                                ):
                                    _m_rlen = mono_batch.batch["responses"].shape[1]
                                    mono_rescue_dict[u_id] = {
                                        "responses": mono_batch.batch["responses"][best_sample_global_idx].detach().clone(),
                                        "resp_attn_mask": mono_batch.batch["attention_mask"][best_sample_global_idx, -_m_rlen:].detach().clone(),
                                        "token_level_scores": mono_reward_tensor[best_sample_global_idx].detach().clone(),
                                        "score_sum": best_sample_score,
                                    }
                        mono_score = mono_score_dict
                        del mono_batch
                
                # pop those keys for generation
                if "multi_modal_data" in new_batch.non_tensor_batch.keys():
                    gen_batch = new_batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data"],
                    )
                else:
                    gen_batch = new_batch.pop(
                        batch_keys=["input_ids", "attention_mask", "position_ids"],
                        non_tensor_batch_keys=["raw_prompt_ids"],
                    )
                gen_batch = gen_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)

                is_last_step = self.global_steps >= self.total_training_steps

                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, "red"):
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with marked_timer("gen_max", timing_raw, "red"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            new_batch = new_batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(new_batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            new_batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    if "uid" not in new_batch.non_tensor_batch:
                        new_batch.non_tensor_batch["uid"] = np.array(
                            [str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object
                        )
                    # repeat to align with repeated responses in rollout
                    new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    new_batch = new_batch.union(gen_batch_output)

                    with marked_timer("reward", timing_raw, "yellow"):
                        # compute scores. Support both model and function-based.
                        # We first compute the scores using reward model. Then, we call reward_fn to combine
                        # the results from reward model and rule-based results.
                        if self.use_rm:
                            # we first compute reward model score
                            reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                            new_batch = new_batch.union(reward_tensor)

                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        try:
                            reward_result = self.reward_fn(new_batch, return_dict=True)
                            reward_tensor = reward_result["reward_tensor"]
                            reward_extra_infos_dict = reward_result.get("reward_extra_info", {})
                        except Exception as e:
                            print(f"Error in reward_fn: {e}")
                            reward_tensor = self.reward_fn(new_batch)
                            reward_extra_infos_dict = {}

                        new_batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            new_batch.non_tensor_batch.update(
                                {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                            )

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            new_batch, kl_metrics = apply_kl_penalty(
                                new_batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(
                                kl_metrics
                            )  # TODO: This will be cleared if we use multiple genenration batches
                        else:
                            new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]
                    
                    if not self.config.algorithm.filter_groups.enable:
                        if anchor_mode == "evidential" and mono_rescue_dict:
                            _grpo_s = new_batch.batch["token_level_scores"].sum(dim=-1).numpy()
                            _uid2vals = defaultdict(list)
                            _uid2last = {}
                            for _ti, (_tu, _mv) in enumerate(zip(new_batch.non_tensor_batch["uid"], _grpo_s)):
                                _uid2vals[_tu].append(_mv)
                                _uid2last[_tu] = _ti
                            for _tu, _mvals in _uid2vals.items():
                                if _tu in mono_rescue_dict and max(_mvals) < (fmt_max_val + 0.5):
                                    _rinfo = mono_rescue_dict[_tu]
                                    _li = _uid2last[_tu]
                                    _plen = new_batch.batch["prompts"].shape[1]
                                    _target_rlen = new_batch.batch["responses"].shape[1]
                                    _mono_rlen = _rinfo["responses"].shape[0]
                                    _pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
                                    _new_resp = torch.full((_target_rlen,), _pad_id, dtype=new_batch.batch["responses"].dtype, device=new_batch.batch["responses"].device)
                                    _new_rmask = torch.zeros((_target_rlen,), dtype=new_batch.batch["attention_mask"].dtype, device=new_batch.batch["attention_mask"].device)
                                    _new_tscore = torch.zeros((_target_rlen,), dtype=new_batch.batch["token_level_scores"].dtype, device=new_batch.batch["token_level_scores"].device)
                                    _copy_len = min(_target_rlen, _mono_rlen)
                                    _new_resp[:_copy_len] = _rinfo["responses"][:_copy_len].to(_new_resp.device)
                                    _new_rmask[:_copy_len] = _rinfo["resp_attn_mask"][:_copy_len].to(_new_rmask.device)
                                    _new_tscore[:_copy_len] = _rinfo["token_level_scores"][:_copy_len].to(_new_tscore.device)
                                    new_batch.batch["responses"][_li] = _new_resp
                                    new_batch.batch["input_ids"][_li, _plen:] = _new_resp
                                    new_batch.batch["attention_mask"][_li, _plen:] = _new_rmask
                                    _pos = new_batch.batch["position_ids"][_li]
                                    _delta = torch.arange(1, _target_rlen + 1, device=_pos.device, dtype=_pos.dtype)
                                    if _pos.ndim == 2:
                                        new_batch.batch["position_ids"][_li, :, _plen:] = _pos[:, _plen - 1 : _plen] + _delta.unsqueeze(0)
                                    else:
                                        new_batch.batch["position_ids"][_li, _plen:] = _pos[_plen - 1] + _delta
                                    new_batch.batch["token_level_scores"][_li] = _new_tscore
                                    new_batch.batch["token_level_rewards"][_li] = _new_tscore
                                    ema_step_stats["rescued"].append(1.0)
                        batch = new_batch
                    else:  # NOTE: When prompts after filtering is less than train batch size,
                        # we skip to the next generation batch
                        metric_name = self.config.algorithm.filter_groups.metric
                        if metric_name == "seq_final_reward":
                            # Turn to numpy for easier filtering
                            new_batch.non_tensor_batch["seq_final_reward"] = (
                                new_batch.batch["token_level_rewards"].sum(dim=-1).numpy()
                            )
                        elif metric_name == "seq_reward":
                            new_batch.non_tensor_batch["seq_reward"] = (
                                new_batch.batch["token_level_scores"].sum(dim=-1).numpy()
                            )

                        # Collect the sequence reward for each trajectory
                        prompt_uid2metric_vals = defaultdict(list)
                        for uid, metric_val in zip(
                            new_batch.non_tensor_batch["uid"], new_batch.non_tensor_batch[metric_name], strict=True
                        ):
                            prompt_uid2metric_vals[uid].append(metric_val)

                        # Evidential Deadlock Rescue: if all G multi-source rollouts failed due to noisy-view
                        # interference while a high-certainty mono view solved it, inject 1 anchor trajectory!
                        if anchor_mode == "evidential" and mono_rescue_dict:
                            uid_to_last_idx = {}
                            for _ti, _tu in enumerate(new_batch.non_tensor_batch["uid"]):
                                uid_to_last_idx[_tu] = _ti
                            for _tu, _mvals in prompt_uid2metric_vals.items():
                                if _tu in mono_rescue_dict and max(_mvals) < (fmt_max_val + 0.5):
                                    _rinfo = mono_rescue_dict[_tu]
                                    _li = uid_to_last_idx[_tu]
                                    # Splice winning mono response onto ORIGINAL multi-source prompt so multi_modal_inputs match 100%!
                                    _plen = new_batch.batch["prompts"].shape[1]
                                    _target_rlen = new_batch.batch["responses"].shape[1]
                                    _mono_rlen = _rinfo["responses"].shape[0]
                                    _pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
                                    _new_resp = torch.full((_target_rlen,), _pad_id, dtype=new_batch.batch["responses"].dtype, device=new_batch.batch["responses"].device)
                                    _new_rmask = torch.zeros((_target_rlen,), dtype=new_batch.batch["attention_mask"].dtype, device=new_batch.batch["attention_mask"].device)
                                    _new_tscore = torch.zeros((_target_rlen,), dtype=new_batch.batch["token_level_scores"].dtype, device=new_batch.batch["token_level_scores"].device)
                                    _copy_len = min(_target_rlen, _mono_rlen)
                                    _new_resp[:_copy_len] = _rinfo["responses"][:_copy_len].to(_new_resp.device)
                                    _new_rmask[:_copy_len] = _rinfo["resp_attn_mask"][:_copy_len].to(_new_rmask.device)
                                    _new_tscore[:_copy_len] = _rinfo["token_level_scores"][:_copy_len].to(_new_tscore.device)
                                    new_batch.batch["responses"][_li] = _new_resp
                                    new_batch.batch["input_ids"][_li, _plen:] = _new_resp
                                    new_batch.batch["attention_mask"][_li, _plen:] = _new_rmask
                                    _pos = new_batch.batch["position_ids"][_li]
                                    _delta = torch.arange(1, _target_rlen + 1, device=_pos.device, dtype=_pos.dtype)
                                    if _pos.ndim == 2:
                                        new_batch.batch["position_ids"][_li, :, _plen:] = _pos[:, _plen - 1 : _plen] + _delta.unsqueeze(0)
                                    else:
                                        new_batch.batch["position_ids"][_li, _plen:] = _pos[_plen - 1] + _delta
                                    new_batch.batch["token_level_scores"][_li] = _new_tscore
                                    new_batch.batch["token_level_rewards"][_li] = _new_tscore
                                    new_batch.non_tensor_batch[metric_name][_li] = _rinfo["score_sum"]
                                    prompt_uid2metric_vals[_tu][-1] = _rinfo["score_sum"]
                                    ema_step_stats["rescued"].append(1.0)

                        prompt_uid2metric_std = {}
                        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                            prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                        if anchor_mode in ("v4_mars_uniform", "v4_solo_mars", "v4_solo_mars_shuffled", "v4_coop_mars", "v4_coop_mars_shuffled", "v43_solo_mars", "v43_solo_mars_shuffled", "v43_coop_mars", "v43_coop_mars_shuffled", "v43_budget_matched_uniform", "v43_mono_reward_gate"):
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
                        elif anchor_mode in ("none", "mvc", "mvc_nocal", "mvc_corl"):
                            # Strictly filter out 0/8 all-wrong & 8/8 all-right zero-variance groups (identical to Vanilla & PAPO)
                            # so batches never suffer all-negative unlearning drift (pg_loss = +0.42 -> ~0.00).
                            kept_prompt_uids = [
                                uid for uid, std in prompt_uid2metric_std.items()
                                if std > 1e-6 or len(prompt_uid2metric_vals[uid]) == 1
                            ]
                            if not kept_prompt_uids:
                                kept_prompt_uids = list(prompt_uid2metric_std.keys())[:1]
                        else:
                            kept_prompt_uids = [
                                uid for uid, std in prompt_uid2metric_std.items()
                                if std > 1e-6 or len(prompt_uid2metric_vals[uid]) == 1 or uid in mono_score_dict
                            ]
                        num_prompt_in_batch += len(kept_prompt_uids)
                        
                        kept_traj_idxs = []
                        for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                            if traj_from_prompt_uid in kept_prompt_uids:
                                kept_traj_idxs.append(idx)

                        new_batch = new_batch[kept_traj_idxs]
                        batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                        prompt_bsz = self.config.data.train_batch_size
                        if num_prompt_in_batch < prompt_bsz:
                            print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                            max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                            if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                print(f"{num_gen_batches=}. Keep generating...")
                                progress_bar.update(1)
                                continue
                            else:
                                traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                                print(f"[WARN] {num_gen_batches=} >= {max_num_gen_batches=}; tiling {len(batch)} -> {traj_bsz} to proceed safely.")
                                while len(batch) < traj_bsz:
                                    need = traj_bsz - len(batch)
                                    batch = DataProto.concat([batch, batch[:need]])
                                batch = batch[:traj_bsz]
                        else:
                            # Align the batch
                            traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                            batch = batch[:traj_bsz]

                    # === Updating ===

                    batch.batch["response_mask"] = compute_response_mask(batch)

                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    # TODO: Decouple the DP balancing and mini-batching.
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    # recompute old_log_probs
                    with marked_timer("old_log_prob", timing_raw, "blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer("ref", timing_raw, "olive"):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, "cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    if anchor_mode in ("v4_mars_uniform", "v4_solo_mars", "v4_solo_mars_shuffled", "v4_coop_mars", "v4_coop_mars_shuffled", "v43_solo_mars", "v43_solo_mars_shuffled", "v43_coop_mars", "v43_coop_mars_shuffled", "v43_budget_matched_uniform", "v43_mono_reward_gate"):
                        if not isinstance(mono_score, dict):
                            raise RuntimeError(f"[v43] Expected dict mono_score for mode={anchor_mode}, got {type(mono_score)}")
                        _seen_u = {}
                        _uniq_idxs, _uniq_uids = [], []
                        for _bi, _bu in enumerate(batch.non_tensor_batch["uid"]):
                            if _bu not in _seen_u:
                                _seen_u[_bu] = True
                                _uniq_idxs.append(_bi)
                                _uniq_uids.append(_bu)
                            if _bu not in mono_score:
                                raise RuntimeError(f"[v43] Kept batch UID {_bu!r} missing from mono_score_dict!")

                        if anchor_mode in ("v4_solo_mars", "v4_solo_mars_shuffled", "v4_coop_mars", "v4_coop_mars_shuffled", "v43_solo_mars", "v43_solo_mars_shuffled", "v43_coop_mars", "v43_coop_mars_shuffled", "v43_budget_matched_uniform"):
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
                        _u2r = {}
                        for _ri, _ru in enumerate(batch.non_tensor_batch["uid"]):
                            _u2r.setdefault(_ru, []).append(_raw_s_all[_ri])
                        for _uid in _uniq_uids:
                            if mono_score[_uid].get("weights") is None:
                                raise RuntimeError(f"[v43] Weights still None after subset scoring for UID={_uid!r}")
                            _dres = _cwma_diag(_u2r[_uid], mono_score[_uid]["mono_scores"], mono_score[_uid]["weights"])
                            ema_step_stats.setdefault("v4_w_changed_adv_same", []).append(
                                1.0 if _dres["weight_changed_but_adv_unchanged"] else 0.0
                            )

                    with marked_timer("adv", timing_raw, "brown"):
                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)

                        if isinstance(mono_score, dict) and "old_log_probs" in batch.batch:
                            _rmask = batch.batch["response_mask"].float()
                            mono_score["_multi_seq_lp"] = (
                                (batch.batch["old_log_probs"].float() * _rmask).sum(dim=-1) / _rmask.sum(dim=-1).clamp(min=1.0)
                            ).detach()
                            if anchor_mode == "mvc_corl":
                                mono_score["_multi_decoded"] = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                        batch = compute_advantage(
                            batch,
                            mono_score,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                        )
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


                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, "pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # Attach IMVC-BiCo (Bidirectional Push V- / Pull Clean) & Ablation masks before actor update
                    _mvc_c_mode = "" if str(anchor_mode).startswith(("v4_", "v43_")) else os.environ.get("MVC_CONTRAST_MODE", "").strip()
                    if _mvc_c_mode and (_mvc_c_mode in ("blacken_all", "random_one") or anchor_mode in ("mvc", "mvc_nocal", "mvc_corl")):
                        _bsz_c = batch.batch["responses"].shape[0]
                        _c_mask = torch.zeros((_bsz_c,), dtype=torch.float32, device=batch.batch["responses"].device)
                        _p_mask = torch.zeros((_bsz_c,), dtype=torch.float32, device=batch.batch["responses"].device)
                        _w_keep = []
                        _cl_keep = []
                        _n_img_c = int(self.config.data.num_image)
                        for _ci in range(_bsz_c):
                            _cuid = batch.non_tensor_batch["uid"][_ci]
                            _cinfo = mono_score_dict.get(_cuid, {})
                            _c_rew = float(batch.batch["token_level_rewards"][_ci].sum().item())
                            _c_ok = _c_rew >= (fmt_max_val + 0.5)
                            _vp = _cinfo.get("v_plus_mask", [])
                            _vm = _cinfo.get("v_minus_mask", [])
                            _c_act_prompt = bool(_cinfo.get("contrast_active", False)) and (len(_vp) == _n_img_c) and (len(_vm) == _n_img_c)

                            _act_push = False
                            _act_pull = False
                            _kp_w = [1] * _n_img_c
                            _kp_cl = [1] * _n_img_c

                            if _mvc_c_mode == "imvc_bidir":
                                if _c_ok:
                                    _act_push = True
                                    _kp_w = ([0 if x else 1 for x in _vp] if _c_act_prompt else [0] * _n_img_c)
                                _cand_cl = [0 if x else 1 for x in _vm] if len(_vm) == _n_img_c else [1] * _n_img_c
                                if _c_act_prompt and _c_ok and (0 < sum(_cand_cl) < _n_img_c):
                                    _act_pull = True
                                    _kp_cl = _cand_cl
                            elif _mvc_c_mode == "imvc_waste":
                                if _c_ok:
                                    _act_push = True
                                    _kp_w = ([0 if x else 1 for x in _vp] if _c_act_prompt else [0] * _n_img_c)
                            elif _mvc_c_mode == "blacken_all":
                                _act_push = _c_ok
                                _kp_w = [0] * _n_img_c
                            elif _mvc_c_mode == "random_one":
                                _act_push = _c_ok
                                _kp_w = [1] * _n_img_c
                                _kp_w[abs(hash(str(_cuid))) % _n_img_c] = 0

                            _c_mask[_ci] = 1.0 if _act_push else 0.0
                            _p_mask[_ci] = 1.0 if _act_pull else 0.0
                            _w_keep.append(_kp_w)
                            _cl_keep.append(_kp_cl)

                        # Protect XML formatting tokens (<think>, </think>, <answer>, </answer>) from contrastive KL
                        _tok_m = batch.batch["response_mask"].float().clone()
                        if not hasattr(self, "_xml_tag_token_ids"):
                            _tag_ids = set()
                            for _ts in ["<think>", "</think>", "<answer>", "</answer>", "<", ">", "</", "think", "answer"]:
                                for _tid in self.tokenizer.encode(_ts, add_special_tokens=False):
                                    _tag_ids.add(int(_tid))
                            self._xml_tag_token_ids = torch.tensor(sorted(_tag_ids), dtype=batch.batch["responses"].dtype)
                        _is_tag = torch.isin(batch.batch["responses"], self._xml_tag_token_ids.to(batch.batch["responses"].device))
                        _tok_m = _tok_m * (~_is_tag).float()

                        batch.batch["mvc_contrast_mask"] = _c_mask
                        batch.batch["mvc_pull_mask"] = _p_mask
                        batch.batch["mvc_contrast_tok_mask"] = _tok_m
                        batch.non_tensor_batch["mvc_waste_keep"] = np.array(_w_keep, dtype=object)
                        batch.non_tensor_batch["mvc_clean_keep"] = np.array(_cl_keep, dtype=object)
                        batch.meta_info["mvc_contrast_mode"] = _mvc_c_mode
                        batch.meta_info["mvc_contrast_gamma"] = float(os.environ.get("MVC_CONTRAST_GAMMA", "0.03"))
                        batch.meta_info["mvc_pull_gamma"] = float(os.environ.get("MVC_PULL_GAMMA", "0.01"))
                        batch.meta_info["mvc_double_ent_eta"] = float(os.environ.get("MVC_DOUBLE_ENT_ETA", "0.003"))
                        batch.meta_info["mvc_contrast_clip"] = float(os.environ.get("MVC_CONTRAST_CLIP", "1.2"))

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with marked_timer("update_actor", timing_raw, "red"):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # validate
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                    ):
                        with marked_timer("testing", timing_raw, "green"):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with marked_timer("save_checkpoint", timing_raw, "green"):
                            self._save_checkpoint()

                with marked_timer("stop_profile", timing_raw):
                    if do_profile:
                        self.actor_rollout_wg.stop_profile()
                        if self.use_reference_policy:
                            self.ref_policy_wg.stop_profile()
                        if self.use_critic:
                            self.critic_wg.stop_profile()
                        if self.use_rm:
                            self.rm_wg.stop_profile()

                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                timing_raw = defaultdict(float)  # clear timing

                metrics["train/num_gen_batches"] = num_gen_batches
                if ema_step_stats:
                    for _ek, _ev in ema_step_stats.items():
                        metrics[f"ema/{_ek}_mean"] = float(np.mean(_ev)) if _ek != "rescued" else float(np.sum(_ev))
                batch = None
                mono_score_dict = {}
                mono_rescue_dict = {}
                ema_step_stats = defaultdict(list)
                num_prompt_in_batch = 0
                num_gen_batches = 0

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1
        # check if last step checkpint exists
        checkpoint_dir = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
        if not os.path.exists(checkpoint_dir):
            # save last step checkpoint
            timing_raw = defaultdict(float)
            with marked_timer("save_checkpoint", timing_raw, "green"):
                self._save_checkpoint()
            metrics = {f"timing/{k}": v for k, v in timing_raw.items()}
            logger.log(data=metrics, step=self.global_steps)
        # SAVE_FINAL_STEP_FALLBACK
        if self.config.trainer.save_freq > 0:
            checkpoint_dir = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
            if not os.path.exists(checkpoint_dir):
                self._save_checkpoint()
