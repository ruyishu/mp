# Copyright 2026 Coop-MARS (v4.1 — Post-Audit Hardened) Authors.
"""
Unified Fixed-Resolution, Fixed-RoPE-Slot Direct Option/Answer Probability Scorer for Qwen2.5-VL.

Post-Audit Hardened Guarantees:
  1. IDENTICAL prompt template, candidate scoring, and normalized-zero patch masking (`zero_masked_pixel_values`)
     between standalone HF (`HFSubsetProbScorer`) and `verl` FSDP (`build_verl_subset_scoring_proto`),
     eliminating any semantic drift between Phase-1 probe and Phase-2 RL training.
  2. HARD ERROR (`ValueError`) in `zero_masked_pixel_values` if `pixel_values` / `image_grid_thw` are missing
     or if actual view count / patch count disagrees with `num_views` (ZERO silent pass-through!).
  3. Chunked subset batch construction (`iter_verl_subset_scoring_chunks`) to bound peak worker VRAM and
     avoid cloning 640 vision tensors simultaneously.
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterator

import numpy as np
import torch
from PIL import Image


MEAN_GRAY_RGB = (123, 117, 104)  # Qwen2VLImageProcessor CLIP mean * 255 -> ~0.0 normalized


def parse_mcq_choices_and_gt(prompt_text: str, gt_raw: str) -> tuple[list[str], str, str]:
    """Detect question type and extract candidate choice strings & canonical ground truth."""
    m_ans = re.search(r"<answer>\s*(.*?)\s*</answer>", str(gt_raw), flags=re.IGNORECASE | re.DOTALL)
    gt_clean = (m_ans.group(1) if m_ans else str(gt_raw)).strip()

    m_list = re.search(r"Choice\s*list\s*:\s*\[(.*?)\]", prompt_text, flags=re.IGNORECASE | re.DOTALL)
    scope = m_list.group(1) if m_list else prompt_text
    found_letters = [
        let.upper()
        for let in re.findall(r"(?:^|[\[\s,;])([A-Fa-f])\s*[\.\)\:]\s*[^,\]\n]+", scope)
    ]
    uniq_letters: list[str] = []
    for let in found_letters:
        if let not in uniq_letters:
            uniq_letters.append(let)

    m_gt_let = re.match(r"^[\(\[]?([A-Fa-f])(?:[\)\]\.\:\s]|$)", gt_clean)
    if len(uniq_letters) >= 2 and m_gt_let and m_gt_let.group(1).upper() in uniq_letters:
        return uniq_letters, m_gt_let.group(1).upper(), "mcq"

    gt_low = gt_clean.lower().rstrip(".! ")
    if gt_low in ("yes", "no"):
        return ["Yes", "No"], ("Yes" if gt_low == "yes" else "No"), "yesno"

    return [gt_clean], gt_clean, "open"


def get_required_subset_masks(num_views: int, mode: str) -> list[int]:
    """Return sorted unique integer bitmasks required for a given scoring mode."""
    V = int(num_views)
    assert V >= 1, f"num_views must be >= 1, got {V}"
    full = (1 << V) - 1
    m = mode.strip().lower()
    if m in ("all", "exact", "exact_16", "v4_exact_shapley_mars"):
        return list(range(1 << V))
    if m in ("solo_only", "solo_mars", "v4_solo_mars", "solo_mars_shuffled", "v4_solo_mars_shuffled"):
        return sorted({0} | {1 << i for i in range(V)})
    if m in ("solo_and_removal", "coop_mars", "v4_coop_mars", "v4_coop_mars_shuffled", "coop_mars_shuffled"):
        masks = {0, full}
        for i in range(V):
            masks.add(1 << i)
            masks.add(full ^ (1 << i))
        return sorted(masks)
    raise ValueError(f"Unknown subset mask mode: {mode!r}")


def make_neutral_canvas(pil_img: Image.Image, blank_mode: str = "mean_gray") -> Image.Image:
    """Create an identically-sized neutral placeholder image preserving exact (W, H) & image_grid_thw."""
    rgb = MEAN_GRAY_RGB if blank_mode == "mean_gray" else (0, 0, 0)
    return Image.new("RGB", pil_img.size, rgb)


def zero_masked_pixel_values(
    mmi: dict[str, Any],
    keep_mask: int,
    num_views: int,
    sample_id: Any = "unknown",
) -> dict[str, Any]:
    """
    Zero out ViT patches belonging to views v where (keep_mask & (1 << v)) == 0,
    preserving exact `image_grid_thw` and RoPE positions.

    HARD FAIL (`ValueError`) on missing keys, mismatched view count, or mismatched patch sum!
    """
    if not isinstance(mmi, dict) or "pixel_values" not in mmi or "image_grid_thw" not in mmi:
        raise ValueError(
            f"[sample_id={sample_id}] Missing 'pixel_values' or 'image_grid_thw' in multi_modal_inputs: "
            f"keys={list(mmi.keys()) if isinstance(mmi, dict) else type(mmi)}"
        )
    thw = mmi["image_grid_thw"]
    pv = mmi["pixel_values"]
    cnts = (thw[:, 0] * thw[:, 1] * thw[:, 2]).tolist()
    if len(cnts) != int(num_views):
        raise ValueError(
            f"[sample_id={sample_id}] View count mismatch in zero_masked_pixel_values: "
            f"expected num_views={num_views}, got image_grid_thw rows={len(cnts)} (thw={thw.tolist()})"
        )
    expected_patches = int(sum(int(c) for c in cnts))
    actual_patches = int(pv.shape[0])
    if expected_patches != actual_patches:
        raise ValueError(
            f"[sample_id={sample_id}] Patch count mismatch in zero_masked_pixel_values: "
            f"sum(thw)={expected_patches} != pixel_values.shape[0]={actual_patches}"
        )

    cp = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in mmi.items()}
    pv_new = cp["pixel_values"]
    off = 0
    for vi, c in enumerate(cnts):
        c_int = int(c)
        if not (int(keep_mask) & (1 << vi)):
            pv_new[off : off + c_int] = 0.0
        off += c_int
    return cp


def build_unified_chat_prompt(processor: Any, prompt_text: str, num_images: int) -> str:
    """
    Unified chat prompt builder matching `verl/utils/dataset/rl_dataset.py` verbatim:
    keeps exact original prompt text (splitting `<image>` tags if present, or prepending `num_images`
    image blocks if `<image>` tags were omitted), and applies `apply_chat_template(..., add_generation_prompt=True)`.
    """
    if "<image>" in prompt_text:
        segments = [seg for seg in re.split(r"(<image>)", prompt_text) if seg != ""]
        content: list[dict[str, str]] = []
        img_cnt = 0
        for seg in segments:
            if seg == "<image>":
                content.append({"type": "image"})
                img_cnt += 1
            else:
                content.append({"type": "text", "text": seg})
        if img_cnt != num_images:
            raise ValueError(f"Prompt <image> count ({img_cnt}) != num_images ({num_images})")
    else:
        content = [{"type": "image"} for _ in range(num_images)] + [{"type": "text", "text": prompt_text}]

    return processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )


class HFSubsetProbScorer:
    """
    Standalone HuggingFace Qwen2.5-VL subset probability scorer with 100% unified semantics
    matching `verl` FSDP subset scoring (`chat_prompt + "<answer>" + cand` + `zero_masked_pixel_values`).
    """

    def __init__(
        self,
        model: Any,
        processor: Any,
        device: str | torch.device = "cuda:0",
        batch_size: int = 4,
    ) -> None:
        self.model = model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.device = torch.device(device)
        self.batch_size = max(1, int(batch_size))

    @torch.no_grad()
    def score_subsets(
        self,
        pil_images: list[Image.Image],
        prompt_text: str,
        gt_raw: str,
        subset_masks: list[int],
        sample_id: Any = "probe_item",
    ) -> dict[str, Any]:
        V = len(pil_images)
        candidates, gt_canon, q_type = parse_mcq_choices_and_gt(prompt_text, gt_raw)
        base_chat = build_unified_chat_prompt(self.processor, prompt_text, V)
        prefix_str = base_chat + "<answer>"

        # Tokenize full multi-image base ONCE so pixel_values & image_grid_thw match verl 100%!
        base_mm = self.processor(text=[prefix_str], images=[pil_images], return_tensors="pt")
        base_mmi = {
            "pixel_values": base_mm["pixel_values"],
            "image_grid_thw": base_mm["image_grid_thw"],
        }

        cand_id_lists = [self.tokenizer.encode(c, add_special_tokens=False) for c in candidates]
        is_single_tok = all(len(cids) == 1 for cids in cand_id_lists) and len(candidates) >= 2

        utilities: dict[int, float] = {}
        cand_probs: dict[int, dict[str, float]] = {}
        cand_logits: dict[int, dict[str, float]] = {}

        if is_single_tok:
            # Exact single-forward path: identical to log-prob at `<answer>` + candidate token!
            base_in_ids = base_mm["input_ids"].to(self.device)
            base_attn = base_mm["attention_mask"].to(self.device)
            tid_tensor = torch.tensor([cids[0] for cids in cand_id_lists], dtype=torch.long, device=self.device)

            for st in range(0, len(subset_masks), self.batch_size):
                chunk_masks = subset_masks[st : st + self.batch_size]
                B = len(chunk_masks)
                masked_mmis = [zero_masked_pixel_values(base_mmi, m, V, sample_id=sample_id) for m in chunk_masks]
                pv_cat = torch.cat([m["pixel_values"] for m in masked_mmis], dim=0).to(self.device)
                thw_cat = torch.cat([m["image_grid_thw"] for m in masked_mmis], dim=0).to(self.device)

                out = self.model(
                    input_ids=base_in_ids.expand(B, -1),
                    attention_mask=base_attn.expand(B, -1),
                    pixel_values=pv_cat,
                    image_grid_thw=thw_cat,
                    use_cache=False,
                )
                for bi, mask in enumerate(chunk_masks):
                    log_p_vocab = torch.log_softmax(out.logits[bi, -1].float(), dim=-1)
                    cand_lps = log_p_vocab[tid_tensor]
                    probs = torch.softmax(cand_lps, dim=-1).cpu().tolist()
                    lps_list = cand_lps.cpu().tolist()
                    p_map = {c: float(p) for c, p in zip(candidates, probs)}
                    z_map = {c: float(zv) for c, zv in zip(candidates, lps_list)}
                    cand_probs[int(mask)] = p_map
                    cand_logits[int(mask)] = z_map
                    utilities[int(mask)] = float(p_map[gt_canon])
                del out, pv_cat, thw_cat
        else:
            # Multi-token MCQ or open-ended VQA: score ALL candidates via sequence mean log-prob (matching verl!)
            pairs = [(m, c, cids) for m in subset_masks for c, cids in zip(candidates, cand_id_lists)]
            raw_lp_map: dict[int, dict[str, float]] = {int(m): {} for m in subset_masks}
            pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
            L_p = base_mm["input_ids"].shape[1]

            for st in range(0, len(pairs), self.batch_size):
                chunk = pairs[st : st + self.batch_size]
                B = len(chunk)
                max_c = max(len(x[2]) for x in chunk)
                in_ids = torch.full((B, L_p + max_c), pad_id, dtype=base_mm["input_ids"].dtype, device=self.device)
                attn = torch.zeros((B, L_p + max_c), dtype=base_mm["attention_mask"].dtype, device=self.device)
                masked_mmis = []
                for bi, (m, _, cids) in enumerate(chunk):
                    in_ids[bi, :L_p] = base_mm["input_ids"][0]
                    in_ids[bi, L_p : L_p + len(cids)] = torch.tensor(cids, dtype=in_ids.dtype)
                    attn[bi, :L_p] = base_mm["attention_mask"][0]
                    attn[bi, L_p : L_p + len(cids)] = 1
                    masked_mmis.append(zero_masked_pixel_values(base_mmi, m, V, sample_id=sample_id))
                pv_cat = torch.cat([x["pixel_values"] for x in masked_mmis], dim=0).to(self.device)
                thw_cat = torch.cat([x["image_grid_thw"] for x in masked_mmis], dim=0).to(self.device)
                out = self.model(input_ids=in_ids, attention_mask=attn, pixel_values=pv_cat, image_grid_thw=thw_cat, use_cache=False)
                for bi, (m, c, cids) in enumerate(chunk):
                    lps = []
                    for off_k, tid in enumerate(cids):
                        pos = L_p + off_k
                        lp_v = torch.log_softmax(out.logits[bi, pos - 1].float(), dim=-1)[int(tid)].item()
                        lps.append(float(lp_v))
                    raw_lp_map[int(m)][c] = float(sum(lps) / max(1, len(lps)))
                del out, pv_cat, thw_cat

            for m in subset_masks:
                mi = int(m)
                cmap = raw_lp_map[mi]
                cand_logits[mi] = dict(cmap)
                if len(cmap) >= 2:
                    cs = list(cmap.keys())
                    arr = np.array([cmap[c] for c in cs], dtype=np.float64)
                    arr = arr - np.max(arr)
                    ps = np.exp(arr) / np.sum(np.exp(arr))
                    p_dict = {c: float(p) for c, p in zip(cs, ps)}
                    cand_probs[mi] = p_dict
                    utilities[mi] = float(p_dict[gt_canon])
                else:
                    u_v = float(math.exp(max(-20.0, min(0.0, cmap[gt_canon]))))
                    cand_probs[mi] = {gt_canon: u_v}
                    utilities[mi] = u_v

        return {
            "q_type": q_type,
            "candidates": candidates,
            "gt": gt_canon,
            "utilities": utilities,
            "candidate_probs": cand_probs,
            "candidate_logits": cand_logits,
        }


def build_verl_subset_scoring_proto(
    prompt_batch: Any,
    tokenizer: Any,
    num_views: int,
    subset_mode: str,
    dp_world_size: int = 1,
) -> tuple[Any, list[dict[str, Any]]]:
    """Construct a compact DataProto for `actor_rollout_wg.compute_log_prob`."""
    from tensordict import TensorDict
    from verl import DataProto

    req_masks = get_required_subset_masks(num_views, subset_mode)
    prefix_ids = tokenizer.encode("<answer>", add_special_tokens=False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    n_prompts = len(prompt_batch.batch)
    orig_input_ids = prompt_batch.batch["input_ids"]
    orig_attn_mask = prompt_batch.batch["attention_mask"]
    orig_pos_ids = prompt_batch.batch["position_ids"]
    orig_mmi = prompt_batch.non_tensor_batch["multi_modal_inputs"]
    orig_rm = prompt_batch.non_tensor_batch["reward_model"]
    orig_uids = prompt_batch.non_tensor_batch.get("uid", [f"p_{i}" for i in range(n_prompts)])
    orig_raw_ids = prompt_batch.non_tensor_batch.get("raw_prompt_ids", None)

    specs: list[dict[str, Any]] = []
    max_rlen = 1
    for pi in range(n_prompts):
        if orig_raw_ids is not None:
            r_raw = orig_raw_ids[pi].tolist() if hasattr(orig_raw_ids[pi], "tolist") else list(orig_raw_ids[pi])
            p_txt = tokenizer.decode(r_raw, skip_special_tokens=True)
        else:
            nz = orig_attn_mask[pi].bool()
            p_txt = tokenizer.decode(orig_input_ids[pi][nz].tolist(), skip_special_tokens=True)
        gt_raw = orig_rm[pi]["ground_truth"]
        cands, gt_canon, q_type = parse_mcq_choices_and_gt(p_txt, gt_raw)
        for mask in req_masks:
            for cand in cands:
                c_ids = tokenizer.encode(cand, add_special_tokens=False)
                if not c_ids:
                    c_ids = [pad_id]
                resp_ids = prefix_ids + c_ids
                max_rlen = max(max_rlen, len(resp_ids))
                specs.append({
                    "prompt_idx": pi,
                    "uid": orig_uids[pi],
                    "mask": int(mask),
                    "cand": cand,
                    "gt": gt_canon,
                    "q_type": q_type,
                    "resp_ids": resp_ids,
                    "ans_start": len(prefix_ids),
                    "ans_len": len(c_ids),
                })

    n_real = len(specs)
    pad_rows = (dp_world_size - (n_real % dp_world_size)) % dp_world_size
    padded_specs = specs + [specs[-1]] * pad_rows
    total_rows = len(padded_specs)

    L_p = orig_input_ids.shape[1]
    out_input_ids = torch.full((total_rows, L_p + max_rlen), pad_id, dtype=orig_input_ids.dtype)
    out_attn = torch.zeros((total_rows, L_p + max_rlen), dtype=orig_attn_mask.dtype)
    out_resp = torch.full((total_rows, max_rlen), pad_id, dtype=orig_input_ids.dtype)
    if orig_pos_ids.ndim == 3:
        out_pos = torch.zeros((total_rows, orig_pos_ids.shape[1], L_p + max_rlen), dtype=orig_pos_ids.dtype)
    else:
        out_pos = torch.zeros((total_rows, L_p + max_rlen), dtype=orig_pos_ids.dtype)
    delta_pos = torch.arange(1, max_rlen + 1, dtype=orig_pos_ids.dtype)

    # Cache masked `multi_modal_inputs` per (prompt_idx, mask) so candidates share the exact tensor dict
    masked_cache: dict[tuple[int, int], dict[str, Any]] = {}
    out_mmi = []
    for row_i, sp in enumerate(padded_specs):
        pi = sp["prompt_idx"]
        mk = sp["mask"]
        rids = sp["resp_ids"]
        rlen = len(rids)
        out_input_ids[row_i, :L_p] = orig_input_ids[pi]
        out_input_ids[row_i, L_p : L_p + rlen] = torch.tensor(rids, dtype=orig_input_ids.dtype)
        out_resp[row_i, :rlen] = torch.tensor(rids, dtype=orig_input_ids.dtype)
        out_attn[row_i, :L_p] = orig_attn_mask[pi]
        out_attn[row_i, L_p : L_p + rlen] = 1
        if orig_pos_ids.ndim == 3:
            out_pos[row_i, :, :L_p] = orig_pos_ids[pi]
            out_pos[row_i, :, L_p:] = orig_pos_ids[pi, :, -1:] + delta_pos.unsqueeze(0)
        else:
            out_pos[row_i, :L_p] = orig_pos_ids[pi]
            out_pos[row_i, L_p:] = orig_pos_ids[pi, -1] + delta_pos
        ck = (pi, mk)
        if ck not in masked_cache:
            masked_cache[ck] = zero_masked_pixel_values(orig_mmi[pi], mk, num_views, sample_id=sp["uid"])
        out_mmi.append(masked_cache[ck])

    td = TensorDict(
        {
            "input_ids": out_input_ids,
            "attention_mask": out_attn,
            "position_ids": out_pos,
            "responses": out_resp,
        },
        batch_size=total_rows,
    )
    proto = DataProto(
        batch=td,
        non_tensor_batch={"multi_modal_inputs": np.array(out_mmi, dtype=object)},
    )
    return proto, specs


def score_verl_subsets_chunked(
    actor_rollout_wg: Any,
    prompt_batch: Any,
    tokenizer: Any,
    num_views: int,
    subset_mode: str,
    dp_world_size: int = 1,
    chunk_prompts: int = 4,
) -> list[dict[int, float]]:
    """
    Score required subsets in small prompt chunks (`chunk_prompts=4`) so peak worker VRAM and
    host tensor memory stay small even at V=4..6.
    """
    n_total = len(prompt_batch.batch)
    all_utils: list[dict[int, float]] = []
    for st in range(0, n_total, max(1, chunk_prompts)):
        ed = min(n_total, st + max(1, chunk_prompts))
        sub_b = prompt_batch[list(range(st, ed))]
        proto, specs = build_verl_subset_scoring_proto(
            prompt_batch=sub_b,
            tokenizer=tokenizer,
            num_views=num_views,
            subset_mode=subset_mode,
            dp_world_size=dp_world_size,
        )
        lp_out = actor_rollout_wg.compute_log_prob(proto)
        chunk_res = parse_verl_subset_logprobs(lp_out, specs, ed - st)
        all_utils.extend(chunk_res)
        del proto, lp_out
    return all_utils


def parse_verl_subset_logprobs(
    log_prob_output: Any,
    specs: list[dict[str, Any]],
    num_prompts: int,
) -> list[dict[int, float]]:
    """Convert `actor_rollout_wg.compute_log_prob` output into per-prompt `{mask: u(S)}`."""
    old_lps = log_prob_output.batch["old_log_probs"].detach().float().cpu()
    grouped: list[dict[int, dict[str, tuple[float, str, str]]]] = [{} for _ in range(num_prompts)]

    for row_i, sp in enumerate(specs):
        pi = sp["prompt_idx"]
        mask = sp["mask"]
        st = sp["ans_start"]
        ln = sp["ans_len"]
        lp_val = float(old_lps[row_i, st : st + ln].mean().item())
        grouped[pi].setdefault(mask, {})[sp["cand"]] = (lp_val, sp["gt"], sp["q_type"])

    results: list[dict[int, float]] = []
    for pi in range(num_prompts):
        u_map: dict[int, float] = {}
        for mask, cmap in grouped[pi].items():
            any_entry = next(iter(cmap.values()))
            gt_canon, q_type = any_entry[1], any_entry[2]
            if len(cmap) >= 2:
                cands = list(cmap.keys())
                lps = np.array([cmap[c][0] for c in cands], dtype=np.float64)
                lps = lps - np.max(lps)
                probs = np.exp(lps) / np.sum(np.exp(lps))
                p_dict = {c: float(p) for c, p in zip(cands, probs)}
                u_map[mask] = float(p_dict[gt_canon])
            else:
                lp_gt = cmap[gt_canon][0]
                u_map[mask] = float(math.exp(max(-20.0, min(0.0, lp_gt))))
        results.append(u_map)
    return results
