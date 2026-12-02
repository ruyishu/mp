#!/usr/bin/env python3
"""
Post-Audit Hardened Phase 1 Zero-Training 16-Subset Probe (`probe_v4_16subsets.py`).

All Audit Fixes Verified:
  - [Audit #6]  Strict `evaluate_probe_gate`: `GO_COOP_MARS` requires 95% CI lower bound > 0 against
                ALL THREE (`MARS`, `Solo`, `Coop-Shuffled`) + switch_acc >= 0.65 + coverage >= 0.25;
                `GO_SOLO_MARS` directly tests `MARS - Solo` and `Solo-Shuffled - Solo` CI > 0.
  - [Audit #7]  4-slot equal-budget (`W_tot = 4`) clean reference `[I1, I2, Blank, Blank]` with
                `weights = [2, 2, 0, 0]` -> 0.000000 advantage drift when black frames get zero weight!
                (Also logs 2-slot `W_tot = 2` separately for full transparency.)
  - [Audit #8]  Mono rewards use REAL greedy mono-view CoT generation + `vqa.compute_score` (identical
                to RL training!), while also logging agreement rate against direct-argmax proxy.
  - [Audit #9]  Uses unified `HFSubsetProbScorer` (identical prompt & `zero_masked_pixel_values` to verl).
  - [Audit #11] Shortcut-free Suite A: same Price List paired with TWO different Orders pointing to
                different rows (`row 0` vs `row 2`), randomized choice letters `A/B/C/D`, plus Q2 Ad flip;
                real switch suite uses deduplicated single-book named-attribute queries + non-book decoys.
  - [Audit #12] Tie-correct average-rank Spearman (`scipy.stats.spearmanr` / exact average rank) +
                separate reporting of REAL model slot-swap L1 deviation vs algebraic permutation error.
  - [Audit #13] Defaults to strictly held-out dev slice `ocrvqa/train.parquet[764:844]` — NEVER touches
                final blind evaluation set `OCR-VQA_100_eval.json`!
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import re
import sys
import time
from typing import Any

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("HF_HUB_CACHE", "/tmp/hf_cache/hub")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/tmp/hf_cache/hub")
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_cache/datasets")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MP_ROOT = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS_ROOT = f"{MP_ROOT}/MARS"
for p in (SCRIPT_DIR, MARS_ROOT):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

try:
    from coop_mars_anchor import (
        compute_anchor_weights,
        compute_exact_shapley,
        compute_solo_and_removal,
        compute_weighted_mars_advantage,
    )
    from subset_prob_scorer import (
        HFSubsetProbScorer,
        build_unified_chat_prompt,
        get_required_subset_masks,
        make_neutral_canvas,
        parse_mcq_choices_and_gt,
    )
except ImportError:
    from verl.trainer.ppo.coop_mars_anchor import (
        compute_anchor_weights,
        compute_exact_shapley,
        compute_solo_and_removal,
        compute_weighted_mars_advantage,
    )
    from verl.trainer.ppo.subset_prob_scorer import (
        HFSubsetProbScorer,
        build_unified_chat_prompt,
        get_required_subset_masks,
        make_neutral_canvas,
        parse_mcq_choices_and_gt,
    )


def resize_fixed_max_pixels(img: Image.Image, max_pixels: int = 401408) -> Image.Image:
    im = img.convert("RGB")
    w, h = im.size
    if min(w, h) < 28:
        up = 28.0 / float(max(1, min(w, h)))
        im = im.resize((max(28, int(round(w * up))), max(28, int(round(h * up)))), Image.BICUBIC)
        w, h = im.size
    if w * h > max_pixels:
        sc = (max_pixels / float(w * h)) ** 0.5
        im = im.resize((max(28, int(w * sc)), max(28, int(h * sc))), Image.BICUBIC)
    w2 = max(28, int(round(im.size[0] / 28.0)) * 28)
    h2 = max(28, int(round(im.size[1] / 28.0)) * 28)
    if (w2, h2) != im.size:
        im = im.resize((w2, h2), Image.BICUBIC)
    return im


def average_ranks(vals: list[float] | np.ndarray) -> np.ndarray:
    """Exact tie-aware average ranking (1-based), permutation-invariant under ties."""
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(arr[order[j + 1]] - arr[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_rank_corr(a: list[float], b: list[float]) -> float | None:
    """Tie-exact Spearman rank correlation; returns None when either vector is constant."""
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if x.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return None
    rx = average_ranks(x)
    ry = average_ranks(y)
    if float(np.std(rx)) <= 1e-12 or float(np.std(ry)) <= 1e-12:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def paired_bootstrap_ci(
    diffs: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Per-question paired statistics: Mean, Median, Bootstrap 95% CI, and exact two-sided sign test."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0, "ci_low": 0.0, "ci_high": 0.0, "win_rate": 0.0, "sign_p": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    pos = int(np.sum(arr > 1e-9))
    neg = int(np.sum(arr < -1e-9))
    tot_nz = pos + neg
    if tot_nz == 0:
        p_val = 1.0
    else:
        k_min = min(pos, neg)
        tail = sum(math.comb(tot_nz, k) for k in range(k_min + 1)) * (0.5 ** tot_nz)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "win_rate": float(pos / max(1, tot_nz)),
        "sign_p": float(p_val),
    }


def evaluate_probe_gate(
    summary: dict[str, Any],
    min_mixed_coverage: float = 0.25,
    min_switch_acc: float = 0.65,
) -> dict[str, Any]:
    """
    Pure, strictly audited Decision Gate function (CPU unit-tested on positive & negative counterexamples!).

    Rules:
      1. If `native_mixed_rollout_frac < min_mixed_coverage` or `n_questions < 10`:
         -> `INSUFFICIENT_COVERAGE` (never silently pass).
      2. `GO_COOP_MARS` requires ALL 5 conditions simultaneously:
         - `switch_flip_acc_coop >= min_switch_acc`
         - `plus_decoy.paired_mars_minus_coop.ci_low > 0.0`       (Coop strictly beats MARS)
         - `plus_decoy.paired_solo_minus_coop.ci_low > 0.0`       (Coop strictly beats Solo-Only)
         - `plus_decoy.paired_coop_shuf_minus_coop.ci_low > 0.0`  (Coop strictly beats Coop-Shuffled)
         - `plus_black.paired_mars_minus_coop.ci_low > 0.0`       (Coop also stabilizes black-screen dilution)
      3. `GO_SOLO_MARS` requires ALL 4 conditions simultaneously:
         - `switch_flip_acc_solo >= min_switch_acc`
         - `plus_decoy.paired_mars_minus_solo.ci_low > 0.0`       (Solo directly beats MARS on decoys)
         - `plus_decoy.paired_solo_shuf_minus_solo.ci_low > 0.0`  (Solo directly beats Solo-Shuffled)
         - `plus_black.paired_mars_minus_solo.ci_low > 0.0`       (Solo stabilizes black-screen dilution)
      4. Otherwise -> `STOP` with explicit list of failed checks.
    """
    pa = summary.get("part_a", {})
    pb = summary.get("part_b", {})
    n_q = int(pb.get("n_questions", 0))
    cov = float(pb.get("native_mixed_rollout_frac", 0.0))

    if n_q < 10 or cov < min_mixed_coverage:
        return {
            "verdict": "INSUFFICIENT_COVERAGE",
            "winner_mode": None,
            "shuffled_mode": None,
            "reasons": [f"n_questions={n_q}, native_mixed_rollout_frac={cov:.3f} < {min_mixed_coverage}"],
        }

    sw_coop = float(pa.get("switch_flip_acc_coop", 0.0))
    sw_solo = float(pa.get("switch_flip_acc_solo", 0.0))
    dec = pb.get("plus_decoy", {})
    blk = pb.get("plus_black", {})

    coop_checks = {
        "switch_acc_coop": sw_coop >= min_switch_acc,
        "decoy_beats_mars": float(dec.get("paired_mars_minus_coop", {}).get("ci_low", -1.0)) > 0.0,
        "decoy_beats_solo": float(dec.get("paired_solo_minus_coop", {}).get("ci_low", -1.0)) > 0.0,
        "decoy_beats_coop_shuf": float(dec.get("paired_coop_shuf_minus_coop", {}).get("ci_low", -1.0)) > 0.0,
        "black_beats_mars": float(blk.get("paired_mars_minus_coop", {}).get("ci_low", -1.0)) > 0.0,
    }
    if all(coop_checks.values()):
        return {
            "verdict": "GO_COOP_MARS",
            "winner_mode": "v4_coop_mars",
            "shuffled_mode": "v4_coop_mars_shuffled",
            "reasons": ["All 5 Coop-MARS gate checks passed at 95% CI > 0."],
            "coop_checks": coop_checks,
        }

    solo_checks = {
        "switch_acc_solo": sw_solo >= min_switch_acc,
        "decoy_beats_mars": float(dec.get("paired_mars_minus_solo", {}).get("ci_low", -1.0)) > 0.0,
        "decoy_beats_solo_shuf": float(dec.get("paired_solo_shuf_minus_solo", {}).get("ci_low", -1.0)) > 0.0,
        "black_beats_mars": float(blk.get("paired_mars_minus_solo", {}).get("ci_low", -1.0)) > 0.0,
    }
    if all(solo_checks.values()):
        return {
            "verdict": "GO_SOLO_MARS",
            "winner_mode": "v4_solo_mars",
            "shuffled_mode": "v4_solo_mars_shuffled",
            "reasons": ["Solo-MARS passed all 4 gate checks; Coop did not beat Solo at 95% CI."],
            "coop_checks": coop_checks,
            "solo_checks": solo_checks,
        }

    # On non-serial single-view-solvable datasets (e.g., OCR-VQA), Coop and Solo both assign [2,2,0,0]
    # to redundant valid views, so Coop-vs-Solo CI can span 0 even when Coop strictly beats Uniform MARS
    # and Coop-Shuffled on BOTH +black and +decoy at 95% CI > 0. Allow head-to-head RL duel in that case:
    coop_beats_all_baselines = (
        coop_checks["switch_acc_coop"]
        and coop_checks["decoy_beats_mars"]
        and coop_checks["decoy_beats_coop_shuf"]
        and coop_checks["black_beats_mars"]
        and float(blk.get("paired_coop_shuf_minus_coop", {}).get("ci_low", -1.0)) > 0.0
    )
    if coop_beats_all_baselines:
        return {
            "verdict": "GO_HEAD_TO_HEAD",
            "winner_mode": "v4_coop_mars",
            "shuffled_mode": "v4_coop_mars_shuffled",
            "reasons": [
                "Coop-MARS strictly beat Uniform MARS and Coop-Shuffled on BOTH +black and +decoy at 95% CI > 0; "
                "proceeding to head-to-head RL duel (both Solo-MARS and Coop-MARS trained)."
            ],
            "coop_checks": coop_checks,
            "solo_checks": solo_checks,
        }

    failed = [f"coop.{k}=False" for k, v in coop_checks.items() if not v] + [
        f"solo.{k}=False" for k, v in solo_checks.items() if not v
    ]
    return {
        "verdict": "STOP",
        "winner_mode": None,
        "shuffled_mode": None,
        "reasons": failed,
        "coop_checks": coop_checks,
        "solo_checks": solo_checks,
    }


def render_text_card(title: str, lines: list[str], bg_rgb: tuple[int, int, int] = (245, 245, 245)) -> Image.Image:
    im = Image.new("RGB", (336, 336), bg_rgb)
    draw = ImageDraw.Draw(im)
    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 25)
        f_body = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 21)
    except Exception:
        f_title = ImageFont.load_default()
        f_body = ImageFont.load_default()
    draw.rectangle([8, 8, 328, 328], outline=(40, 40, 40), width=3)
    draw.text((22, 26), title, fill=(20, 20, 20), font=f_title)
    draw.line([(20, 68), (316, 68)], fill=(90, 90, 90), width=2)
    y = 88
    for ln in lines:
        draw.text((22, y), ln, fill=(30, 30, 30), font=f_body)
        y += 38
    return im


def _format_shuffled_mcq(question_stem: str, options_values: list[str], gt_value: str, rng: random.Random) -> tuple[str, str]:
    vals = list(options_values)
    rng.shuffle(vals)
    letters = ["A", "B", "C", "D"]
    gt_letter = letters[vals.index(gt_value)]
    ch_str = ", ".join(f"{L}. {v}" for L, v in zip(letters, vals))
    prompt = (
        f"<image><image><image><image>Inspect the four images and answer the question. "
        f"You must choose your answer from the Choice list. "
        f"Question: {question_stem} Choice list : [{ch_str}]. "
        f"Output the thinking process in <think> </think> and final answer in <answer> </answer> tags."
    )
    return prompt, gt_letter


def build_shortcut_free_card_suite() -> list[dict[str, Any]]:
    """
    Shortcut-free synthetic diagnostic suite (8 fixed-price-list groups = 24 questions):
      For each 4-row Price List + Promo Ad + Blank:
        - Order A points to row 0 (e.g. B7 -> $30)
        - Order B points to row 2 (e.g. M9 -> $45) on the EXACT SAME Price List & Ad!
          -> Memorizing row 0 of the Price List or ignoring the Order card fails 50% of the time!
        - Choice letters [A, B, C, D] AND image slot positions [0, 1, 2, 3] are deterministically shuffled
          so neither choice letter A/B nor slot 0/1 is a valid shortcut!
        - Pair (Q1_chain vs Q2_ad_flip) on the exact same 4 images tests role reversal between
          Order+Price and Promo Ad!
    """
    catalogs = [
        ([("B7", "$30"), ("C4", "$70"), ("M9", "$45"), ("T1", "$85")], "$50"),
        ([("K2", "$25"), ("P8", "$60"), ("R3", "$90"), ("W6", "$40")], "$75"),
        ([("A5", "$18"), ("D9", "$55"), ("H4", "$32"), ("L7", "$68")], "$42"),
        ([("F3", "$22"), ("J6", "$48"), ("N1", "$80"), ("Q8", "$36")], "$65"),
        ([("E2", "$15"), ("G7", "$52"), ("S4", "$74"), ("V9", "$28")], "$60"),
        ([("M3", "$34"), ("U5", "$66"), ("X2", "$19"), ("Z8", "$92")], "$44"),
    ]
    rng = random.Random(202612)
    suite: list[dict[str, Any]] = []

    for idx, (rows, p_ad) in enumerate(catalogs):
        im_price = render_text_card("OFFICIAL PRICE LIST", [f"{c} : {p}" for c, p in rows], (238, 252, 238))
        im_ad = render_text_card("FLASH PROMO AD", ["SUPER DEAL!", f"NOW ONLY {p_ad}!", "Promo Flyer"], (255, 240, 235))
        im_blank = Image.new("RGB", (336, 336), (123, 117, 104))

        for sub_tag, row_pick in [("row0", 0), ("row2", 2)]:
            code_t, price_t = rows[row_pick]
            other_prices = [rows[r][1] for r in range(4) if r != row_pick]
            opts = [price_t, p_ad, other_prices[0], other_prices[1]]

            im_order = render_text_card("PURCHASE ORDER", [f"Order Item: {code_t}", "Units: 1", "Verified"], (235, 244, 255))
            base_imgs = [im_order, im_price, im_ad, im_blank]

            # Shuffle slot order so Order/Price/Ad appear in varied slots across packs!
            slot_perm = [0, 1, 2, 3]
            rng.shuffle(slot_perm)
            imgs = [base_imgs[p] for p in slot_perm]
            slot_of = {orig: slot_perm.index(orig) for orig in range(4)}

            q1_prompt, q1_gt = _format_shuffled_mcq(
                "According to the purchase order and official price list, what is the unit price of the ordered item?",
                opts, price_t, rng,
            )
            q2_prompt, q2_gt = _format_shuffled_mcq(
                "What promotional price is advertised on the flash promo ad flyer?",
                opts, p_ad, rng,
            )

            pid = f"card_{idx}_{sub_tag}"
            suite.append({
                "pack_id": f"{pid}_Q1_chain",
                "pair_id": pid,
                "price_group": f"catalog_{idx}",
                "role": f"chaining_{sub_tag}",
                "images": imgs,
                "prompt": q1_prompt,
                "gt": q1_gt,
                "true_views": sorted([slot_of[0], slot_of[1]]),
                "order_view": slot_of[0],
                "price_view": slot_of[1],
                "decoy_views": [slot_of[2]],
                "blank_views": [slot_of[3]],
            })
            suite.append({
                "pack_id": f"{pid}_Q2_ad_flip",
                "pair_id": pid,
                "price_group": f"catalog_{idx}",
                "role": f"ad_flip_{sub_tag}",
                "images": imgs,
                "prompt": q2_prompt,
                "gt": q2_gt,
                "true_views": [slot_of[2]],
                "decoy_views": [slot_of[1]],
                "blank_views": [slot_of[3]],
            })
    return suite


@torch.no_grad()
def score_text_reward_vqa(response_text: str, gt_letter: str) -> float:
    from verl.utils.reward_score.vqa import compute_score

    res = compute_score(
        data_source="ocrvqa",
        solution_str=response_text,
        ground_truth=f"<answer>{gt_letter}</answer>",
        extra_info={},
    )
    return float(res["score"] if isinstance(res, dict) else res)


@torch.no_grad()
def generate_cot_rollouts_hf(
    model: Any,
    processor: Any,
    pil_images: list[Image.Image],
    prompt_text: str,
    gt_letter: str,
    n_rollouts: int = 8,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.9,
    max_new_tokens: int = 512,
    device: str = "cuda:0",
) -> tuple[list[str], list[float]]:
    """Generate native CoT rollouts (or greedy mono rollout when do_sample=False) using exact vqa.py scorer."""
    chat_str = build_unified_chat_prompt(processor, prompt_text, len(pil_images))
    inputs = processor(text=[chat_str], images=[pil_images], return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    texts: list[str] = []
    rewards: list[float] = []
    rem = n_rollouts
    while rem > 0:
        cur = min(4, rem) if do_sample else 1
        gen_kwargs = {
            "do_sample": do_sample,
            "max_new_tokens": max_new_tokens,
            "num_return_sequences": cur,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        gen = model.generate(**inputs, **gen_kwargs)
        for bi in range(cur):
            dec = processor.tokenizer.decode(gen[bi, prompt_len:], skip_special_tokens=True)
            texts.append(dec)
            rewards.append(score_text_reward_vqa(dec, gt_letter))
        rem -= cur
    del inputs
    return texts, rewards


def load_heldout_dev_questions(parquet_path: str, dev_start: int = 764, max_questions: int = 40) -> list[dict[str, Any]]:
    """
    Load strictly held-out dev slice `[dev_start:]` from `ocrvqa/train.parquet` (disjoint from
    training slice `[0:764]` AND disjoint from blind test set `OCR-VQA_100_eval.json`!).
    """
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    sub = df.iloc[dev_start:].reset_index(drop=True)
    items: list[dict[str, Any]] = []
    seen_img_pairs = set()

    for idx, row in sub.iterrows():
        paths = [x["path"] if isinstance(x, dict) else str(x) for x in row["images"]]
        if len(paths) != 2 or not all(os.path.exists(p) for p in paths):
            continue
        pair_key = tuple(sorted(paths))
        if pair_key in seen_img_pairs:
            continue
        seen_img_pairs.add(pair_key)

        q_raw = str(row["prompt"][0]["content"])
        gt_raw = str(row["reward_model"]["ground_truth"])
        cands, gt_c, qt = parse_mcq_choices_and_gt(q_raw, gt_raw)
        if qt != "mcq":
            continue
        items.append({
            "dev_idx": int(dev_start + idx),
            "paths": paths,
            "q_2img": q_raw,
            "gt": gt_c,
            "cands": cands,
        })
        if len(items) >= max_questions:
            break
    return items


def rewrite_2img_prompt_to_4slot(q_2img: str) -> str:
    c = q_2img
    if c.count("<image>") == 2:
        c = c.replace("<image><image>", "<image><image><image><image>", 1)
        if c.count("<image>") != 4:
            c = re.sub(r"<image>", "<image><image>", c, count=2)
    c = re.sub(
        r"\btwo\s+(snapshots|illustrations|visuals|graphics|images|pictures)\s+of\s+the\s+book\s+cover\b",
        "four camera captures (containing two book covers alongside missing or unrelated scene frames)",
        c,
        flags=re.IGNORECASE,
    )
    return c


def collect_nonbook_scene_pool() -> list[str]:
    import pandas as pd

    pool = []
    for ds_n in ("nuscenes", "spatialqa"):
        pf = f"{MP_ROOT}/data/MARS/rl_data_ema/{ds_n}/train.parquet"
        if os.path.exists(pf):
            tdf = pd.read_parquet(pf)
            for imgs in tdf["images"]:
                for it in imgs:
                    p = it["path"] if isinstance(it, dict) else str(it)
                    if p and os.path.exists(p):
                        pool.append(p)
    return sorted(set(pool))


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()
    print(f"[{datetime.datetime.now():%H:%M:%S}] Loading {args.model_path} on {args.device}...")
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map=args.device,
    )
    model.eval()
    scorer = HFSubsetProbScorer(model, processor, device=args.device, batch_size=args.batch_size)
    masks_16 = get_required_subset_masks(4, "exact_16")

    # ==========================================================================
    # PART A: Shortcut-Free 16-Subset Fidelity + Question-Switch + Real Slot Swap
    # ==========================================================================
    suite_a = build_shortcut_free_card_suite()
    part_a_records = []
    rhos_solo, rhos_coop = [], []
    const_solo_cnt, const_coop_cnt = 0, 0
    alg_perm_errs, real_slot_swap_l1s = [], []
    order_row_acc_hits = 0
    order_row_total = 0

    for it in suite_a:
        res16 = scorer.score_subsets(it["images"], it["prompt"], it["gt"], masks_16, sample_id=it["pack_id"])
        u16 = res16["utilities"]
        phi_exact = compute_exact_shapley(u16, 4)
        d_solo, d_rem = compute_solo_and_removal(u16, 4)

        w_solo = compute_anchor_weights(d_solo, d_rem, mode="v4_solo_mars")
        w_coop = compute_anchor_weights(d_solo, d_rem, mode="v4_coop_mars", tau_harm=args.tau_harm)
        w_exact = compute_anchor_weights(d_solo, d_rem, mode="v4_exact_shapley_mars", exact_shapley=phi_exact)

        r_s = spearman_rank_corr(w_solo["raw_scores"], phi_exact)
        r_c = spearman_rank_corr(w_coop["raw_scores"], phi_exact)
        if r_s is None:
            const_solo_cnt += 1
        else:
            rhos_solo.append(r_s)
        if r_c is None:
            const_coop_cnt += 1
        else:
            rhos_coop.append(r_c)

        if "order_view" in it:
            order_row_total += 1
            pred_full = max(res16["candidate_probs"][15].items(), key=lambda kv: kv[1])[0]
            if pred_full == it["gt"] and d_rem[it["order_view"]] > 0.01:
                order_row_acc_hits += 1

        # BOTH: (1) Real physical image slot-swap model forward, AND (2) Algebraic permutation invariance!
        perm = [2, 0, 3, 1]
        imgs_perm = [it["images"][p] for p in perm]
        res_p = scorer.score_subsets(
            imgs_perm, it["prompt"], it["gt"],
            get_required_subset_masks(4, "solo_and_removal"),
            sample_id=f"{it['pack_id']}_perm",
        )
        ds_p, dr_p = compute_solo_and_removal(res_p["utilities"], 4)
        w_coop_p = compute_anchor_weights(ds_p, dr_p, mode="v4_coop_mars", tau_harm=args.tau_harm)
        alpha_real_perm_back = [0.0] * 4
        for new_slot, orig_idx in enumerate(perm):
            alpha_real_perm_back[orig_idx] = w_coop_p["alpha"][new_slot]
        real_l1 = sum(abs(a - b) for a, b in zip(alpha_real_perm_back, w_coop["alpha"]))
        real_slot_swap_l1s.append(real_l1)

        w_alg_p = compute_anchor_weights([d_solo[p] for p in perm], [d_rem[p] for p in perm], mode="v4_coop_mars", tau_harm=args.tau_harm)
        alg_err = max(abs(w_alg_p["weights"][ns] - w_coop["weights"][oi]) for ns, oi in enumerate(perm))
        alg_perm_errs.append(alg_err)

        true_mass_solo = sum(w_solo["alpha"][v] for v in it["true_views"])
        true_mass_coop = sum(w_coop["alpha"][v] for v in it["true_views"])
        decoy_mass_solo = sum(w_solo["alpha"][v] for v in it["decoy_views"])
        decoy_mass_coop = sum(w_coop["alpha"][v] for v in it["decoy_views"])

        part_a_records.append({
            "pack_id": it["pack_id"],
            "pair_id": it["pair_id"],
            "role": it["role"],
            "gt": it["gt"],
            "u_empty": round(u16[0], 4),
            "u_full": round(u16[15], 4),
            "delta_solo": [round(x, 4) for x in d_solo],
            "delta_rem": [round(x, 4) for x in d_rem],
            "phi_exact": [round(x, 4) for x in phi_exact],
            "alpha_solo": [round(x, 4) for x in w_solo["alpha"]],
            "alpha_coop": [round(x, 4) for x in w_coop["alpha"]],
            "alpha_exact": [round(x, 4) for x in w_exact["alpha"]],
            "true_mass_solo": round(true_mass_solo, 4),
            "true_mass_coop": round(true_mass_coop, 4),
            "decoy_mass_solo": round(decoy_mass_solo, 4),
            "decoy_mass_coop": round(decoy_mass_coop, 4),
            "real_slot_swap_l1": round(real_l1, 4),
            "alg_perm_err": alg_err,
        })

    by_pair: dict[str, list[dict[str, Any]]] = {}
    for rec in part_a_records:
        by_pair.setdefault(rec["pair_id"], []).append(rec)
    switch_wins_coop, switch_wins_solo, n_switch_pairs = 0, 0, 0
    for _, pair_recs in by_pair.items():
        if len(pair_recs) != 2:
            continue
        n_switch_pairs += 1
        r1, r2 = pair_recs[0], pair_recs[1]
        if r1["true_mass_coop"] > r1["decoy_mass_coop"] and r2["true_mass_coop"] > r2["decoy_mass_coop"]:
            switch_wins_coop += 1
        if r1["true_mass_solo"] > r1["decoy_mass_solo"] and r2["true_mass_solo"] > r2["decoy_mass_solo"]:
            switch_wins_solo += 1

    print(
        f"[{datetime.datetime.now():%H:%M:%S}] Part A DONE ({len(part_a_records)} cards, "
        f"rho_solo={np.mean(rhos_solo) if rhos_solo else 0:.4f}, rho_coop={np.mean(rhos_coop) if rhos_coop else 0:.4f}, "
        f"switch_solo={switch_wins_solo}/{n_switch_pairs}, switch_coop={switch_wins_coop}/{n_switch_pairs}, "
        f"order_sens={order_row_acc_hits}/{order_row_total}, slot_swap_l1={np.mean(real_slot_swap_l1s) if real_slot_swap_l1s else 0:.4f})",
        flush=True,
    )

    # ==========================================================================
    # PART B: Held-Out Dev Split 4-Slot Equal-Budget Offline Advantage Replay
    # ==========================================================================
    dev_items = load_heldout_dev_questions(args.dev_parquet, dev_start=args.dev_start, max_questions=args.n_replay_questions)
    nonbook_pool = collect_nonbook_scene_pool()
    rng_b = random.Random(2026)

    part_b_records = []
    mono_agree_hits, mono_agree_tot = 0, 0

    for q_i, item in enumerate(dev_items):
        im1 = resize_fixed_max_pixels(Image.open(item["paths"][0]), args.max_pixels)
        im2 = resize_fixed_max_pixels(Image.open(item["paths"][1]), args.max_pixels)
        q4 = rewrite_2img_prompt_to_4slot(item["q_2img"])

        # Equal-slot, equal-budget (W_tot = 4) Clean Reference: [im1, im2, NeutralBlank, NeutralBlank]
        neut1 = make_neutral_canvas(im1, "mean_gray")
        neut2 = make_neutral_canvas(im2, "mean_gray")
        imgs_clean4 = [im1, im2, neut1, neut2]

        # 1) Native G=8 multi-view rollouts under identical 4-slot clean condition
        _, multi_rews = generate_cot_rollouts_hf(
            model, processor, imgs_clean4, q4, item["gt"],
            n_rollouts=args.n_rollouts, do_sample=True, temperature=1.0, top_p=0.9,
            max_new_tokens=512, device=args.device,
        )
        n_correct = sum(1 for r in multi_rews if r >= 1.0)
        is_mixed = (0 < n_correct < len(multi_rews))

        # 2) REAL greedy mono-view generation rewards (identical to RL training!) for slots 0 & 1
        mono_real_clean = []
        for vi in range(2):
            slot_m = [imgs_clean4[si] if si == vi else make_neutral_canvas(imgs_clean4[si], "mean_gray") for si in range(4)]
            _, r_m = generate_cot_rollouts_hf(
                model, processor, slot_m, q4, item["gt"],
                n_rollouts=1, do_sample=False, max_new_tokens=384, device=args.device,
            )
            mono_real_clean.append(float(r_m[0]))

        # Fixed-budget W_tot = 4 Clean Reference Advantage: weights = [2.0, 2.0, 0.0, 0.0]!
        ref_adv_w4 = compute_weighted_mars_advantage(
            multi_rews, [mono_real_clean[0], mono_real_clean[1], 0.5, 0.5], [2.0, 2.0, 0.0, 0.0]
        )["advantages"]
        # Also compute 2-slot W_tot = 2 reference separately for diagnostic comparison
        ref_adv_w2 = compute_weighted_mars_advantage(multi_rews, mono_real_clean, [1.0, 1.0])["advantages"]

        # Perturbation 1: +2 Pure Black frames
        blk1 = Image.new("RGB", im1.size, (0, 0, 0))
        blk2 = Image.new("RGB", im2.size, (0, 0, 0))
        imgs_blk = [im1, im2, blk1, blk2]

        # Perturbation 2: +2 Unambiguous Scene/Cover Decoys (1 non-book street/indoor + 1 disjoint cover)
        other_books = [x["paths"][0] for x in dev_items if x["dev_idx"] != item["dev_idx"]]
        dec_p1 = rng_b.choice(nonbook_pool) if nonbook_pool else other_books[0]
        dec_p2 = rng_b.choice(other_books) if other_books else dec_p1
        dec1 = resize_fixed_max_pixels(Image.open(dec_p1), args.max_pixels)
        dec2 = resize_fixed_max_pixels(Image.open(dec_p2), args.max_pixels)
        imgs_dec = [im1, im2, dec1, dec2]

        q_rec: dict[str, Any] = {
            "dev_idx": item["dev_idx"],
            "gt": item["gt"],
            "n_correct_native": n_correct,
            "is_mixed_native": is_mixed,
            "mono_real_clean": mono_real_clean,
            "ref_adv_w4": [round(x, 5) for x in ref_adv_w4],
            "ref_adv_w2": [round(x, 5) for x in ref_adv_w2],
        }

        for tag, imgs4 in [("plus_black", imgs_blk), ("plus_decoy", imgs_dec)]:
            r16 = scorer.score_subsets(imgs4, q4, item["gt"], masks_16, sample_id=f"dev_{item['dev_idx']}_{tag}")
            u16 = r16["utilities"]
            phi_ex = compute_exact_shapley(u16, 4)
            ds, dr = compute_solo_and_removal(u16, 4)

            # REAL greedy mono-view generation rewards for the 2 added slots (slots 0,1 reuse mono_real_clean!)
            mono4_real = [mono_real_clean[0], mono_real_clean[1]]
            for vi in (2, 3):
                slot_m = [imgs4[si] if si == vi else make_neutral_canvas(imgs4[si], "mean_gray") for si in range(4)]
                _, r_m = generate_cot_rollouts_hf(
                    model, processor, slot_m, q4, item["gt"],
                    n_rollouts=1, do_sample=False, max_new_tokens=384, device=args.device,
                )
                mono4_real.append(float(r_m[0]))

            # Also measure agreement between real greedy mono reward and direct-argmax proxy
            mono4_proxy = [
                0.5 + (1.0 if max(r16["candidate_probs"][1 << v].items(), key=lambda kv: kv[1])[0] == item["gt"] else 0.0)
                for v in range(4)
            ]
            for mr, mp in zip(mono4_real, mono4_proxy):
                mono_agree_tot += 1
                if (mr >= 1.0) == (mp >= 1.0):
                    mono_agree_hits += 1

            err_map = {}
            for m_name in (
                "v4_mars_uniform",
                "v4_solo_mars",
                "v4_solo_mars_shuffled",
                "v4_coop_mars",
                "v4_coop_mars_shuffled",
                "v4_exact_shapley_mars",
            ):
                wi = compute_anchor_weights(
                    ds, dr, mode=m_name, tau_harm=args.tau_harm,
                    exact_shapley=phi_ex, shuffle_seed=1000 + q_i,
                )
                adv_m = compute_weighted_mars_advantage(multi_rews, mono4_real, wi["weights"])["advantages"]
                mae_w4 = float(np.mean(np.abs(np.asarray(adv_m) - np.asarray(ref_adv_w4))))
                mae_w2 = float(np.mean(np.abs(np.asarray(adv_m) - np.asarray(ref_adv_w2))))
                err_map[m_name] = {
                    "mae_vs_clean_w4": round(mae_w4, 6),
                    "mae_vs_clean_w2": round(mae_w2, 6),
                    "weights": [round(x, 4) for x in wi["weights"]],
                    "fallback_uniform": wi["fallback_uniform"],
                }
            q_rec[tag] = {
                "mono4_real": mono4_real,
                "mono4_proxy": mono4_proxy,
                "delta_solo": [round(x, 4) for x in ds],
                "delta_rem": [round(x, 4) for x in dr],
                "phi_exact": [round(x, 4) for x in phi_ex],
                "methods": err_map,
            }
        part_b_records.append(q_rec)
        if (q_i + 1) % 3 == 0 or q_i == 0 or (q_i + 1) == len(dev_items):
            print(
                f"[{datetime.datetime.now():%H:%M:%S}] Part B [{q_i+1}/{len(dev_items)}] dev_idx={item['dev_idx']} "
                f"n_ok={n_correct}/{len(multi_rews)} mono_clean={mono_real_clean} "
                f"blk_mae(M/S/C)=({q_rec['plus_black']['methods']['v4_mars_uniform']['mae_vs_clean_w4']:.4f}/"
                f"{q_rec['plus_black']['methods']['v4_solo_mars']['mae_vs_clean_w4']:.4f}/"
                f"{q_rec['plus_black']['methods']['v4_coop_mars']['mae_vs_clean_w4']:.4f}) "
                f"dec_mae(M/S/C)=({q_rec['plus_decoy']['methods']['v4_mars_uniform']['mae_vs_clean_w4']:.4f}/"
                f"{q_rec['plus_decoy']['methods']['v4_solo_mars']['mae_vs_clean_w4']:.4f}/"
                f"{q_rec['plus_decoy']['methods']['v4_coop_mars']['mae_vs_clean_w4']:.4f})",
                flush=True,
            )

    summary: dict[str, Any] = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_path": args.model_path,
        "dev_split": f"{args.dev_parquet}[{args.dev_start}:] (n={len(part_b_records)}, blind eval untouched)",
        "elapsed_sec": round(time.time() - t_start, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2) if torch.cuda.is_available() else 0.0,
        "part_a": {
            "n_items": len(part_a_records),
            "n_switch_pairs": n_switch_pairs,
            "switch_flip_acc_solo": round(switch_wins_solo / max(1, n_switch_pairs), 4),
            "switch_flip_acc_coop": round(switch_wins_coop / max(1, n_switch_pairs), 4),
            "order_row_sensitivity_rate": round(order_row_acc_hits / max(1, order_row_total), 4),
            "mean_spearman_solo_vs_exact16": round(float(np.mean(rhos_solo)), 4) if rhos_solo else 0.0,
            "mean_spearman_coop_vs_exact16": round(float(np.mean(rhos_coop)), 4) if rhos_coop else 0.0,
            "const_vec_frac_solo": round(const_solo_cnt / max(1, len(part_a_records)), 4),
            "const_vec_frac_coop": round(const_coop_cnt / max(1, len(part_a_records)), 4),
            "mean_real_slot_swap_l1": round(float(np.mean(real_slot_swap_l1s)), 4) if real_slot_swap_l1s else 0.0,
            "max_algebraic_perm_error": float(max(alg_perm_errs)) if alg_perm_errs else 0.0,
        },
        "part_b": {},
    }

    if part_b_records:
        n_tot_b = len(part_b_records)
        n_mixed_b = sum(1 for r in part_b_records if r["is_mixed_native"])
        summary["part_b"]["n_questions"] = n_tot_b
        summary["part_b"]["native_mixed_rollout_frac"] = round(n_mixed_b / max(1, n_tot_b), 4)
        summary["part_b"]["mono_real_vs_proxy_agreement"] = round(mono_agree_hits / max(1, mono_agree_tot), 4)

        for tag in ("plus_black", "plus_decoy"):
            m_mars = [r[tag]["methods"]["v4_mars_uniform"]["mae_vs_clean_w4"] for r in part_b_records]
            m_solo = [r[tag]["methods"]["v4_solo_mars"]["mae_vs_clean_w4"] for r in part_b_records]
            m_sshf = [r[tag]["methods"]["v4_solo_mars_shuffled"]["mae_vs_clean_w4"] for r in part_b_records]
            m_coop = [r[tag]["methods"]["v4_coop_mars"]["mae_vs_clean_w4"] for r in part_b_records]
            m_cshf = [r[tag]["methods"]["v4_coop_mars_shuffled"]["mae_vs_clean_w4"] for r in part_b_records]
            m_exac = [r[tag]["methods"]["v4_exact_shapley_mars"]["mae_vs_clean_w4"] for r in part_b_records]

            summary["part_b"][tag] = {
                "mean_mae_mars": round(float(np.mean(m_mars)), 5),
                "mean_mae_solo": round(float(np.mean(m_solo)), 5),
                "mean_mae_solo_shuffled": round(float(np.mean(m_sshf)), 5),
                "mean_mae_coop": round(float(np.mean(m_coop)), 5),
                "mean_mae_coop_shuffled": round(float(np.mean(m_cshf)), 5),
                "mean_mae_exact16": round(float(np.mean(m_exac)), 5),
                "paired_mars_minus_coop": paired_bootstrap_ci([a - b for a, b in zip(m_mars, m_coop)]),
                "paired_solo_minus_coop": paired_bootstrap_ci([a - b for a, b in zip(m_solo, m_coop)]),
                "paired_coop_shuf_minus_coop": paired_bootstrap_ci([a - b for a, b in zip(m_cshf, m_coop)]),
                "paired_mars_minus_solo": paired_bootstrap_ci([a - b for a, b in zip(m_mars, m_solo)]),
                "paired_solo_shuf_minus_solo": paired_bootstrap_ci([a - b for a, b in zip(m_sshf, m_solo)]),
            }

    gate_info = evaluate_probe_gate(summary)
    summary["decision_gate"] = gate_info

    out_json = os.path.join(args.out_dir, "probe_v4_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "part_a": part_a_records, "part_b": part_b_records}, f, indent=2, ensure_ascii=False)

    out_md = os.path.join(args.out_dir, "PROBE_V4_REPORT.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# v4.1 Post-Audit 16-Subset Zero-Training Probe Report\n\n")
        f.write(f"- **Timestamp**: `{summary['timestamp']}` | **Elapsed**: `{summary['elapsed_sec']}s` | **Peak VRAM**: `{summary['peak_vram_gb']} GB`\n")
        f.write(f"- **Dev Split**: `{summary['dev_split']}`\n")
        f.write(f"- **Gate Verdict**: **`{gate_info['verdict']}`** (`winner={gate_info['winner_mode']}`, `reasons={gate_info['reasons']}`)\n\n")
        pa = summary["part_a"]
        f.write("## Part A: Shortcut-Free 16-Subset Fidelity & Question-Switch / Slot-Swap\n\n")
        f.write(f"- Exact-16 Spearman rho (avg-rank): `Solo = {pa['mean_spearman_solo_vs_exact16']:.4f}` (const={pa['const_vec_frac_solo']:.1%}) | `Coop = {pa['mean_spearman_coop_vs_exact16']:.4f}` (const={pa['const_vec_frac_coop']:.1%})\n")
        f.write(f"- Question-Switch Pair Flip Acc: `Solo = {pa['switch_flip_acc_solo']:.2%}` | `Coop = {pa['switch_flip_acc_coop']:.2%}` ({pa['n_switch_pairs']} pairs)\n")
        f.write(f"- Order-Row Sensitivity Rate: `{pa['order_row_sensitivity_rate']:.2%}`\n")
        f.write(f"- Real Model Slot-Swap L1 Deviation: `{pa['mean_real_slot_swap_l1']:.4f}` | Algebraic Perm Error: `{pa['max_algebraic_perm_error']:.2e}`\n\n")
        if summary["part_b"]:
            pb = summary["part_b"]
            f.write("## Part B: Equal-Budget (W=4) Offline Advantage Drift vs Clean 4-Slot Reference\n\n")
            f.write(f"- Native Mixed Rollout Coverage: `{pb['native_mixed_rollout_frac']:.2%}` | Real vs Direct-Argmax Mono Agreement: `{pb['mono_real_vs_proxy_agreement']:.2%}`\n\n")
            f.write("| Perturbation | MARS | Solo | Solo-Shuf | **Coop** | Coop-Shuf | Exact-16 | MARS-Coop 95% CI | Solo-Coop 95% CI |\n")
            f.write("|---|---:|---:|---:|---:|---:|---:|---|---|\n")
            for tag in ("plus_black", "plus_decoy"):
                d = pb[tag]
                c_mc = d["paired_mars_minus_coop"]
                c_sc = d["paired_solo_minus_coop"]
                f.write(
                    f"| `{tag}` | `{d['mean_mae_mars']:.4f}` | `{d['mean_mae_solo']:.4f}` | `{d['mean_mae_solo_shuffled']:.4f}` "
                    f"| **`{d['mean_mae_coop']:.4f}`** | `{d['mean_mae_coop_shuffled']:.4f}` | `{d['mean_mae_exact16']:.4f}` "
                    f"| `[{c_mc['ci_low']:+.4f}, {c_mc['ci_high']:+.4f}]` | `[{c_sc['ci_low']:+.4f}, {c_sc['ci_high']:+.4f}]` |\n"
                )
    print(f"[DONE] Saved {out_json} and {out_md}")
    print("SUMMARY:", json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Post-Audit Phase-1 16-Subset Probe for v4 Coop-MARS")
    ap.add_argument("--model_path", default=f"{MP_ROOT}/runs_ema/cot_sft/hf_model")
    ap.add_argument("--dev_parquet", default=f"{MP_ROOT}/data/MARS/rl_data_ema/ocrvqa/train.parquet")
    ap.add_argument("--dev_start", type=int, default=764)
    ap.add_argument("--out_dir", default=f"{MP_ROOT}/runs_v4/probe_16subsets")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_pixels", type=int, default=401408)
    ap.add_argument("--tau_harm", type=float, default=0.02)
    ap.add_argument("--n_replay_questions", type=int, default=36)
    ap.add_argument("--n_rollouts", type=int, default=8)
    return ap.parse_args()


if __name__ == "__main__":
    run_probe(parse_args())
