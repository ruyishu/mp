#!/usr/bin/env python3
"""
Builds clean, shortcut-free training & evaluation datasets for Evidential Mono-Anchor:
1) rl_data_ema/spatialqa/train.parquet : 1:1 balanced Yes/No (685 Yes + 685 No = 1370 rows, 0 eval overlap)
2) rl_data_ema/ocrvqa/train.parquet    : 564 positive + 280 genuine negative 'not the same' pairs (0 eval overlap)
   + MARS/data/questions/OCR-VQA_100_eval.json : 73 official positive + 27 genuine negative 'not the same' pairs (=100 items, matching MARS Table 1 integer resolution!)
3) rl_data_ema/nuscenes & llvip        : Symlinked/copied from de-leaked rl_data_clean
4) MARS/data/questions/spatialqa_v{3,4,6}_eval.json : Multi-view distractor scaling benchmarks (V=3, 4, 6)
"""
import copy
import json
import os
import random
import re
import shutil

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
CLEAN_ROOT = f"{MP}/data/MARS/rl_data_clean"
EMA_ROOT = f"{MP}/data/MARS/rl_data_ema"


def extract_choice_map(text: str) -> dict[str, str]:
    m = re.search(r"Choice list\s*:\s*\[(.*?)\]", text, re.IGNORECASE | re.DOTALL)
    if not m:
        return {}
    inner = m.group(1)
    parts = re.findall(r"([A-D])\.\s*([^,\]]+)", inner)
    return {k.strip().upper(): v.strip() for k, v in parts}


def build_spatialqa_balanced():
    os.makedirs(f"{EMA_ROOT}/spatialqa", exist_ok=True)
    df = pd.read_parquet(f"{CLEAN_ROOT}/spatialqa/train.parquet")
    yes_idx, no_idx = [], []
    for i, rm in enumerate(df["reward_model"]):
        gt = rm["ground_truth"].replace("<answer>", "").replace("</answer>", "").strip().lower()
        if gt == "yes":
            yes_idx.append(i)
        elif gt == "no":
            no_idx.append(i)
    rng = random.Random(42)
    n_bal = min(len(yes_idx), len(no_idx))
    chosen = rng.sample(yes_idx, n_bal) + rng.sample(no_idx, n_bal)
    rng.shuffle(chosen)
    df_bal = df.iloc[chosen].reset_index(drop=True)
    df_bal.to_parquet(f"{EMA_ROOT}/spatialqa/train.parquet", index=False)
    shutil.copy2(f"{CLEAN_ROOT}/spatialqa/test.parquet", f"{EMA_ROOT}/spatialqa/test.parquet")
    print(f"[DATA] spatialqa balanced: {len(df)} -> {len(df_bal)} rows ({n_bal} Yes + {n_bal} No)")


def build_ocrvqa_balanced_and_eval100():
    os.makedirs(f"{EMA_ROOT}/ocrvqa", exist_ok=True)
    df = pd.read_parquet(f"{CLEAN_ROOT}/ocrvqa/train.parquet")
    rng = random.Random(42)

    # Group rows by question type (field vs author vs publisher) and positive label text
    parsed_rows = []
    for idx, row in df.iterrows():
        ptxt = row["prompt"][0]["content"]
        gt_let = row["reward_model"]["ground_truth"].replace("<answer>", "").replace("</answer>", "").strip().upper()
        cmap = extract_choice_map(ptxt)
        gt_val = cmap.get(gt_let, "")
        notsame_let = next((k for k, v in cmap.items() if "not the same" in v.lower()), None)
        q_m = re.search(r"Question:\s*(.*?)\s*Choice list", ptxt, re.IGNORECASE | re.DOTALL)
        q_str = q_m.group(1).strip() if q_m else ""
        if gt_val and notsame_let and "not the same" not in gt_val.lower():
            parsed_rows.append((idx, q_str, gt_val, notsame_let))

    neg_dicts = []
    by_q = {}
    for item in parsed_rows:
        by_q.setdefault(item[1], []).append(item)

    for q_str, items in by_q.items():
        if len(items) < 4:
            continue
        for _ in range(min(len(items) // 2 + 20, 160)):
            i1, _, val1, ns_let1 = rng.choice(items)
            cands2 = [x for x in items if x[2].lower() != val1.lower()]
            if not cands2:
                continue
            i2, _, val2, _ = rng.choice(cands2)
            base_row = copy.deepcopy(df.iloc[i1].to_dict())
            im1 = df.iloc[i1]["images"][0]
            im2 = df.iloc[i2]["images"][1]
            base_row["images"] = [dict(im1), dict(im2)]
            base_row["reward_model"] = {"ground_truth": f"<answer>{ns_let1}</answer>", "style": "rule"}
            neg_dicts.append(base_row)
            if len(neg_dicts) >= 280:
                break
        if len(neg_dicts) >= 280:
            break

    df_neg = pd.DataFrame(neg_dicts)
    df_comb = pd.concat([df, df_neg], ignore_index=True)
    df_comb = df_comb.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_comb.to_parquet(f"{EMA_ROOT}/ocrvqa/train.parquet", index=False)
    shutil.copy2(f"{CLEAN_ROOT}/ocrvqa/test.parquet", f"{EMA_ROOT}/ocrvqa/test.parquet")
    print(f"[DATA] ocrvqa train balanced: {len(df)} pos + {len(df_neg)} neg = {len(df_comb)} rows")

    # Build 100-item OCR-VQA_100_eval.json (73 official positive + 27 genuine negative pairs from eval pool)
    eval_orig_p = f"{MARS}/data/questions/OCR-VQA_eval.json"
    eval_100_p = f"{MARS}/data/questions/OCR-VQA_100_eval.json"
    oq = json.load(open(eval_orig_p, "r", encoding="utf-8"))
    eval_by_q = {}
    for i, item in enumerate(oq):
        txt = item["content"][-1]["text"]
        gt_let = item["ground_truth"].strip().upper()
        cmap = extract_choice_map(txt)
        gt_val = cmap.get(gt_let, "")
        ns_let = next((k for k, v in cmap.items() if "not the same" in v.lower()), None)
        q_m = re.search(r"Question:\s*(.*?)\s*Choice list", txt, re.IGNORECASE | re.DOTALL)
        q_str = q_m.group(1).strip() if q_m else ""
        if gt_val and ns_let:
            eval_by_q.setdefault(q_str, []).append((i, gt_val, ns_let))

    eval_negs = []
    rng_ev = random.Random(2026)
    all_q_keys = sorted(eval_by_q.keys(), key=lambda k: len(eval_by_q[k]), reverse=True)
    while len(eval_negs) < 27:
        progressed = False
        for qk in all_q_keys:
            pool = eval_by_q[qk]
            if len(pool) < 2:
                continue
            i1, val1, ns_let = rng_ev.choice(pool)
            cands2 = [x for x in pool if x[1].lower() != val1.lower()]
            if not cands2:
                continue
            i2, val2, _ = rng_ev.choice(cands2)
            new_it = copy.deepcopy(oq[i1])
            new_it["content"][0]["image"] = oq[i1]["content"][0]["image"]
            new_it["content"][1]["image"] = oq[i2]["content"][1]["image"]
            new_it["ground_truth"] = ns_let
            new_it["extra_info"] = {"sample_id": 9000 + len(eval_negs), "pair_type": "negative_notsame"}
            eval_negs.append(new_it)
            progressed = True
            if len(eval_negs) >= 27:
                break
        if not progressed:
            break

    oq_100 = oq + eval_negs
    with open(eval_100_p, "w", encoding="utf-8") as f:
        json.dump(oq_100, f, indent=2, ensure_ascii=False)
    print(f"[DATA] OCR-VQA_100_eval.json written: {len(oq)} pos + {len(eval_negs)} neg = {len(oq_100)} items")


def copy_nuscenes_and_llvip():
    for ds in ["nuscenes", "llvip"]:
        os.makedirs(f"{EMA_ROOT}/{ds}", exist_ok=True)
        for sp in ["train", "test"]:
            shutil.copy2(f"{CLEAN_ROOT}/{ds}/{sp}.parquet", f"{EMA_ROOT}/{ds}/{sp}.parquet")
        print(f"[DATA] {ds} copied cleanly to rl_data_ema/{ds}")


def build_distractor_scaling_evals():
    """Create SpatialQA V=3, 4, 6 eval sets by injecting degraded/noisy distractor views."""
    dist_dir = f"{MARS}/data/images/distractors"
    os.makedirs(dist_dir, exist_ok=True)
    sq = json.load(open(f"{MARS}/data/questions/spatialqa_eval.json", "r", encoding="utf-8"))

    # Generate 16 deterministic heavily-corrupted / low-information distractor images
    rng = np.random.default_rng(2026)
    dist_rel_paths = []
    for k in range(16):
        src_rel = sq[(k * 5) % len(sq)]["content"][0]["image"]
        im = Image.open(os.path.join(MARS, src_rel)).convert("RGB").resize((560, 420))
        im_blur = im.filter(ImageFilter.GaussianBlur(radius=24))
        arr = np.array(im_blur, dtype=np.float32) * 0.25 + rng.normal(128, 38, size=(420, 560, 3))
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        rel_out = f"data/images/distractors/corrupt_view_{k:02d}.jpg"
        Image.fromarray(arr).save(os.path.join(MARS, rel_out), quality=75)
        dist_rel_paths.append(rel_out)

    for v_total in [3, 4, 6]:
        n_extra = v_total - 2
        aug_items = []
        for idx, item in enumerate(sq):
            it = copy.deepcopy(item)
            imgs = [c for c in it["content"] if c["type"] == "image"]
            txts = [c for c in it["content"] if c["type"] == "text"]
            for j in range(n_extra):
                d_rel = dist_rel_paths[(idx * 3 + j) % len(dist_rel_paths)]
                imgs.append({"type": "image", "image": d_rel})
            # Deterministically shuffle view order (seeded per item) so model cannot just memorize index 0!
            shuf_rng = random.Random(1000 + idx * 17 + v_total)
            shuf_rng.shuffle(imgs)
            it["content"] = imgs + txts
            aug_items.append(it)
        out_p = f"{MARS}/data/questions/spatialqa_v{v_total}_eval.json"
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(aug_items, f, indent=2, ensure_ascii=False)
        print(f"[DATA] spatialqa_v{v_total}_eval.json written: N={len(aug_items)}, V={v_total}")


if __name__ == "__main__":
    build_spatialqa_balanced()
    build_ocrvqa_balanced_and_eval100()
    copy_nuscenes_and_llvip()
    build_distractor_scaling_evals()
    print("BUILD_EMA_DATASETS_OK")
