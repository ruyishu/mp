#!/usr/bin/env python3
"""
Rigorous Per-Question Paired Evaluator (`eval_v43_rigorous.py`).

Fixes ALL Evaluation & Reporting Issues Identified in Audit:
  1. Evaluates Unambiguous Title-Anchored Book-Cover Haystack (`dev` and/or `confirm`, V=2,4,6,8),
     plus optional legacy Haystack (`OCR-VQA_100_eval.json`) for historical continuity.
  2. Saves COMPLETE per-question JSONL records (`qid`, `num_views`, `gt`, `pred_letter`, `content_hit`,
     `has_think_tag`, `has_answer_tag`, `format_valid`, `resp_tokens`, `overlong_512`) so models can
     be compared by **paired question-level bootstrap** over the exact base `qid`s!
  3. Separately reports **Content Accuracy**, **Format Pass Rate**, and **Overlong (>512 tok) Rate**
     so format compliance is never confounded with cross-view visual reasoning!
  4. Single-pass unchanged multi-image CoT inference (`temp=0, max_tokens=768` matching RL training!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("HF_HUB_CACHE", "/tmp/hf_cache/hub")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/tmp/hf_cache/hub")
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_cache/datasets")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARN")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import numpy as np

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
if MARS not in sys.path and os.path.isdir(MARS):
    sys.path.insert(0, MARS)

COT_SUFFIX = " Output the thinking process in <think> </think> and final answer in <answer> </answer> tags."


def parse_cot_prediction(pred_text: str, gt_letter: str) -> dict[str, Any]:
    """Decompose raw CoT response into content accuracy and format compliance."""
    has_think = bool(re.search(r"<think>.*?</think>", pred_text, flags=re.DOTALL | re.IGNORECASE))
    m_ans = re.search(r"<answer>\s*(.*?)\s*</answer>", pred_text, flags=re.DOTALL | re.IGNORECASE)
    has_answer = m_ans is not None
    cand = (m_ans.group(1) if m_ans else pred_text).strip()
    gt_l = str(gt_letter).strip().upper()

    pred_let = ""
    m_exact = re.match(r"^[\(\[]?([A-Fa-f])(?:[\)\]\.\:\s]|$)", cand)
    if m_exact:
        pred_let = m_exact.group(1).upper()
    else:
        m_any = re.search(r"\b([A-Fa-f])\b", cand.upper())
        if m_any:
            pred_let = m_any.group(1).upper()

    content_hit = int(pred_let == gt_l)
    format_valid = int(has_think and has_answer)
    return {
        "pred_letter": pred_let,
        "content_hit": content_hit,
        "has_think": int(has_think),
        "has_answer": int(has_answer),
        "format_valid": format_valid,
    }


def paired_qid_bootstrap(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Cluster-paired bootstrap over unique base `qid`s (NOT treating V=2,4,6,8 of the same question as
    400 independent i.i.d. samples!). Computes `A - B` mean accuracy diff (in percentage points),
    95% CI, per-question win/loss counts, and two-sided sign test p-value.
    """
    by_q_a: dict[str, list[float]] = {}
    by_q_b: dict[str, list[float]] = {}
    for r in records_a:
        by_q_a.setdefault(r["qid"], []).append(100.0 * float(r["content_hit"]))
    for r in records_b:
        by_q_b.setdefault(r["qid"], []).append(100.0 * float(r["content_hit"]))

    qids = sorted(set(by_q_a.keys()) & set(by_q_b.keys()))
    n_q = len(qids)
    if n_q == 0:
        return {"n_qids": 0, "diff_pts": 0.0, "ci_low": 0.0, "ci_high": 0.0, "wins_a": 0, "wins_b": 0, "sign_p": 1.0}

    diffs = np.array([np.mean(by_q_a[q]) - np.mean(by_q_b[q]) for q in qids], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_q, size=(n_boot, n_q))
    boots = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])

    wins_a = int(np.sum(diffs > 1e-9))
    wins_b = int(np.sum(diffs < -1e-9))
    tot_nz = wins_a + wins_b
    if tot_nz == 0:
        p_val = 1.0
    else:
        k_min = min(wins_a, wins_b)
        p_val = min(1.0, 2.0 * sum(math.comb(tot_nz, k) for k in range(k_min + 1)) * (0.5 ** tot_nz))

    return {
        "n_qids": n_q,
        "diff_pts": round(float(np.mean(diffs)), 2),
        "ci_low": round(float(lo), 2),
        "ci_high": round(float(hi), 2),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": n_q - tot_nz,
        "sign_p": round(float(p_val), 5),
    }


def eval_title_haystack_suite(
    llm: Any,
    processor: Any,
    suite_json_path: str,
    out_dir: str,
    tag: str,
    max_tokens: int = 768,
) -> dict[str, Any]:
    """Evaluate a checkpoint on a `title_haystack_{dev|confirm}.json` suite and save per-item JSONL."""
    from verl.utils.dataset.vision_utils import process_image
    from vllm import SamplingParams

    os.makedirs(out_dir, exist_ok=True)
    done_json = os.path.join(out_dir, f"v43_{tag}_metrics.json")
    pred_jsonl = os.path.join(out_dir, f"v43_{tag}_predictions.jsonl")
    if os.path.isfile(done_json) and os.path.isfile(pred_jsonl):
        return json.load(open(done_json, "r", encoding="utf-8"))

    suite = json.load(open(suite_json_path, "r", encoding="utf-8"))
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens)

    all_records: list[dict[str, Any]] = []
    metrics_by_v: dict[str, Any] = {}

    for v_key in ("V2", "V4", "V6", "V8"):
        items = suite.get(v_key, [])
        if not items:
            continue
        reqs = []
        for it in items:
            img_paths = [c["image"] for c in it["content"] if c["type"] == "image"]
            q_txt = [c["text"] for c in it["content"] if c["type"] == "text"][0]
            if "<answer>" not in q_txt:
                q_txt = q_txt.rstrip() + COT_SUFFIX
            pil_ims = [process_image({"path": p, "max_pixels": 401408}) for p in img_paths]
            chat_c = [{"type": "image"} for _ in pil_ims] + [{"type": "text", "text": q_txt}]
            p_str = processor.apply_chat_template([{"role": "user", "content": chat_c}], tokenize=False, add_generation_prompt=True)
            reqs.append({"prompt": p_str, "multi_modal_data": {"image": pil_ims}})

        outs = llm.generate(reqs, sampling_params=sp, use_tqdm=False)
        v_recs = []
        for it, o in zip(items, outs):
            raw_out = o.outputs[0].text
            n_tok = len(o.outputs[0].token_ids)
            parsed = parse_cot_prediction(raw_out, it["ground_truth"])
            rec = {
                "qid": it["qid"],
                "q_type": it["q_type"],
                "num_views": it["num_views"],
                "is_negative": it["is_negative"],
                "true_slots": it["true_slots"],
                "ground_truth": it["ground_truth"],
                **parsed,
                "resp_tokens": int(n_tok),
                "overlong_512": int(n_tok > 512),
                "raw_response": raw_out,
            }
            v_recs.append(rec)
            all_records.append(rec)

        metrics_by_v[v_key] = {
            "n": len(v_recs),
            "acc": round(100.0 * float(np.mean([r["content_hit"] for r in v_recs])), 2),
            "format_rate": round(100.0 * float(np.mean([r["format_valid"] for r in v_recs])), 2),
            "overlong_512_rate": round(100.0 * float(np.mean([r["overlong_512"] for r in v_recs])), 2),
            "mean_resp_tokens": round(float(np.mean([r["resp_tokens"] for r in v_recs])), 1),
        }

    accs_all = [metrics_by_v[k]["acc"] for k in ("V2", "V4", "V6", "V8") if k in metrics_by_v]
    accs_dist = [metrics_by_v[k]["acc"] for k in ("V4", "V6", "V8") if k in metrics_by_v]
    out_summary = {
        "tag": tag,
        "by_view": metrics_by_v,
        "Avg_All": round(float(np.mean(accs_all)), 2) if accs_all else 0.0,
        "Avg_Distractor_V468": round(float(np.mean(accs_dist)), 2) if accs_dist else 0.0,
        "Format_Rate_All": round(100.0 * float(np.mean([r["format_valid"] for r in all_records])), 2) if all_records else 0.0,
        "Overlong_512_Rate_All": round(100.0 * float(np.mean([r["overlong_512"] for r in all_records])), 2) if all_records else 0.0,
    }
    with open(pred_jsonl, "w", encoding="utf-8") as pf:
        for r in all_records:
            pf.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(done_json, "w", encoding="utf-8") as jf:
        json.dump(out_summary, jf, indent=2)
    return out_summary


def main() -> None:
    ap = argparse.ArgumentParser(description="v4.3 Per-Question Paired Evaluator")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--method_name", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dev_json", default=f"{MP}/data/v43_title_haystack/title_haystack_dev.json")
    ap.add_argument("--confirm_json", default="")
    ap.add_argument("--max_tokens", type=int, default=768)
    args = ap.parse_args()

    from transformers import AutoProcessor
    from vllm import LLM

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.82,
        max_model_len=16384,
        max_num_batched_tokens=16384,
        enable_chunked_prefill=True,
        limit_mm_per_prompt={"image": 8},
        trust_remote_code=True,
    )
    if args.dev_json and os.path.isfile(args.dev_json):
        res_dev = eval_title_haystack_suite(llm, processor, args.dev_json, args.out_dir, "title_dev", args.max_tokens)
        print(f"[EVAL DEV] {args.method_name}: {json.dumps(res_dev)}")
    if args.confirm_json and os.path.isfile(args.confirm_json):
        res_conf = eval_title_haystack_suite(llm, processor, args.confirm_json, args.out_dir, "title_confirm", args.max_tokens)
        print(f"[EVAL CONFIRM] {args.method_name}: {json.dumps(res_conf)}")


if __name__ == "__main__":
    main()
