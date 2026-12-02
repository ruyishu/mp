#!/usr/bin/env python3
"""
Rigorous MARS Evaluator (Multi + Union + Per-Source Mono metrics).
- Strictly fixes official eval_qwen.py bugs:
  1) Grounding denominator is ALWAYS full test set size N (never skips failed format items).
  2) VQA extracts <answer>...</answer> when present (or full response for Base models without tags),
     and uses strict option-letter / word-boundary matching (never matches article 'a' in prose as choice 'A').
  3) Computes BOTH 'Multi' (joint multi-source input) and 'Union' (best across individual mono-source inputs,
     each single source duplicated K times to match prompt <image> count, per MARS Section 4.1 & Appendix B.1),
     plus individual Source_0 / Source_1 scores (matching Paper Table 33).
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARN")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from verl.utils.dataset.vision_utils import process_image
from verl.utils.reward_score.vqa import extract_answer_content, match_vqa_answer

COT_SUFFIX_VQA = " Output the thinking process in <think> </think> and final answer in <answer> </answer> tags."
COT_SUFFIX_GRD = (
    ' Output the thinking process in <think> </think> and final answer in <answer> </answer> tags.'
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--question_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--pred_type", type=str, required=True, choices=["grounding", "vqa"])
    p.add_argument("--miou_threshold", type=float, default=0.5)
    p.add_argument("--max_pixels", type=int, default=1003520)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--append_cot_prompt", action="store_true")
    p.add_argument("--skip_union", action="store_true")
    p.add_argument("--chunk_size", type=int, default=256)
    return p.parse_args()


def score_one_vqa(pred_text: str, gt_raw: str) -> float:
    ans = extract_answer_content(pred_text)
    candidate = ans if ans is not None else pred_text
    return 1.0 if match_vqa_answer(candidate, str(gt_raw)) else 0.0


def score_one_grounding(pred_text: str, gt_boxes, threshold: float, compute_miou_fn, extract_bbox_fn):
    ans = extract_answer_content(pred_text)
    sub = ans if ans is not None else pred_text
    m_js = re.search(r"```json\s*([\s\S]*?)\s*```", sub)
    sub2 = m_js.group(1).strip() if m_js else sub
    boxes = extract_bbox_fn(sub2)
    miou = float(compute_miou_fn(gt_boxes, boxes)) if boxes else 0.0
    hit = 1.0 if miou > threshold else 0.0
    return hit, miou


def main():
    args = parse_args()
    mars_dir = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/MARS"
    os.chdir(mars_dir)
    sys.path.insert(0, os.path.join(mars_dir, "evaluation"))
    from eval_qwen import compute_miou, extract_bbox

    if args.max_pixels > 0:
        os.environ["MAX_PIXELS"] = str(args.max_pixels)
    else:
        os.environ.pop("MAX_PIXELS", None)

    messages = json.load(open(args.question_path, "r", encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    num_sources = max(sum(1 for c in m.get("content", []) if c.get("type") == "image") for m in messages)

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.82,
        max_model_len=16384,
        max_num_batched_tokens=16384,
        enable_chunked_prefill=True,
        limit_mm_per_prompt={"image": max(1, num_sources)},
        disable_mm_preprocessor_cache=False,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_new_tokens)

    def load_msg_imgs_and_prompt(m):
        chat_content = []
        pil_imgs = []
        for c in m["content"]:
            if c["type"] == "image":
                chat_content.append({"type": "image"})
                spec = {"path": os.path.abspath(c["image"])}
                if args.max_pixels > 0:
                    spec["max_pixels"] = args.max_pixels
                pil_imgs.append(process_image(spec))
            else:
                txt = c["text"]
                if args.append_cot_prompt and "<answer>" not in txt:
                    txt = txt.rstrip() + (COT_SUFFIX_GRD if args.pred_type == "grounding" else COT_SUFFIX_VQA)
                chat_content.append({"type": "text", "text": txt})
        chat_msg = [{"role": m.get("role", "user"), "content": chat_content}]
        prompt_str = processor.apply_chat_template(chat_msg, tokenize=False, add_generation_prompt=True)
        return prompt_str, pil_imgs

    n_total = len(messages)
    multi_preds = []
    mono_preds_by_src = [[] for _ in range(num_sources)]

    for start in range(0, n_total, args.chunk_size):
        sub_msgs = messages[start : start + args.chunk_size]
        with ThreadPoolExecutor(max_workers=16) as pool:
            loaded = list(pool.map(load_msg_imgs_and_prompt, sub_msgs))

        # 1) Multi-source batch
        multi_batch = [{"prompt": p_str, "multi_modal_data": {"image": ims}} for p_str, ims in loaded]
        outs = llm.generate(multi_batch, sampling_params=sp, use_tqdm=True)
        multi_preds.extend(o.outputs[0].text for o in outs)

        # 2) Mono-source batches (for Union metric)
        if not args.skip_union:
            for src_idx in range(num_sources):
                mono_batch = [
                    {"prompt": p_str, "multi_modal_data": {"image": [ims[min(src_idx, len(ims) - 1)]] * len(ims)}}
                    for p_str, ims in loaded
                ]
                m_outs = llm.generate(mono_batch, sampling_params=sp, use_tqdm=True)
                mono_preds_by_src[src_idx].extend(o.outputs[0].text for o in m_outs)

        del loaded

    # Compute rigorous metrics
    os.makedirs(args.output_dir, exist_ok=True)
    records = []
    multi_acc_sum, multi_miou_sum = 0.0, 0.0
    union_acc_sum, union_miou_sum = 0.0, 0.0
    src_acc_sums = [0.0] * num_sources
    src_miou_sums = [0.0] * num_sources

    for i, m in enumerate(messages):
        gt = m.get("ground_truth")
        mp = multi_preds[i]
        if args.pred_type == "vqa":
            m_hit = score_one_vqa(mp, gt)
            m_iou = None
            s_hits = [score_one_vqa(mono_preds_by_src[s][i], gt) for s in range(num_sources)] if not args.skip_union else []
            s_ious = []
            u_hit = max(s_hits) if s_hits else None
            u_iou = None
        else:
            m_hit, m_iou = score_one_grounding(mp, gt, args.miou_threshold, compute_miou, extract_bbox)
            s_pairs = [
                score_one_grounding(mono_preds_by_src[s][i], gt, args.miou_threshold, compute_miou, extract_bbox)
                for s in range(num_sources)
            ] if not args.skip_union else []
            s_hits = [x[0] for x in s_pairs]
            s_ious = [x[1] for x in s_pairs]
            u_hit = max(s_hits) if s_hits else None
            u_iou = max(s_ious) if s_ious else None

        multi_acc_sum += m_hit
        if m_iou is not None:
            multi_miou_sum += m_iou
        if u_hit is not None:
            union_acc_sum += u_hit
        if u_iou is not None:
            union_miou_sum += u_iou
        for s in range(len(s_hits)):
            src_acc_sums[s] += s_hits[s]
            if s_ious:
                src_miou_sums[s] += s_ious[s]

        records.append({
            "ground_truth": gt,
            "multi_pred": mp,
            "multi_hit": m_hit,
            "multi_miou": m_iou,
            "mono_preds": [mono_preds_by_src[s][i] for s in range(num_sources)] if not args.skip_union else [],
            "mono_hits": s_hits,
        })

    metrics = {
        "n_samples": n_total,
        "num_sources": num_sources,
        "multi_acc": round(100.0 * multi_acc_sum / n_total, 2),
        "union_acc": round(100.0 * union_acc_sum / n_total, 2) if not args.skip_union else None,
        "mono_source_accs": [round(100.0 * x / n_total, 2) for x in src_acc_sums] if not args.skip_union else [],
    }
    if args.pred_type == "grounding":
        metrics["multi_miou"] = round(100.0 * multi_miou_sum / n_total, 2)
        metrics["union_miou"] = round(100.0 * union_miou_sum / n_total, 2) if not args.skip_union else None
        metrics["mono_source_mious"] = [round(100.0 * x / n_total, 2) for x in src_miou_sums] if not args.skip_union else []

    with open(os.path.join(args.output_dir, f"pred_{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.output_dir, f"metrics_{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("RIGOROUS_METRICS_JSON:" + json.dumps(metrics))


if __name__ == "__main__":
    main()
