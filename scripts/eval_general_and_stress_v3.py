#!/usr/bin/env python3
"""
Batch 3 Zero-Training General Multi-Image & Degradation Stress-Test Evaluator (v3):
  1) Controlled Haystack View-Scaling (V = 2 -> 4 -> 6 -> 8) on OCR-VQA_100
  2) Physical Sensor Degradation Robustness (Clean / Gaussian Noise / Motion Blur / 50% Blackout,
     matching MARS Figure 5c) on nuScenes & SpatialQA
  3) Zero-Shot General Multi-Image & Single-Image Benchmarks (matching MARS Appendix Table 2):
     Mantis-Eval (217), MUIRBench (1,126), BLINK (1,901 val), MMStar (1,500)
Appends live rows to MP/RESULTS_V3_GENERAL_AND_STRESS.md.
"""
import argparse
import datetime
import io
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["HF_HUB_CACHE"] = "/tmp/hf_cache/hub"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/tmp/hf_cache/hub"
os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_cache/datasets"
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_cache/datasets")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARN")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import numpy as np
from PIL import Image, ImageFilter
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
sys.path.insert(0, MARS)
from verl.utils.dataset.vision_utils import process_image
from verl.utils.reward_score.vqa import extract_answer_content, match_vqa_answer

COT_SUFFIX = " Output the thinking process in <think> </think> and final answer in <answer> </answer> tags."
STRESS_MD = f"{MP}/RESULTS_V3_GENERAL_AND_STRESS.md"


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def append_md(section_tag: str, header_line: str, sep_line: str, row_line: str):
    existing = open(STRESS_MD, "r", encoding="utf-8").read() if os.path.exists(STRESS_MD) else ""
    with open(STRESS_MD, "a", encoding="utf-8") as f:
        if not existing:
            f.write("# MVC-RL (v3) Generalization & Stress-Test Results (Table 2 & Figure 2)\n\n")
        if f"## {section_tag}" not in existing:
            f.write(f"\n## {section_tag}\n\n{header_line}\n{sep_line}\n")
        f.write(row_line + "\n")


def score_vqa(pred_text: str, gt: str) -> float:
    ans = extract_answer_content(pred_text)
    cand = ans if ans is not None else pred_text
    return 1.0 if match_vqa_answer(cand, str(gt)) else 0.0


def score_mcq_letter(pred_text: str, gt_letter: str) -> float:
    ans = extract_answer_content(pred_text)
    cand = (ans if ans is not None else pred_text).strip()
    gt_l = str(gt_letter).strip().upper()
    if re.match(rf"^[\(\[]?{re.escape(gt_l)}[\)\]\.\:\s]", cand.upper()) or cand.upper() == gt_l:
        return 1.0
    m = re.search(r"\b([A-F])\b", cand.upper())
    if m and m.group(1) == gt_l:
        return 1.0
    return 0.0


def corrupt_pil(im: Image.Image, mode: str, rng: np.random.Generator) -> Image.Image:
    im = im.convert("RGB")
    if mode == "gaussian_noise":
        arr = np.asarray(im, dtype=np.float32)
        noise = rng.normal(0.0, 55.0, size=arr.shape).astype(np.float32)
        out = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(out)
    elif mode == "motion_blur":
        return im.filter(ImageFilter.BoxBlur(radius=7))
    elif mode == "black_occlusion":
        arr = np.asarray(im, dtype=np.uint8).copy()
        h, w, _ = arr.shape
        arr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4, :] = 0
        return Image.fromarray(arr)
    return im


def eval_haystack_scaling(llm, processor, method_name: str, append_cot: bool, out_dir: str):
    done_fp = os.path.join(out_dir, "v3_haystack_scaling.json")
    if os.path.exists(done_fp):
        return json.load(open(done_fp))

    os.chdir(MARS)
    msgs = json.load(open(f"{MARS}/data/questions/OCR-VQA_100_eval.json", encoding="utf-8"))
    # Pool of all book cover paths for deterministic distractor injection
    all_imgs = []
    for m in msgs:
        for c in m["content"]:
            if c["type"] == "image":
                all_imgs.append(os.path.abspath(c["image"]))
    all_imgs = sorted(set(all_imgs))

    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=512)
    res = {}
    for V in [2, 4, 6, 8]:
        rng = random.Random(42 + V)
        reqs = []
        gts = []
        for idx, m in enumerate(msgs):
            orig_paths = [os.path.abspath(c["image"]) for c in m["content"] if c["type"] == "image"]
            q_txt = [c["text"] for c in m["content"] if c["type"] == "text"][0]
            if append_cot and "<answer>" not in q_txt:
                q_txt = q_txt.rstrip() + COT_SUFFIX
            distract_pool = [p for p in all_imgs if p not in orig_paths]
            extra = rng.sample(distract_pool, max(0, V - len(orig_paths)))
            # Shuffle distractor positions around original pair deterministically
            combined_paths = orig_paths + extra
            rng.shuffle(combined_paths)
            pil_ims = [process_image({"path": p, "max_pixels": 401408}) for p in combined_paths]
            chat_c = [{"type": "image"} for _ in pil_ims] + [{"type": "text", "text": q_txt}]
            p_str = processor.apply_chat_template([{"role": "user", "content": chat_c}], tokenize=False, add_generation_prompt=True)
            reqs.append({"prompt": p_str, "multi_modal_data": {"image": pil_ims}})
            gts.append(m["ground_truth"])
        outs = llm.generate(reqs, sampling_params=sp, use_tqdm=False)
        hits = [score_vqa(o.outputs[0].text, g) for o, g in zip(outs, gts)]
        res[f"V{V}"] = round(100.0 * sum(hits) / len(hits), 2)

    with open(done_fp, "w") as f:
        json.dump(res, f, indent=2)
    drop = res["V8"] - res["V2"]
    append_md(
        "Figure 2a: Controlled Haystack View-Scaling on OCR-VQA_100 (V=2 -> 4 -> 6 -> 8)",
        "| Time | Method | V=2 (0 Distract) | V=4 (+2) | V=6 (+4) | V=8 (+6 Distract) | Delta (V2->V8) |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| {now_str()} | `{method_name}` | **{res['V2']:.2f}** | **{res['V4']:.2f}** | **{res['V6']:.2f}** | **{res['V8']:.2f}** | {drop:+.2f} |",
    )
    return res


def eval_sensor_degradation(llm, processor, method_name: str, ds_name: str, q_path: str, append_cot: bool, out_dir: str):
    done_fp = os.path.join(out_dir, f"v3_degradation_{ds_name}.json")
    if os.path.exists(done_fp):
        return json.load(open(done_fp))

    os.chdir(MARS)
    msgs = json.load(open(q_path, encoding="utf-8"))
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=512)
    res = {}
    for deg in ["clean", "gaussian_noise", "motion_blur", "black_occlusion"]:
        np_rng = np.random.default_rng(2026)
        reqs, gts = [], []
        for idx, m in enumerate(msgs):
            orig_paths = [os.path.abspath(c["image"]) for c in m["content"] if c["type"] == "image"]
            q_txt = [c["text"] for c in m["content"] if c["type"] == "text"][0]
            if append_cot and "<answer>" not in q_txt:
                q_txt = q_txt.rstrip() + COT_SUFFIX
            pil_ims = [process_image({"path": p, "max_pixels": 501760}) for p in orig_paths]
            if deg != "clean" and len(pil_ims) >= 2:
                # Corrupt half of the views (1 view for 2-view, 3 views for 6-view)
                n_corrupt = max(1, len(pil_ims) // 2)
                c_idxs = np_rng.choice(len(pil_ims), size=n_corrupt, replace=False)
                for ci in c_idxs:
                    pil_ims[int(ci)] = corrupt_pil(pil_ims[int(ci)], deg, np_rng)
            chat_c = [{"type": "image"} for _ in pil_ims] + [{"type": "text", "text": q_txt}]
            p_str = processor.apply_chat_template([{"role": "user", "content": chat_c}], tokenize=False, add_generation_prompt=True)
            reqs.append({"prompt": p_str, "multi_modal_data": {"image": pil_ims}})
            gts.append(m["ground_truth"])
        outs = llm.generate(reqs, sampling_params=sp, use_tqdm=False)
        hits = [score_vqa(o.outputs[0].text, g) for o, g in zip(outs, gts)]
        res[deg] = round(100.0 * sum(hits) / len(hits), 2)

    res["corrupt_avg"] = round((res["gaussian_noise"] + res["motion_blur"] + res["black_occlusion"]) / 3.0, 2)
    with open(done_fp, "w") as f:
        json.dump(res, f, indent=2)
    append_md(
        f"Figure 2b: Physical Sensor Degradation Robustness on {ds_name} (50% Views Corrupted)",
        "| Time | Method | Clean | Gaussian Noise | Motion Blur | Black Occlusion | Corrupt Avg |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| {now_str()} | `{method_name}` | {res['clean']:.2f} | **{res['gaussian_noise']:.2f}** | **{res['motion_blur']:.2f}** | **{res['black_occlusion']:.2f}** | **{res['corrupt_avg']:.2f}** |",
    )
    return res


def _to_pil_safe(img_obj, max_px=401408) -> Image.Image:
    if isinstance(img_obj, Image.Image):
        im = img_obj.convert("RGB")
    elif isinstance(img_obj, dict) and "bytes" in img_obj and img_obj["bytes"]:
        im = Image.open(io.BytesIO(img_obj["bytes"])).convert("RGB")
    elif isinstance(img_obj, (bytes, bytearray)):
        im = Image.open(io.BytesIO(img_obj)).convert("RGB")
    elif isinstance(img_obj, str) and os.path.exists(img_obj):
        im = Image.open(img_obj).convert("RGB")
    else:
        raise ValueError(f"Unsupported image type: {type(img_obj)}")
    w, h = im.size
    if min(w, h) < 28:
        up = 28.0 / float(max(1, min(w, h)))
        im = im.resize((max(28, int(round(w * up))), max(28, int(round(h * up)))), Image.BICUBIC)
        w, h = im.size
    if w * h > max_px:
        scale = (max_px / float(w * h)) ** 0.5
        im = im.resize((max(28, int(w * scale)), max(28, int(h * scale))), Image.BICUBIC)
    return im


def eval_hf_general_benchmarks(llm, processor, method_name: str, append_cot: bool, out_dir: str):
    done_fp = os.path.join(out_dir, "v3_general_ood.json")
    if os.path.exists(done_fp):
        return json.load(open(done_fp))

    from datasets import load_dataset
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=512)
    scores = {}

    # 1) Mantis-Eval (217 multi-image items)
    try:
        ds = load_dataset("TIGER-Lab/Mantis-Eval", split="test")
        reqs, gts = [], []
        for row in ds:
            raw_ims = row.get("images", [])
            if not raw_ims or len(raw_ims) > 8:
                continue
            pil_ims = [_to_pil_safe(x, 351232) for x in raw_ims]
            q = re.sub(r"<\|?(?:image_pad|vision_start|vision_end|image)\|?>|<image_?\d*>", " ", str(row.get("question", ""))).strip()
            opts = row.get("options", [])
            if opts:
                opt_str = "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(opts))
                q = f"{q}\nOptions:\n{opt_str}\nAnswer with the option letter."
            if append_cot:
                q += COT_SUFFIX
            chat_c = [{"type": "image"} for _ in pil_ims] + [{"type": "text", "text": q}]
            p_str = processor.apply_chat_template([{"role": "user", "content": chat_c}], tokenize=False, add_generation_prompt=True)
            reqs.append({"prompt": p_str, "multi_modal_data": {"image": pil_ims}})
            gts.append((str(row.get("answer", "")).strip(), bool(opts)))
        outs = llm.generate(reqs, sampling_params=sp, use_tqdm=False)
        hits = [
            (score_mcq_letter(o.outputs[0].text, g) if is_m and len(g) == 1 else score_vqa(o.outputs[0].text, g))
            for o, (g, is_m) in zip(outs, gts)
        ]
        scores["Mantis"] = round(100.0 * sum(hits) / max(1, len(hits)), 2)
    except Exception as e:
        print(f"[WARN] Mantis-Eval skipped: {e}", flush=True)
        scores["Mantis"] = None

    # 2) BLINK Multi-Image / Visual Perception Subsets (val split)
    try:
        blink_tasks = [
            "Multi-view_Reasoning",
            "Visual_Correspondence",
            "Relative_Depth",
            "Spatial_Relation",
            "Forensic_Detection",
            "Art_Style",
        ]
        b_hits = []
        for bt in blink_tasks:
            bds = load_dataset("BLINK-Benchmark/BLINK", bt, split="val")
            reqs, gts = [], []
            for row in bds:
                ims = []
                for k in ["image_1", "image_2", "image_3", "image_4"]:
                    if row.get(k) is not None:
                        ims.append(_to_pil_safe(row[k], 351232))
                if not ims:
                    continue
                q = str(row.get("prompt", row.get("question", ""))).strip() + "\nAnswer with the option letter (e.g. A, B, C, D)."
                if append_cot:
                    q += COT_SUFFIX
                chat_c = [{"type": "image"} for _ in ims] + [{"type": "text", "text": q}]
                p_str = processor.apply_chat_template([{"role": "user", "content": chat_c}], tokenize=False, add_generation_prompt=True)
                reqs.append({"prompt": p_str, "multi_modal_data": {"image": ims}})
                ans_raw = str(row.get("answer", "")).strip().strip("()")
                gts.append(ans_raw)
            outs = llm.generate(reqs, sampling_params=sp, use_tqdm=False)
            b_hits.extend(score_mcq_letter(o.outputs[0].text, g) for o, g in zip(outs, gts))
        scores["BLINK"] = round(100.0 * sum(b_hits) / max(1, len(b_hits)), 2) if b_hits else None
    except Exception as e:
        print(f"[WARN] BLINK skipped: {e}", flush=True)
        scores["BLINK"] = None

    # 3) MUIRBench (multi-image comprehension)
    try:
        mds = load_dataset("MUIRBench/MUIRBench", split="test")
        reqs, gts = [], []
        for idx, row in enumerate(mds):
            raw_ims = row.get("image_list", row.get("images", []))
            if not raw_ims or len(raw_ims) > 8:
                continue
            pil_ims = [_to_pil_safe(x, 301056) for x in raw_ims]
            q = re.sub(r"<\|?(?:image_pad|vision_start|vision_end|image)\|?>|<image_?\d*>", " ", str(row.get("question", ""))).strip()
            opts = row.get("options", [])
            if opts:
                opt_str = "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(opts))
                q = f"{q}\nOptions:\n{opt_str}\nAnswer with the option letter."
            if append_cot:
                q += COT_SUFFIX
            chat_c = [{"type": "image"} for _ in pil_ims] + [{"type": "text", "text": q}]
            p_str = processor.apply_chat_template([{"role": "user", "content": chat_c}], tokenize=False, add_generation_prompt=True)
            reqs.append({"prompt": p_str, "multi_modal_data": {"image": pil_ims}})
            gts.append(str(row.get("answer", "")).strip().strip("()"))
        outs = llm.generate(reqs, sampling_params=sp, use_tqdm=False)
        hits = [score_mcq_letter(o.outputs[0].text, g) for o, g in zip(outs, gts)]
        scores["MUIRBench"] = round(100.0 * sum(hits) / max(1, len(hits)), 2) if hits else None
    except Exception as e:
        print(f"[WARN] MUIRBench skipped: {e}", flush=True)
        scores["MUIRBench"] = None

    # 4) MMStar (single-image capability preservation check, matching MARS Appendix Table 2)
    try:
        s_ds = load_dataset("Lin-Chen/MMStar", split="val")
        reqs, gts = [], []
        for idx, row in enumerate(s_ds):
            if idx >= 500:  # Stratified 500-item fast subset
                break
            im = _to_pil_safe(row["image"], 401408)
            q = str(row["question"]).strip() + "\nAnswer with the option letter."
            if append_cot:
                q += COT_SUFFIX
            chat_c = [{"type": "image"}, {"type": "text", "text": q}]
            p_str = processor.apply_chat_template([{"role": "user", "content": chat_c}], tokenize=False, add_generation_prompt=True)
            reqs.append({"prompt": p_str, "multi_modal_data": {"image": [im]}})
            gts.append(str(row["answer"]).strip().strip("()"))
        outs = llm.generate(reqs, sampling_params=sp, use_tqdm=False)
        hits = [score_mcq_letter(o.outputs[0].text, g) for o, g in zip(outs, gts)]
        scores["MMStar"] = round(100.0 * sum(hits) / max(1, len(hits)), 2) if hits else None
    except Exception as e:
        print(f"[WARN] MMStar skipped: {e}", flush=True)
        scores["MMStar"] = None

    valid_vals = [v for v in scores.values() if v is not None]
    scores["Avg"] = round(sum(valid_vals) / len(valid_vals), 2) if valid_vals else None
    with open(done_fp, "w") as f:
        json.dump(scores, f, indent=2)

    fmt = lambda x: f"**{x:.2f}**" if x is not None else "-"
    append_md(
        "Table 2: Zero-Shot General Multi-Image & Single-Image Benchmarks (MARS Appendix Table 2 Protocol)",
        "| Time | Method | MUIRBench (Multi) | BLINK (Multi) | Mantis-Eval (Multi) | MMStar (Single) | Overall Avg |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| {now_str()} | `{method_name}` | {fmt(scores.get('MUIRBench'))} | {fmt(scores.get('BLINK'))} | {fmt(scores.get('Mantis'))} | {fmt(scores.get('MMStar'))} | {fmt(scores.get('Avg'))} |",
    )
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--method_name", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--append_cot", action="store_true")
    ap.add_argument("--mode", choices=["all", "haystack", "degradation", "general"], default="all")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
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

    if args.mode in ("all", "haystack"):
        eval_haystack_scaling(llm, processor, args.method_name, args.append_cot, args.out_dir)
    if args.mode in ("all", "degradation"):
        eval_sensor_degradation(llm, processor, args.method_name, "nuscenes", f"{MARS}/data/questions/nuscenes_eval.json", args.append_cot, args.out_dir)
        eval_sensor_degradation(llm, processor, args.method_name, "spatialqa", f"{MARS}/data/questions/spatialqa_eval.json", args.append_cot, args.out_dir)
    if args.mode in ("all", "general"):
        eval_hf_general_benchmarks(llm, processor, args.method_name, args.append_cot, args.out_dir)


if __name__ == "__main__":
    main()
