#!/usr/bin/env python3
"""
Zero-Training 20-Minute View-Pruning Ceiling & Unsupervised Routing Diagnostic.

Answers two strict go/no-go questions WITHOUT multiple-testing ("Union") inflation:
  Q1 (De-biased Oracle Ceiling): If we feed ONLY truly informative view(s) in a SINGLE pass
     (keeping all cameras on global-negative 'no/0' questions so empty cameras cannot cheat!),
     does accuracy genuinely jump >= +6% (e.g., >=86% on nuScenes, +8% on LLVIP/Haystack)?
  Q2 (Realistic Zero-GT Unsupervised Selection): Using ONLY unsupervised intra-view cluster
     compactness x answer confidence (m=3 samples/view, ZERO ground-truth labels!), does a 3B
     model keep the right views and gain points, or mis-prune key views and lose points?

Evaluates 3 scenarios where redundant/blind views physically exist:
  1) nuScenes (6 street-view cameras, 100 test items)
  2) LLVIP (Native 1280x1024 RGB + Thermal Infrared pedestrian grounding, 400 stratified items)
  3) Haystack OCR-VQA_100 (V=8: 2 target views + 6 injected distractor views)
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import re
import sys

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARN")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import numpy as np
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
sys.path.insert(0, MARS)
from verl.trainer.ppo.evidential_anchor import compute_unsupervised_consistency, _extract_bboxes_simple
from verl.utils.dataset.vision_utils import process_image
from verl.utils.reward_score.grounding import iou_reward as grounding_iou_reward
from verl.utils.reward_score.vqa import extract_answer_content, match_vqa_answer

COT_SUFFIX = " Output the thinking process in <think> </think> and final answer in <answer> </answer> tags."
ABSENCE_ANSWERS = {"no", "0", "zero", "none", "nothing", "nobody", "not visible", "unknown", "false"}


def score_vqa(pred_text: str, gt: str) -> float:
    ans = extract_answer_content(pred_text)
    cand = ans if ans is not None else pred_text
    return 1.0 if match_vqa_answer(cand, str(gt)) else 0.0


def mean_ans_conf(out_obj) -> float:
    lps = out_obj.logprobs or []
    if not lps:
        return 0.5
    vals = []
    for step_d in lps[-12:]:
        if step_d:
            vals.append(max(v.logprob for v in step_d.values()))
    return float(np.exp(np.clip(np.mean(vals), -4.0, 0.0))) if vals else 0.5


def make_req(processor, pil_ims, q_txt: str):
    chat_c = [{"type": "image"} for _ in pil_ims] + [{"type": "text", "text": q_txt}]
    p_str = processor.apply_chat_template([{"role": "user", "content": chat_c}], tokenize=False, add_generation_prompt=True)
    return {"prompt": p_str, "multi_modal_data": {"image": pil_ims}}


def run_nuscenes_diagnostic(llm: LLM, processor, out_dir: str) -> dict:
    os.chdir(MARS)
    msgs = json.load(open(f"{MARS}/data/questions/nuscenes_eval.json", encoding="utf-8"))
    sp_greedy = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=512)
    sp_sample = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=384, n=3, logprobs=1)

    all_ims, q_txts, gts = [], [], []
    for m in msgs:
        paths = [os.path.abspath(c["image"]) for c in m["content"] if c["type"] == "image"]
        ims = [process_image({"path": p, "max_pixels": 602112}) for p in paths]
        q = [c["text"] for c in m["content"] if c["type"] == "text"][0].rstrip()
        if "<answer>" not in q:
            q += COT_SUFFIX
        all_ims.append(ims)
        q_txts.append(q)
        gts.append(str(m["ground_truth"]).strip())

    # 1) Full 6-camera baseline
    outs_full = llm.generate([make_req(processor, ims, q) for ims, q in zip(all_ims, q_txts)], sampling_params=sp_greedy, use_tqdm=False)
    full_hits = [score_vqa(o.outputs[0].text, g) for o, g in zip(outs_full, gts)]

    # 2) Sample m=3 per single camera (600 mono prompts -> ~35s in vLLM) for BOTH Oracle & Unsupervised scoring
    mono_reqs = []
    for ims, q in zip(all_ims, q_txts):
        for im in ims:
            mono_reqs.append(make_req(processor, [im], q))
    mono_outs = llm.generate(mono_reqs, sampling_params=sp_sample, use_tqdm=False)

    oracle_reqs, unsup_top1_reqs, unsup_top2_reqs, unsup_top3_reqs = [], [], [], []
    misprune_cnt = 0
    pos_q_cnt = 0

    for i, (ims, q, gt) in enumerate(zip(all_ims, q_txts, gts)):
        V = len(ims)
        gt_is_absence = gt.lower().strip() in ABSENCE_ANSWERS
        oracle_views = []
        unsup_scores = []

        for v in range(V):
            mo = mono_outs[i * V + v]
            texts = [o.text for o in mo.outputs]
            confs = [mean_ans_conf(o) for o in mo.outputs]
            # Greedy-like first output hit for Oracle identification on non-absence questions
            v_hits = [score_vqa(t, gt) for t in texts]
            if sum(v_hits) >= 2:  # Majority (>=2/3) genuinely solved -> not a 1-off fluke!
                oracle_views.append(v)

            gamma_v = compute_unsupervised_consistency(texts, is_grounding=False)
            c_bar = float(np.mean(confs))
            ans_list = [(extract_answer_content(t) or "").strip().lower().rstrip(".!") for t in texts]
            non_empty_ratio = sum(1 for a in ans_list if a and a not in ABSENCE_ANSWERS) / len(ans_list)
            # Discount empty-road default ("no"/"0") when ranking informative cameras
            s_v = gamma_v * c_bar * (0.08 + 0.92 * non_empty_ratio)
            unsup_scores.append((s_v, v))

        # De-biased Oracle: on global absence ("no"/"0") or multi-camera sums where no single view solved it, keep all 6!
        if gt_is_absence or not oracle_views:
            o_sel = list(range(V))
        else:
            pos_q_cnt += 1
            o_sel = oracle_views[:2]  # True informative camera(s)

        unsup_scores.sort(reverse=True)
        # If NO camera saw any positive object (max s_v < 0.12 -> global empty scene!), keep all 6 cameras
        if unsup_scores[0][0] < 0.12:
            u1_sel = list(range(V))
            u2_sel = list(range(V))
            u3_sel = list(range(V))
        else:
            u1_sel = sorted([unsup_scores[0][1]])
            u2_sel = sorted([x[1] for x in unsup_scores[:2]])
            u3_sel = sorted([x[1] for x in unsup_scores[:3]])

        if not gt_is_absence and oracle_views and not (set(oracle_views) & set(u2_sel)):
            misprune_cnt += 1

        oracle_reqs.append(make_req(processor, [ims[idx] for idx in o_sel], q))
        unsup_top1_reqs.append(make_req(processor, [ims[idx] for idx in u1_sel], q))
        unsup_top2_reqs.append(make_req(processor, [ims[idx] for idx in u2_sel], q))
        unsup_top3_reqs.append(make_req(processor, [ims[idx] for idx in u3_sel], q))

    res = {"All_6_Views": round(100.0 * sum(full_hits) / len(full_hits), 2)}
    for tag, r_list in [
        ("Debiased_Oracle_Views", oracle_reqs),
        ("Unsup_Compact_Top1", unsup_top1_reqs),
        ("Unsup_Compact_Top2", unsup_top2_reqs),
        ("Unsup_Compact_Top3", unsup_top3_reqs),
    ]:
        outs = llm.generate(r_list, sampling_params=sp_greedy, use_tqdm=False)
        hits = [score_vqa(o.outputs[0].text, g) for o, g in zip(outs, gts)]
        res[tag] = round(100.0 * sum(hits) / len(hits), 2)
    res["Top2_Misprune_Rate_on_Pos"] = round(100.0 * misprune_cnt / max(1, pos_q_cnt), 2)
    return res


def run_haystack_v8_diagnostic(llm: LLM, processor) -> dict:
    os.chdir(MARS)
    msgs = json.load(open(f"{MARS}/data/questions/OCR-VQA_100_eval.json", encoding="utf-8"))
    all_pool = sorted({os.path.abspath(c["image"]) for m in msgs for c in m["content"] if c["type"] == "image"})
    sp_greedy = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=512)
    sp_sample = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=256, n=3, logprobs=1)

    v8_reqs, oracle2_reqs, mono_reqs, all_ims_v8, q_txts, gts = [], [], [], [], [], []
    rng = random.Random(50)
    for m in msgs:
        orig = [os.path.abspath(c["image"]) for c in m["content"] if c["type"] == "image"]
        q = [c["text"] for c in m["content"] if c["type"] == "text"][0].rstrip()
        if "<answer>" not in q:
            q += COT_SUFFIX
        extra = rng.sample([p for p in all_pool if p not in orig], 8 - len(orig))
        comb = orig + extra
        rng.shuffle(comb)
        ims8 = [process_image({"path": p, "max_pixels": 401408}) for p in comb]
        ims2 = [process_image({"path": p, "max_pixels": 401408}) for p in orig]
        all_ims_v8.append(ims8)
        q_txts.append(q)
        gts.append(str(m["ground_truth"]).strip())
        v8_reqs.append(make_req(processor, ims8, q))
        oracle2_reqs.append(make_req(processor, ims2, q))
        for im in ims8:
            mono_reqs.append(make_req(processor, [im], q))

    hits_v8 = [score_vqa(o.outputs[0].text, g) for o, g in zip(llm.generate(v8_reqs, sampling_params=sp_greedy, use_tqdm=False), gts)]
    hits_o2 = [score_vqa(o.outputs[0].text, g) for o, g in zip(llm.generate(oracle2_reqs, sampling_params=sp_greedy, use_tqdm=False), gts)]

    mono_outs = llm.generate(mono_reqs, sampling_params=sp_sample, use_tqdm=False)
    top2_reqs, top3_reqs = [], []
    for i, (ims8, q) in enumerate(zip(all_ims_v8, q_txts)):
        sc = []
        for v in range(8):
            mo = mono_outs[i * 8 + v]
            texts = [o.text for o in mo.outputs]
            confs = [mean_ans_conf(o) for o in mo.outputs]
            gamma_v = compute_unsupervised_consistency(texts, is_grounding=False)
            ans_l = [(extract_answer_content(t) or "").strip().lower() for t in texts]
            # Book cover matching an option letter (not 'not the same') has higher specificity
            spec = sum(1 for a in ans_l if a and "not the same" not in a and a not in ABSENCE_ANSWERS) / len(ans_l)
            sc.append((gamma_v * float(np.mean(confs)) * (0.25 + 0.75 * spec), v))
        sc.sort(reverse=True)
        s2 = sorted([x[1] for x in sc[:2]])
        s3 = sorted([x[1] for x in sc[:3]])
        top2_reqs.append(make_req(processor, [ims8[idx] for idx in s2], q))
        top3_reqs.append(make_req(processor, [ims8[idx] for idx in s3], q))

    hits_u2 = [score_vqa(o.outputs[0].text, g) for o, g in zip(llm.generate(top2_reqs, sampling_params=sp_greedy, use_tqdm=False), gts)]
    hits_u3 = [score_vqa(o.outputs[0].text, g) for o, g in zip(llm.generate(top3_reqs, sampling_params=sp_greedy, use_tqdm=False), gts)]
    return {
        "All_8_Views": round(100.0 * sum(hits_v8) / len(hits_v8), 2),
        "Oracle_True_2_Views": round(100.0 * sum(hits_o2) / len(hits_o2), 2),
        "Unsup_Compact_Top2": round(100.0 * sum(hits_u2) / len(hits_u2), 2),
        "Unsup_Compact_Top3": round(100.0 * sum(hits_u3) / len(hits_u3), 2),
    }


def run_llvip_diagnostic(llm: LLM, processor, n_sub: int = 400) -> dict:
    os.chdir(MARS)
    msgs_all = json.load(open(f"{MARS}/data/questions/llvip_eval.json", encoding="utf-8"))
    step = max(1, len(msgs_all) // n_sub)
    msgs = msgs_all[::step][:n_sub]

    sp_greedy = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=512)
    sp_sample = SamplingParams(temperature=0.6, top_p=0.9, max_tokens=384, n=2, logprobs=1)

    both_reqs, rgb_reqs, ir_reqs, sample_reqs, gts = [], [], [], [], []
    for m in msgs:
        paths = [os.path.abspath(c["image"]) for c in m["content"] if c["type"] == "image"]
        ims = [process_image({"path": p, "max_pixels": 0}) for p in paths]
        q = [c["text"] for c in m["content"] if c["type"] == "text"][0].rstrip()
        if "<answer>" not in q:
            q += COT_SUFFIX
        both_reqs.append(make_req(processor, ims, q))
        rgb_reqs.append(make_req(processor, [ims[0]], q))
        ir_reqs.append(make_req(processor, [ims[1]], q))
        sample_reqs.append(make_req(processor, [ims[0]], q))
        sample_reqs.append(make_req(processor, [ims[1]], q))
        gts.append(m["ground_truth"])

    def eval_grd(outs_list):
        hits = []
        for o, g in zip(outs_list, gts):
            miou = float(grounding_iou_reward(o.outputs[0].text, g, None))
            hits.append((1.0 if miou >= 0.5 else 0.0, miou))
        return round(100.0 * sum(h[0] for h in hits) / len(hits), 2), round(100.0 * sum(h[1] for h in hits) / len(hits), 2)

    both_acc, both_iou = eval_grd(llm.generate(both_reqs, sampling_params=sp_greedy, use_tqdm=False))
    outs_rgb = llm.generate(rgb_reqs, sampling_params=sp_greedy, use_tqdm=False)
    outs_ir = llm.generate(ir_reqs, sampling_params=sp_greedy, use_tqdm=False)
    rgb_acc, rgb_iou = eval_grd(outs_rgb)
    ir_acc, ir_iou = eval_grd(outs_ir)

    # Unsupervised compactness selection between RGB, IR, or Both (ZERO GT!)
    s_outs = llm.generate(sample_reqs, sampling_params=sp_sample, use_tqdm=False)
    unsup_preds = []
    for i in range(len(msgs)):
        t_rgb = [o.text for o in s_outs[2 * i].outputs]
        t_ir = [o.text for o in s_outs[2 * i + 1].outputs]
        g_rgb = compute_unsupervised_consistency(t_rgb, is_grounding=True) if any(_extract_bboxes_simple(x) for x in t_rgb) else 0.0
        g_ir = compute_unsupervised_consistency(t_ir, is_grounding=True) if any(_extract_bboxes_simple(x) for x in t_ir) else 0.0
        if g_ir - g_rgb >= 0.25:
            unsup_preds.append(outs_ir[i])
        elif g_rgb - g_ir >= 0.25:
            unsup_preds.append(outs_rgb[i])
        else:
            unsup_preds.append(outs_ir[i] if g_ir >= g_rgb else outs_rgb[i])
    u_acc, u_iou = eval_grd(unsup_preds)

    return {
        "Both_RGB_plus_IR": {"acc": both_acc, "miou": both_iou},
        "RGB_Only_View0": {"acc": rgb_acc, "miou": rgb_iou},
        "Infrared_Only_View1_Oracle": {"acc": ir_acc, "miou": ir_iou},
        "Unsup_Compact_Selected_View": {"acc": u_acc, "miou": u_iou},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nuscenes_model", default=f"{MP}/runs_v3/mvc_rl_v3_nuscenes/hf_model")
    ap.add_argument("--ocr_model", default=f"{MP}/runs_v3/mvc_rl_v3_ocrvqa/hf_model")
    ap.add_argument("--llvip_model", default=f"{MP}/runs_ema/cot_sft_llvip/hf_model")
    ap.add_argument("--out_dir", default=f"{MP}/runs_v3/pruning_ceiling_diagnostic")
    ap.add_argument("--task", choices=["all", "nuscenes", "haystack", "llvip"], default="all")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    report = {"timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

    if args.task in ("all", "nuscenes"):
        proc = AutoProcessor.from_pretrained(args.nuscenes_model, trust_remote_code=True)
        llm = LLM(model=args.nuscenes_model, dtype="bfloat16", gpu_memory_utilization=0.82, max_model_len=16384, limit_mm_per_prompt={"image": 8}, trust_remote_code=True)
        report["nuscenes"] = run_nuscenes_diagnostic(llm, proc, args.out_dir)
        del llm

    if args.task in ("all", "haystack"):
        proc = AutoProcessor.from_pretrained(args.ocr_model, trust_remote_code=True)
        llm = LLM(model=args.ocr_model, dtype="bfloat16", gpu_memory_utilization=0.82, max_model_len=16384, limit_mm_per_prompt={"image": 8}, trust_remote_code=True)
        report["haystack_v8"] = run_haystack_v8_diagnostic(llm, proc)
        del llm

    if args.task in ("all", "llvip"):
        proc = AutoProcessor.from_pretrained(args.llvip_model, trust_remote_code=True)
        llm = LLM(model=args.llvip_model, dtype="bfloat16", gpu_memory_utilization=0.82, max_model_len=16384, limit_mm_per_prompt={"image": 2}, trust_remote_code=True)
        report["llvip_400"] = run_llvip_diagnostic(llm, proc, n_sub=400)
        del llm

    out_fp = os.path.join(args.out_dir, f"diagnostic_{args.task}.json")
    with open(out_fp, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
