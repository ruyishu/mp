#!/usr/bin/env python3
"""Fast vLLM batch evaluator for MARS benchmarks (100% compatible with MARS evaluation/eval_qwen.py)."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARN")

from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from verl.utils.dataset.vision_utils import process_image


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--question_path", type=str, required=True)
    p.add_argument("--output_path", type=str, required=True)
    p.add_argument("--pred_type", type=str, required=True, choices=["grounding", "vqa"])
    p.add_argument("--miou_threshold", type=float, default=0.5)
    p.add_argument("--max_pixels", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.82)
    p.add_argument("--chunk_size", type=int, default=256)
    return p.parse_args()


def main():
    args = parse_args()
    mars_dir = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/MARS"
    os.chdir(mars_dir)

    if args.max_pixels > 0:
        os.environ["MAX_PIXELS"] = str(args.max_pixels)

    messages = json.load(open(args.question_path, "r", encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    max_imgs = max(
        sum(1 for c in m.get("content", []) if c.get("type") == "image")
        for m in messages
    )

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=16384,
        max_num_batched_tokens=16384,
        enable_chunked_prefill=True,
        limit_mm_per_prompt={"image": max(1, max_imgs)},
        disable_mm_preprocessor_cache=True,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_new_tokens)

    def prep_one(m):
        chat_content = []
        pil_imgs = []
        for c in m["content"]:
            if c["type"] == "image":
                chat_content.append({"type": "image"})
                img_spec = {"path": os.path.abspath(c["image"])}
                if args.max_pixels > 0:
                    img_spec["max_pixels"] = args.max_pixels
                pil_imgs.append(process_image(img_spec))
            else:
                chat_content.append(c)
        chat_msg = [{"role": m.get("role", "user"), "content": chat_content}]
        prompt_str = processor.apply_chat_template(
            chat_msg, tokenize=False, add_generation_prompt=True
        )
        return {"prompt": prompt_str, "multi_modal_data": {"image": pil_imgs}}

    output_data = []
    for start in range(0, len(messages), args.chunk_size):
        sub_msgs = messages[start : start + args.chunk_size]
        with ThreadPoolExecutor(max_workers=16) as pool:
            vllm_inputs = list(pool.map(prep_one, sub_msgs))
        outputs = llm.generate(vllm_inputs, sampling_params=sp, use_tqdm=True)
        for m, out in zip(sub_msgs, outputs):
            output_data.append({"content": [out.outputs[0].text], "ground_truth": m.get("ground_truth")})
        del vllm_inputs

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    r = subprocess.run(
        [
            sys.executable,
            os.path.join(mars_dir, "evaluation/eval_qwen.py"),
            "--data_path",
            args.output_path,
            "--pred_type",
            args.pred_type,
            "--miou_threshold",
            str(args.miou_threshold),
        ],
        capture_output=True,
        text=True,
    )
    print("=== OFFICIAL eval_qwen.py ===")
    print(r.stdout)
    if r.stderr:
        print(r.stderr[-500:])

    if args.pred_type == "grounding":
        sys.path.insert(0, os.path.join(mars_dir, "evaluation"))
        from eval_qwen import compute_miou, extract_bbox
        import re

        ans_pat = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
        json_pat = re.compile(r"```json\s*([\s\S]*?)\s*```")
        all_miou, all_hit = 0.0, 0
        for item in output_data:
            pred_txt = item["content"][0]
            gt = item["ground_truth"]
            m_ans = ans_pat.search(pred_txt)
            sub = m_ans.group(1).strip() if m_ans else pred_txt
            m_js = json_pat.search(sub)
            sub2 = m_js.group(1).strip() if m_js else sub
            boxes = extract_bbox(sub2)
            miou = compute_miou(gt, boxes) if boxes else 0.0
            all_miou += miou
            if miou > args.miou_threshold:
                all_hit += 1
        n = len(output_data)
        print(
            f"=== ALL-SAMPLE GROUNDING (N={n}) ===\n"
            f"All_Samples_Acc@{args.miou_threshold}: {100.0 * all_hit / n:.2f}%\n"
            f"All_Samples_Avg_mIoU: {all_miou / n:.4f}"
        )


if __name__ == "__main__":
    main()
