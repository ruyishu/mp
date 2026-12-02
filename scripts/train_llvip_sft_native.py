#!/usr/bin/env python3
"""
Trains native-resolution (1280x1024, max_pixels=0) CoT-SFT checkpoint specifically for LLVIP Grounding:
  mp/runs_ema/cot_sft_llvip/hf_model
Fixes the bbox coordinate scaling mismatch caused by downscaling 1280x1024 images to max_pixels=602112 during SFT.
"""
import json
import os
import random
import shutil
import sys
import time

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.pop("MAX_PIXELS", None)

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, get_cosine_schedule_with_warmup

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
BASE_MODEL = f"{MP}/models/Qwen2.5-VL-3B-Instruct"
SFT_JSONL = f"{MP}/runs_ema/cot_sft/cot_sft_verified.jsonl"
OUT_DIR = f"{MP}/runs_ema/cot_sft_llvip"
HF_OUT = f"{OUT_DIR}/hf_model"


class NativeLLVIPCoTDataset(Dataset):
    def __init__(self, path):
        rng = random.Random(42)
        llvip_rows = []
        vqa_rows = []
        for line in open(path, "r", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("ds") == "llvip":
                llvip_rows.append(r)
            else:
                vqa_rows.append(r)
        rng.shuffle(vqa_rows)
        # Mix 420 native-res LLVIP grounding traces + 120 VQA traces for general CoT stability
        self.rows = llvip_rows + vqa_rows[:120]
        rng.shuffle(self.rows)
        print(f"[LLVIP-SFT] Loaded {len(llvip_rows)} native LLVIP + {min(120, len(vqa_rows))} VQA = {len(self.rows)} rows", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def main():
    if os.path.exists(os.path.join(HF_OUT, "model.safetensors.index.json")) or os.path.exists(os.path.join(HF_OUT, "model.safetensors")):
        print(f"[LLVIP-SFT] Native CoT-SFT model already exists at {HF_OUT}", flush=True)
        return

    sys.path.insert(0, MARS)
    from verl.utils.dataset.vision_utils import process_image

    os.makedirs(OUT_DIR, exist_ok=True)
    processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )
    if hasattr(model, "visual"):
        for p in model.visual.parameters():
            p.requires_grad = False

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.train()

    ds = NativeLLVIPCoTDataset(SFT_JSONL)

    def collate_fn(batch):
        texts, all_imgs, prompt_lens = [], [], []
        for item in batch:
            dname = item["ds"]
            ims = []
            for p in item["images"]:
                if dname == "llvip":
                    # CRITICAL: NO max_pixels downscaling so 1280x1024 matches bbox_2d pixel grid 100%!
                    ims.append(process_image({"path": p}))
                else:
                    ims.append(process_image({"path": p, "max_pixels": 401408 if dname == "nuscenes" else 501760}))
            u_content = [{"type": "image"} for _ in ims] + [{"type": "text", "text": item["user_text"]}]
            p_only = processor.apply_chat_template([{"role": "user", "content": u_content}], tokenize=False, add_generation_prompt=True)
            full_s = processor.apply_chat_template(
                [{"role": "user", "content": u_content}, {"role": "assistant", "content": item["assistant_text"]}],
                tokenize=False,
                add_generation_prompt=False,
            )
            p_in = processor(text=[p_only], images=ims, return_tensors="pt")
            prompt_lens.append(p_in["input_ids"].shape[1])
            texts.append(full_s)
            all_imgs.extend(ims)
        enc = processor(text=texts, images=all_imgs, padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        for i, plen in enumerate(prompt_lens):
            non_pad = (enc["attention_mask"][i] == 1).nonzero(as_tuple=True)[0]
            if len(non_pad) > 0:
                start_i = int(non_pad[0].item())
                labels[i, : start_i + plen] = -100
            labels[i, enc["attention_mask"][i] == 0] = -100
        enc["labels"] = labels
        return enc

    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=4, collate_fn=collate_fn)
    grad_accum = 16
    epochs = 1
    total_updates = max(1, (len(loader) * epochs + grad_accum - 1) // grad_accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-5, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=min(6, total_updates // 4), num_training_steps=total_updates)

    step_cnt = 0
    t0 = time.time()
    opt.zero_grad()
    losses = []
    for b_idx, batch in enumerate(loader):
        batch = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        out = model(**batch)
        loss = out.loss / grad_accum
        loss.backward()
        losses.append(float(out.loss.item()))
        if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step_cnt += 1
            if step_cnt % 8 == 0 or step_cnt == total_updates:
                print(f"[LLVIP-SFT] step={step_cnt}/{total_updates} loss={sum(losses[-16:])/len(losses[-16:]):.4f} elapsed={(time.time()-t0)/60:.1f}m", flush=True)

    print("[LLVIP-SFT] Merging LoRA into standalone HuggingFace checkpoint...", flush=True)
    merged = model.merge_and_unload()
    shutil.rmtree(HF_OUT, ignore_errors=True)
    os.makedirs(HF_OUT, exist_ok=True)
    merged.save_pretrained(HF_OUT, safe_serialization=True)
    processor.save_pretrained(HF_OUT)
    for fn in ["preprocessor_config.json", "chat_template.json", "generation_config.json"]:
        src = os.path.join(BASE_MODEL, fn)
        dst = os.path.join(HF_OUT, fn)
        if os.path.isfile(src) and not os.path.isfile(dst):
            shutil.copy2(src, dst)
    print(f"[LLVIP-SFT] Saved native-res merged model to {HF_OUT} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
