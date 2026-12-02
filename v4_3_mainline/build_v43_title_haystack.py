#!/usr/bin/env python3
"""
Unambiguous Title-Anchored Book-Cover Haystack Dataset Builder (`build_v43_title_haystack.py`).

Fixes ALL Dataset & Evaluation Ambiguity Issues Identified in Audit:
  1. Target-Unique Prompts: Every multi-image question explicitly names the exact printed cover titles
     `"<Title_X>"` and `"<Title_Y>"` of the two queried books, eliminating the ill-posed guessing ceiling
     when 2/4/6 real book-cover distractors are added!
  2. Strict Anti-Leakage Filter (`is_clean_nonleaking_title`): Rejects any cover whose extracted title
     contains ANY author/year/field candidate string from `choice_list` (so text-only guessing is impossible).
  3. Connected-Component Book/Image Isolation (`partition_connected_components`): Partitions all book
     images & pair edges via Union-Find so ZERO single image (not even 1 book cover!) is shared across
     `Train`, `Dev`, and `Confirm` (untouched blind test) splits!
  4. Counterfactual Swap Verification (`verify_swap_flips_gt`): Every multi-view sample (`V >= 4`)
     includes at least one distractor book `D1` from the same task type (`author`/`year`/`field`) whose
     ground-truth attribute value provably flips the answer if `Title_Y` is replaced by `Title_D1`!
  5. 100% Train-Test Domain Alignment: BOTH `Train` (`V=4` parquet) and `Dev` / `Confirm` (`V=2,4,6,8` JSON)
     use real clear book covers as distractors and identical title-anchored wording.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import zipfile
from typing import Any

import pandas as pd

MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
BASE_MODEL = f"{MP}/models/Qwen2.5-VL-3B-Instruct"
COT_SUFFIX = " Output the thinking process in <think> </think> and final answer in <answer> </answer> tags."


class UnionFind:
    """Disjoint-set structure for strict zero-shared-image connected-component splitting."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def partition_connected_components(
    pairs: list[dict[str, Any]],
    train_ratio: float = 0.72,
    dev_ratio: float = 0.14,
    seed: int = 2026,
) -> dict[str, list[dict[str, Any]]]:
    """
    Partition pair records into `train`, `dev`, and `confirm` such that NO single image path
    appears in more than one split (`img_set(train) & img_set(dev) == empty`, etc.).
    """
    uf = UnionFind()
    for p in pairs:
        ims = p["images"]
        for im in ims[1:]:
            uf.union(ims[0], im)

    comp_to_items: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for p in pairs:
        root = uf.find(p["images"][0])
        comp_to_items[root].append(p)

    comps = sorted(comp_to_items.keys())
    rng = random.Random(seed)
    rng.shuffle(comps)

    n_tot = len(pairs)
    n_tr_target = int(round(n_tot * train_ratio))
    n_dv_target = int(round(n_tot * dev_ratio))

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "confirm": []}
    for cid in comps:
        grp = comp_to_items[cid]
        if len(splits["train"]) < n_tr_target:
            splits["train"].extend(grp)
        elif len(splits["dev"]) < n_dv_target:
            splits["dev"].extend(grp)
        else:
            splits["confirm"].extend(grp)

    # Hard assertion: ZERO shared image across ANY pair of splits!
    sets = {k: {im for it in v for im in it["images"]} for k, v in splits.items()}
    assert len(sets["train"] & sets["dev"]) == 0, "Image leak between train and dev!"
    assert len(sets["train"] & sets["confirm"]) == 0, "Image leak between train and confirm!"
    assert len(sets["dev"] & sets["confirm"]) == 0, "Image leak between dev and confirm!"
    return splits


def normalize_text_for_match(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def is_clean_nonleaking_title(title: str, forbidden_strings: list[str]) -> bool:
    """
    Validate extracted book cover title:
      - Reasonable length (`4 <= len <= 95`), contains alphabetic characters, not generic placeholder.
      - Does NOT contain any choice string (`author`, `year`, `field`) so text-only shortcut is impossible!
    """
    t = title.strip().strip('"\'').strip()
    if len(t) < 4 or len(t) > 95:
        return False
    if not re.search(r"[a-zA-Z]{2,}", t):
        return False
    t_norm = normalize_text_for_match(t)
    bad_generic = {"unknown", "book cover", "none", "unreadable", "not visible", "no title", "untitled"}
    if t_norm in bad_generic or len(t_norm) < 3:
        return False
    for fb in forbidden_strings:
        fb_c = fb.strip()
        if not fb_c or "not the same" in fb_c.lower():
            continue
        fb_norm = normalize_text_for_match(fb_c)
        if len(fb_norm) >= 3 and fb_norm in f" {t_norm} ":
            return False
        # Also block 4-digit publication years if forbidden is a year!
        if re.fullmatch(r"\d{4}", fb_c) and fb_c in t:
            return False
    return True


def titles_are_distinct(titles: list[str]) -> bool:
    """Ensure all `V` books in a multi-view prompt have unambiguously distinct titles."""
    norms = [normalize_text_for_match(t) for t in titles]
    if len(set(norms)) != len(norms):
        return False
    for i in range(len(norms)):
        toks_i = set(norms[i].split())
        for j in range(i + 1, len(norms)):
            if norms[i] in norms[j] or norms[j] in norms[i]:
                if min(len(norms[i]), len(norms[j])) >= 10:
                    return False
            toks_j = set(norms[j].split())
            if toks_i and toks_j and (len(toks_i & toks_j) / float(len(toks_i | toks_j))) > 0.65:
                return False
    return True


def compute_pair_gt_letter(attr_x: str, attr_y: str, choice_map: dict[str, str]) -> str | None:
    """Compute exact ground-truth option letter when comparing book X (`attr_x`) and book Y (`attr_y`)."""
    notsame_let = next((k for k, v in choice_map.items() if "not the same" in v.lower()), None)
    if normalize_text_for_match(attr_x) == normalize_text_for_match(attr_y):
        for k, v in choice_map.items():
            if normalize_text_for_match(v) == normalize_text_for_match(attr_x):
                return k
        return None
    return notsame_let


def format_title_anchored_prompt(
    q_type: str,
    title_x: str,
    title_y: str,
    choice_map: dict[str, str],
    num_views: int,
    include_image_tags: bool = True,
    append_cot: bool = True,
) -> str:
    """Build target-unique multi-book question naming exact titles `title_x` and `title_y`."""
    img_prefix = ("<image>" * num_views) if include_image_tags else ""
    if q_type == "author":
        q_body = f'Are the authors of the book titled "{title_x}" and the book titled "{title_y}" the same?'
    elif q_type == "year":
        q_body = f'Are the book titled "{title_x}" and the book titled "{title_y}" published in the same year?'
    else:
        q_body = f'Are the book titled "{title_x}" and the book titled "{title_y}" in the same field?'

    c_str = ", ".join(f"{k}. {choice_map[k]}" for k in sorted(choice_map.keys()))
    txt = (
        f"I will present you with {num_views} book covers. "
        f"Please inspect them and answer the question about the two target books titled "
        f'"{title_x}" and "{title_y}". '
        f"You must choose your answer from the Choice List. "
        f"{img_prefix}Question: {q_body} Choice list : [{c_str}]."
    )
    if append_cot:
        txt += COT_SUFFIX
    return txt


def extract_cover_titles_vllm(image_paths: list[str], cache_json_path: str, model_path: str = BASE_MODEL) -> dict[str, str]:
    """Extract main printed title from each individual book cover once using vLLM greedy decoding and cache to JSON."""
    if os.path.isfile(cache_json_path):
        cached = json.load(open(cache_json_path, "r", encoding="utf-8"))
        if all(p in cached for p in image_paths):
            return cached
    else:
        cached = {}

    missing = [p for p in sorted(set(image_paths)) if p not in cached and os.path.isfile(p)]
    if not missing:
        return cached

    import sys
    if MARS not in sys.path:
        sys.path.insert(0, MARS)
    from transformers import AutoProcessor
    from verl.utils.dataset.vision_utils import process_image
    from vllm import LLM, SamplingParams

    print(f"[TITLE OCR] Extracting titles for {len(missing)} book covers with {model_path}...")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.80,
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1},
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=48)
    prompt_q = (
        "Read ONLY the main book title printed on this book cover. "
        "Do NOT include the author name, publisher, or publication year. "
        "Output ONLY the exact book title string."
    )
    chat_str = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_q}]}],
        tokenize=False,
        add_generation_prompt=True,
    )

    for st in range(0, len(missing), 256):
        batch_paths = missing[st : st + 256]
        reqs = [
            {"prompt": chat_str, "multi_modal_data": {"image": [process_image({"path": p, "max_pixels": 401408})]}}
            for p in batch_paths
        ]
        outs = llm.generate(reqs, sampling_params=sp, use_tqdm=False)
        for p, o in zip(batch_paths, outs):
            raw_t = o.outputs[0].text.strip().splitlines()[0].strip().strip('"\'')
            raw_t = re.sub(r"^(title\s*:\s*|book\s+title\s*:\s*)", "", raw_t, flags=re.IGNORECASE).strip()
            raw_t = re.sub(r"\s+by\s+[A-Z][A-Za-z\.\-\s]{2,35}$", "", raw_t).strip().strip('"\'')
            cached[p] = raw_t

    os.makedirs(os.path.dirname(cache_json_path), exist_ok=True)
    with open(cache_json_path, "w", encoding="utf-8") as f:
        json.dump(cached, f, indent=2, ensure_ascii=False)
    print(f"[TITLE OCR DONE] Cached {len(cached)} cover titles -> {cache_json_path}")
    return cached


def load_raw_ocrvqa_book_records(zip_path: str, img_dir: str) -> list[dict[str, Any]]:
    """
    Load the 1,500 pairwise book samples from `OCR-VQA/full/full.json`, recovering exact per-book
    ground-truth `author` / `year` / `field` attributes (since all raw pairs in `full.json` are positive!).
    """
    with zipfile.ZipFile(zip_path, "r") as zf:
        raw_data = json.loads(zf.read("OCR-VQA/full/full.json").decode("utf-8"))["data"]

    records: list[dict[str, Any]] = []
    for item in raw_data:
        ctx = item["task_instance"]["context"]
        if "authors" in ctx:
            q_type = "author"
        elif "year" in ctx:
            q_type = "year"
        elif "field" in ctx:
            q_type = "field"
        else:
            continue
        resp = str(item["response"]).strip()
        if "not the same" in resp.lower():
            continue
        ims = [os.path.join(img_dir, fn) for fn in item["task_instance"]["images_path"]]
        if len(ims) != 2 or not all(os.path.isfile(p) for p in ims):
            continue
        records.append({
            "sample_id": int(item["sample_id"]),
            "q_type": q_type,
            "images": ims,
            "attr_val": resp,
            "choices_raw": [str(x).strip() for x in item["task_instance"]["choice_list"]],
        })
    return records


def build_split_haystack_items(
    split_records: list[dict[str, Any]],
    title_map: dict[str, str],
    num_views: int,
    seed: int = 42,
    for_parquet: bool = False,
) -> list[dict[str, Any]]:
    """
    Construct 1:1 balanced (`same` vs `not the same`), title-anchored, swap-verified multi-book items
    using ONLY books inside `split_records` (100% isolated from other splits!).
    """
    rng = random.Random(seed)

    # Filter books with clean, non-leaking titles
    by_qtype: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in split_records:
        im1, im2 = rec["images"]
        t1, t2 = title_map.get(im1, ""), title_map.get(im2, "")
        forb = list(rec["choices_raw"]) + [rec["attr_val"]]
        if is_clean_nonleaking_title(t1, forb) and is_clean_nonleaking_title(t2, forb) and titles_are_distinct([t1, t2]):
            by_qtype[rec["q_type"]].append({
                **rec,
                "titles": [t1, t2],
            })

    built_items: list[dict[str, Any]] = []
    letters = ["A", "B", "C", "D"]

    for q_type, pool in sorted(by_qtype.items()):
        if len(pool) < 6:
            continue
        # Single-book catalog within this split & q_type
        books = []
        for r in pool:
            books.append({"img": r["images"][0], "title": r["titles"][0], "attr": r["attr_val"]})
            books.append({"img": r["images"][1], "title": r["titles"][1], "attr": r["attr_val"]})

        for idx, rec in enumerate(pool):
            make_negative = (idx % 2 == 1)
            bx = {"img": rec["images"][0], "title": rec["titles"][0], "attr": rec["attr_val"]}

            diff_books = [
                b for b in books
                if normalize_text_for_match(b["attr"]) != normalize_text_for_match(bx["attr"])
                and b["img"] not in rec["images"]
            ]
            same_books = [
                b for b in books
                if normalize_text_for_match(b["attr"]) == normalize_text_for_match(bx["attr"])
                and b["img"] != bx["img"]
            ]
            if not diff_books:
                continue

            if not make_negative:
                by = {"img": rec["images"][1], "title": rec["titles"][1], "attr": rec["attr_val"]}
            else:
                by = rng.choice(diff_books)

            # Build 4 choices: `not the same`, `bx['attr']`, and 2 distinct distractor attributes
            other_attrs = sorted({
                b["attr"] for b in diff_books
                if normalize_text_for_match(b["attr"]) not in {normalize_text_for_match(bx["attr"]), normalize_text_for_match(by["attr"])}
            })
            cand_attrs = [bx["attr"]]
            if make_negative:
                cand_attrs.append(by["attr"])
            while len(cand_attrs) < 3 and other_attrs:
                pick_a = rng.choice(other_attrs)
                other_attrs.remove(pick_a)
                cand_attrs.append(pick_a)
            if len(cand_attrs) < 3:
                continue
            raw_opts = ["not the same"] + cand_attrs[:3]
            rng.shuffle(raw_opts)
            choice_map = {letters[i]: raw_opts[i] for i in range(4)}

            # Final strict anti-leakage check against the assembled choice_map!
            if not (is_clean_nonleaking_title(bx["title"], raw_opts) and is_clean_nonleaking_title(by["title"], raw_opts)):
                continue

            gt_let = compute_pair_gt_letter(bx["attr"], by["attr"], choice_map)
            if gt_let is None:
                continue

            selected = [bx, by]
            if num_views > 2:
                # Distractor #1 MUST provably flip the answer if swapped for `by` (Counterfactual Swap Guarantee!)
                if not make_negative:
                    # Target is SAME (`bx.attr`): pick D1 with different attr (preferring one listed in choice_map!)
                    listed_diff = [b for b in diff_books if b["attr"] in cand_attrs and is_clean_nonleaking_title(b["title"], raw_opts)]
                    swap_pool = listed_diff if listed_diff else [b for b in diff_books if is_clean_nonleaking_title(b["title"], raw_opts)]
                else:
                    # Target is NOT THE SAME: pick D1 with SAME attr as `bx` (`rec['images'][1]`) so (bx, D1) -> SAME!
                    swap_pool = [b for b in same_books if b["img"] != by["img"] and is_clean_nonleaking_title(b["title"], raw_opts)]
                swap_pool = [b for b in swap_pool if titles_are_distinct([x["title"] for x in selected] + [b["title"]])]
                if not swap_pool:
                    continue
                d1 = rng.choice(swap_pool)
                swap_gt = compute_pair_gt_letter(bx["attr"], d1["attr"], choice_map)
                if swap_gt is None or swap_gt == gt_let:
                    continue
                selected.append(d1)

                # Fill remaining V - 3 slots with real clear book covers (preferring choice-listed plausible decoys!)
                cand_extra = [
                    b for b in books
                    if b["img"] not in {x["img"] for x in selected}
                    and is_clean_nonleaking_title(b["title"], raw_opts)
                ]
                rng.shuffle(cand_extra)
                # Prioritize books whose attribute appears in choice_map (plausible same-domain decoys!)
                cand_extra.sort(key=lambda b: (0 if b["attr"] in cand_attrs else 1))
                for eb in cand_extra:
                    if len(selected) >= num_views:
                        break
                    if titles_are_distinct([x["title"] for x in selected] + [eb["title"]]):
                        selected.append(eb)
                if len(selected) != num_views:
                    continue
            else:
                swap_gt = None

            # Randomize slot positions so true books are NEVER stuck in slots [0, 1]!
            slot_order = list(range(num_views))
            rng.shuffle(slot_order)
            slotted = [selected[i] for i in slot_order]
            true_slots = sorted(slot_order.index(0) if k == 0 else slot_order.index(1) for k in (0, 1))
            swap_slot = slot_order.index(2) if num_views > 2 else -1

            # Randomize mention order (`(X, Y)` vs `(Y, X)`)
            mention_pair = [bx, by]
            if rng.random() < 0.5:
                mention_pair = [by, bx]

            qid_hash = hashlib.md5(f"{rec['sample_id']}_{q_type}_{make_negative}_{num_views}".encode()).hexdigest()[:10]
            qid = f"v43_{q_type}_{rec['sample_id']}_{'neg' if make_negative else 'pos'}"

            if for_parquet:
                p_txt = format_title_anchored_prompt(
                    q_type, mention_pair[0]["title"], mention_pair[1]["title"],
                    choice_map, num_views=num_views, include_image_tags=True, append_cot=True,
                )
                built_items.append({
                    "data_source": "ocrvqa",
                    "images": [{"path": x["img"]} for x in slotted],
                    "prompt": [{"role": "user", "content": p_txt}],
                    "ability": f"ocrvqa_title_{q_type}",
                    "reward_model": {"ground_truth": f"<answer>{gt_let}</answer>", "style": "rule"},
                    "extra_info": {
                        "qid": qid,
                        "qid_hash": qid_hash,
                        "q_type": q_type,
                        "is_negative": bool(make_negative),
                        "true_slots": true_slots,
                        "swap_slot": int(swap_slot),
                        "swap_gt": swap_gt or "",
                    },
                })
            else:
                p_txt = format_title_anchored_prompt(
                    q_type, mention_pair[0]["title"], mention_pair[1]["title"],
                    choice_map, num_views=num_views, include_image_tags=False, append_cot=False,
                )
                built_items.append({
                    "qid": qid,
                    "q_type": q_type,
                    "num_views": int(num_views),
                    "is_negative": bool(make_negative),
                    "title_x": mention_pair[0]["title"],
                    "title_y": mention_pair[1]["title"],
                    "true_slots": true_slots,
                    "swap_slot": int(swap_slot),
                    "swap_title": (selected[2]["title"] if num_views > 2 else ""),
                    "swap_gt": (swap_gt or ""),
                    "ground_truth": gt_let,
                    "choice_map": choice_map,
                    "content": [{"type": "image", "image": x["img"]} for x in slotted] + [{"type": "text", "text": p_txt}],
                })

    rng.shuffle(built_items)
    return built_items


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Unambiguous Title-Anchored Book-Cover Haystack (Train/Dev/Confirm)")
    ap.add_argument("--zip_path", default=f"{MP}/data/raw/M4/OCR-VQA.zip")
    ap.add_argument("--img_dir", default=f"{MARS}/data/OCR-VQA/images")
    ap.add_argument("--title_cache", default=f"{MP}/data/v43_title_haystack/book_cover_titles.json")
    ap.add_argument("--out_train_dir", default=f"{MP}/data/MARS/rl_data_ema/ocrvqa_title_v43")
    ap.add_argument("--out_eval_dir", default=f"{MP}/data/v43_title_haystack")
    ap.add_argument("--max_eval_items", type=int, default=120)
    args = ap.parse_args()

    # Locate actual image directory if needed
    img_dir = args.img_dir
    if not os.path.isdir(img_dir):
        df_sample = pd.read_parquet(f"{MP}/data/MARS/rl_data_ema/ocrvqa/train.parquet")
        first_p = df_sample.iloc[0]["images"][0]["path"]
        img_dir = os.path.dirname(first_p)

    records = load_raw_ocrvqa_book_records(args.zip_path, img_dir)
    print(f"[LOAD] Loaded {len(records)} raw positive book pairs from {args.zip_path} (img_dir={img_dir})")

    splits = partition_connected_components(records, train_ratio=0.72, dev_ratio=0.14, seed=2026)
    for k, v in splits.items():
        n_im = len({im for it in v for im in it["images"]})
        print(f"  split={k:8s}: raw_pairs={len(v):4d}, unique_books={n_im:4d} (0 cross-split image overlap)")

    all_imgs = sorted({im for r in records for im in r["images"]})
    title_map = extract_cover_titles_vllm(all_imgs, args.title_cache)

    # 1) Build V=4 Training Parquet (`ocrvqa_title_v43/train.parquet`)
    os.makedirs(args.out_train_dir, exist_ok=True)
    train_rows = build_split_haystack_items(splits["train"], title_map, num_views=4, seed=42, for_parquet=True)
    dev_val_rows = build_split_haystack_items(splits["dev"], title_map, num_views=4, seed=43, for_parquet=True)[:64]
    if len(train_rows) < 150 or len(dev_val_rows) < 20:
        raise RuntimeError(f"Insufficient valid unambiguous rows: train={len(train_rows)}, dev_val={len(dev_val_rows)}")
    pd.DataFrame(train_rows).to_parquet(f"{args.out_train_dir}/train.parquet", index=False)
    pd.DataFrame(dev_val_rows).to_parquet(f"{args.out_train_dir}/test.parquet", index=False)
    print(f"[TRAIN PARQUET OK] Saved {len(train_rows)} V=4 unambiguous rows -> {args.out_train_dir}/train.parquet")

    # 2) Build Dev & Blind Confirm Evaluation Suites across V in {2, 4, 6, 8} on SAME base question IDs!
    os.makedirs(args.out_eval_dir, exist_ok=True)
    summary_meta: dict[str, Any] = {"train_rows": len(train_rows), "eval_splits": {}}
    for sp_name, sp_seed in [("dev", 101), ("confirm", 202)]:
        by_v: dict[int, dict[str, dict[str, Any]]] = {}
        for V in (2, 4, 6, 8):
            items_v = build_split_haystack_items(splits[sp_name], title_map, num_views=V, seed=sp_seed + V, for_parquet=False)
            by_v[V] = {it["qid"]: it for it in items_v}
        # Keep exact intersection of qids valid across ALL V in {2, 4, 6, 8} for paired per-question scaling!
        common_qids = sorted(set(by_v[2].keys()) & set(by_v[4].keys()) & set(by_v[6].keys()) & set(by_v[8].keys()))
        rng_e = random.Random(sp_seed)
        rng_e.shuffle(common_qids)
        chosen_qids = sorted(common_qids[: args.max_eval_items])

        sp_out: dict[str, list[dict[str, Any]]] = {}
        for V in (2, 4, 6, 8):
            sp_out[f"V{V}"] = [by_v[V][qid] for qid in chosen_qids]

        out_fp = os.path.join(args.out_eval_dir, f"title_haystack_{sp_name}.json")
        with open(out_fp, "w", encoding="utf-8") as f:
            json.dump(sp_out, f, indent=2, ensure_ascii=False)
        summary_meta["eval_splits"][sp_name] = {"n_paired_questions": len(chosen_qids), "path": out_fp}
        print(f"[EVAL SUITE OK] {sp_name}: {len(chosen_qids)} paired questions x 4 view counts -> {out_fp}")

    with open(os.path.join(args.out_eval_dir, "dataset_manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(summary_meta, mf, indent=2)


if __name__ == "__main__":
    main()
