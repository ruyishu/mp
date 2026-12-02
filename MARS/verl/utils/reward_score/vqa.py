import re
import json
import wandb


format_pattern = r"<think>[\S\n\t\v ]*?</think>\s*<answer>[\S\n\t\v ]*?</answer>"


def extract_answer_content(solution_str: str):
    if not solution_str:
        return None
    answer_pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    answer_match = answer_pattern.search(solution_str)
    if answer_match:
        return answer_match.group(1).strip()
    return None


def match_vqa_answer(pred: str, gt: str) -> bool:
    if pred is None or gt is None:
        return False
    pred = pred.strip().lower()
    gt = gt.strip().lower()
    if not pred or not gt:
        return False
    # Single-letter multiple-choice (A/B/C/D/E/F): prevent 'c' matching inside 'A. Inc. BarCharts'
    if len(gt) == 1 and gt in "abcdef":
        m = re.match(r"^[\(\[\s]*([a-f])(?:[\)\]\.\:\,\s]|$)", pred)
        if m:
            return m.group(1) == gt
        m2 = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*[\(\[]?([a-f])(?:[\)\]\.\s]|$)", pred)
        if m2:
            return m2.group(1) == gt
        return pred == gt
    # General VQA (supports 'three or 3', yes/no, short phrases with word boundaries)
    gt_alts = [g.strip() for g in gt.split(" or ") if g.strip()]
    p_clean = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", pred)).strip()
    if not p_clean:
        return False
    for g in gt_alts:
        g_clean = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", g)).strip()
        if g_clean and re.search(rf"\b{re.escape(g_clean)}\b", p_clean):
            return True
    return False


def format_reward(solution_str: str) -> float:
    reward = 0.0
    format_details = {}
    think_matches = re.findall(r"<think>(.*?)</think>", solution_str or "", re.DOTALL)
    if len(think_matches) == 1 and think_matches[0].strip():
        reward += 0.25
        format_details["think_format"] = 1
    else:
        format_details["think_format"] = 0

    answer_matches = re.findall(r"<answer>(.*?)</answer>", solution_str or "", re.DOTALL)
    if len(answer_matches) == 1 and answer_matches[0].strip():
        reward += 0.25
        format_details["answer_format"] = 1
    else:
        format_details["answer_format"] = 0

    if wandb.run is not None:
        wandb.log(
            {
                "sample_format/think_format": format_details["think_format"],
                "sample_format/answer_format": format_details["answer_format"],
                "sample_format/total_format_score": reward,
            },
            commit=False,
        )
    return reward


def acc_reward(solution_str: str, ground_truth: str, extra_info) -> float:
    raw_pred = extract_answer_content(solution_str)
    raw_gt = extract_answer_content(ground_truth)
    if raw_gt is None:
        raw_gt = ground_truth
    score = 1.0 if match_vqa_answer(raw_pred, raw_gt) else 0.0
    if wandb.run is not None:
        wandb.log(
            {
                "sample_reward/acc_score": score,
                "sample_reward/pred_yesno": raw_pred if raw_pred is not None else "None",
                "sample_reward/gt_yesno": raw_gt if raw_gt is not None else "None",
            },
            commit=False,
        )
    return score


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info) -> float:
    format_score = format_reward(solution_str)
    acc_score = acc_reward(solution_str, ground_truth, extra_info)
    final_score = format_score + acc_score
    if wandb.run is not None:
        wandb.log(
            {
                "sample_reward/format_score": format_score,
                "sample_reward/acc_score": acc_score,
                "sample_reward/total_score": final_score,
            },
            commit=False,
        )
    return final_score
