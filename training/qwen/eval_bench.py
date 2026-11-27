"""Evaluate Qwen2-VL (untuned or + LoRA) on the BigEarthNet.txt bench split.

Metrics follow the project report: accuracy for binary/MCQ VQA (overall, per
category, per modality), BLEU-4 and CIDEr-D for captions, accuracy at IoU 0.5
for bounding boxes.

Usage:
    python training/qwen/eval_bench.py --data work/jsonl/bench.jsonl --tag untuned
    python training/qwen/eval_bench.py --data work/jsonl/bench.jsonl \
        --adapter work/qwen2vl-ben-lora/final --tag lora
    python training/qwen/eval_bench.py --compare work/eval/untuned.json work/eval/lora.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

MAX_NEW = {"binary": 4, "mcq": 4, "bounding box": 24, "captioning": 200}


# ---------------------------------------------------------------- parsing
def norm_binary(text: str) -> str:
    match = re.search(r"\b(yes|no)\b", text.lower())
    return match.group(1) if match else text.strip().lower()[:3]


def norm_mcq(text: str) -> str:
    match = re.search(r"\b([a-d])\b", text.lower())
    return match.group(1) if match else text.strip().lower()[:1]


def parse_box(text: str) -> list[float] | None:
    nums = [float(n) for n in re.findall(r"-?\d*\.?\d+", text)]
    return nums[:4] if len(nums) >= 4 else None


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------- caption metrics
def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngrams(toks: list[str], n: int) -> Counter:
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def bleu4(hyps: list[str], refs: list[str]) -> float:
    match, total = [0] * 4, [0] * 4
    hyp_len = ref_len = 0
    for h, r in zip(hyps, refs):
        ht, rt = tokens(h), tokens(r)
        hyp_len, ref_len = hyp_len + len(ht), ref_len + len(rt)
        for n in range(1, 5):
            hn, rn = ngrams(ht, n), ngrams(rt, n)
            match[n - 1] += sum(min(c, rn[g]) for g, c in hn.items())
            total[n - 1] += max(len(ht) - n + 1, 0)
    if min(match) == 0:
        return 0.0
    log_p = sum(math.log(m / t) for m, t in zip(match, total)) / 4
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    return bp * math.exp(log_p)


def cider_d(hyps: list[str], refs: list[str], sigma: float = 6.0) -> float:
    """CIDEr-D with one reference per image (as in BigEarthNet.txt)."""
    ref_toks = [tokens(r) for r in refs]
    hyp_toks = [tokens(h) for h in hyps]
    n_docs = len(refs)
    scores = []
    df = [Counter() for _ in range(4)]
    for rt in ref_toks:
        for n in range(4):
            df[n].update(set(ngrams(rt, n + 1)))

    def vec(toks, n):
        counts = ngrams(toks, n + 1)
        return {g: c * math.log(max(1.0, n_docs) / max(1.0, df[n][g]))
                for g, c in counts.items()}

    for ht, rt in zip(hyp_toks, ref_toks):
        total = 0.0
        for n in range(4):
            vh, vr = vec(ht, n), vec(rt, n)
            dot = sum(min(vh[g], vr[g]) * vr[g] for g in vh if g in vr)
            nh = math.sqrt(sum(v * v for v in vh.values()))
            nr = math.sqrt(sum(v * v for v in vr.values()))
            sim = dot / (nh * nr) if nh and nr else 0.0
            total += sim * math.exp(-((len(ht) - len(rt)) ** 2) / (2 * sigma ** 2))
        scores.append(total / 4 * 10)
    return sum(scores) / max(len(scores), 1)


# ---------------------------------------------------------------- scoring
def score(preds: list[dict]) -> dict:
    groups: dict[str, list[bool]] = defaultdict(list)
    caps_h, caps_r, ious = [], [], []
    for p in preds:
        t = p["type"]
        if t == "binary":
            ok = norm_binary(p["prediction"]) == p["answer"].lower()
        elif t == "mcq":
            ok = norm_mcq(p["prediction"]) == p["answer"].lower()[:1]
        elif t == "bounding box":
            pb, rb = parse_box(p["prediction"]), parse_box(p["answer"])
            value = iou(pb, rb) if pb and rb else 0.0
            ious.append(value)
            ok = value >= 0.5
        else:
            caps_h.append(p["prediction"])
            caps_r.append(p["answer"])
            continue
        for key in (t, f"{t}/{p['category']}", f"{t}@{p['modality']}", "vqa_all"
                    if t in {"binary", "mcq"} else f"{t}_all"):
            groups[key].append(ok)
    out = {k: {"accuracy": round(sum(v) / len(v), 4), "n": len(v)}
           for k, v in sorted(groups.items())}
    if caps_h:
        out["captioning"] = {"bleu4": round(bleu4(caps_h, caps_r), 4),
                             "cider_d": round(cider_d(caps_h, caps_r), 4),
                             "n": len(caps_h)}
    if ious:
        out["bounding box"]["mean_iou"] = round(sum(ious) / len(ious), 4)
    return out


def compare(paths: list[Path]) -> None:
    results = [json.loads(p.read_text()) for p in paths]
    keys = sorted(set().union(*[r["metrics"].keys() for r in results]))
    header = "| metric | n | " + " | ".join(r["tag"] for r in results) + " |"
    print(header)
    print("|" + "---|" * (len(results) + 2))
    for key in keys:
        cells, n = [], ""
        for r in results:
            m = r["metrics"].get(key, {})
            n = m.get("n", n)
            if "accuracy" in m:
                cells.append(f"{m['accuracy']:.3f}")
            elif "cider_d" in m:
                cells.append(f"BLEU-4 {m['bleu4']:.3f} / CIDEr-D {m['cider_d']:.3f}")
            else:
                cells.append("-")
        print(f"| {key} | {n} | " + " | ".join(cells) + " |")
    print(f"\nSeeds/limits: {[r.get('config') for r in results]}")


# ---------------------------------------------------------------- generation
def generate(args) -> None:
    import torch
    from tqdm import tqdm

    from qwen_common import load_image, load_model, load_processor, messages_for, read_jsonl

    rows = read_jsonl(args.data)
    if args.types:
        rows = [r for r in rows if r["type"] in args.types.split(",")]
    if args.modality:
        rows = [r for r in rows if r["modality"] == args.modality]
    if args.limit:
        import random

        random.Random(args.seed).shuffle(rows)
        rows = rows[:args.limit]
    processor = load_processor(args.model)
    processor.tokenizer.padding_side = "left"
    model, _ = load_model(args.model, args.adapter)
    model.eval()

    preds = []
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    for qtype, items in by_type.items():
        for start in tqdm(range(0, len(items), args.batch_size), desc=qtype):
            batch = items[start:start + args.batch_size]
            texts = [processor.apply_chat_template(messages_for(r["question"]),
                                                   tokenize=False, add_generation_prompt=True)
                     for r in batch]
            enc = processor(text=texts, images=[load_image(r["image"]) for r in batch],
                            padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=MAX_NEW.get(qtype, 64),
                                     do_sample=False)
            decoded = processor.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                             skip_special_tokens=True)
            for r, text in zip(batch, decoded):
                preds.append({**{k: r[k] for k in ("id", "type", "category", "modality",
                                                   "answer")},
                              "prediction": text.strip()})

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"{args.tag}_predictions.jsonl", "w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps(p) + "\n")
    result = {"tag": args.tag, "model": args.model, "adapter": args.adapter,
              "config": {"limit": args.limit, "seed": args.seed, "data": str(args.data)},
              "metrics": score(preds)}
    (args.out / f"{args.tag}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["metrics"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--adapter")
    parser.add_argument("--tag", default="untuned")
    parser.add_argument("--out", type=Path, default=Path("work/eval"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--types", default="")
    parser.add_argument("--modality", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare", nargs="*", type=Path)
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    else:
        generate(args)


if __name__ == "__main__":
    main()
