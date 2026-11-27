"""Turn the subset + extracted images into chat-style JSONL files.

Each question is emitted twice, once with the optical (S2) image and once with
the SAR (S1) image, so one model learns both modalities and the verifier gets
two independent answers (project report, Data section).

Usage:
    python training/qwen/make_jsonl.py --subset work/ben_subset/subset.parquet \
        --images work/images --out work/jsonl

Writes train.jsonl, val.jsonl, bench.jsonl with records:
    {"id", "image", "modality", "question", "answer", "type", "category"}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

# Short instruction suffixes help the model emit the exact answer format.
FORMAT_HINT = {
    "binary": " Answer yes or no.",
    "mcq": " Answer with the option letter.",
    "bounding box": " Answer as [x0 y0, x1 y1] in normalised coordinates.",
    "captioning": "",
}


def prompt_for(question: str, qtype: str) -> str:
    return question.strip() + FORMAT_HINT.get(qtype, "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("work/jsonl"))
    parser.add_argument("--modalities", default="s2,s1")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    modalities = args.modalities.split(",")

    df = pl.read_parquet(args.subset)
    for subset in ("train", "val", "bench"):
        rows = df.filter(pl.col("subset") == subset)
        written = missing = 0
        with open(args.out / f"{subset}.jsonl", "w", encoding="utf-8") as fh:
            for row in rows.iter_rows(named=True):
                for modality in modalities:
                    image = args.images / f"{row['patch_id']}_{modality}.png"
                    if not image.exists():
                        missing += 1
                        continue
                    fh.write(json.dumps({
                        "id": f"{row['ID']}_{modality}",
                        "image": str(image.resolve()),
                        "modality": "optical" if modality == "s2" else "sar",
                        "question": prompt_for(row["input"], row["type"]),
                        "answer": row["output"].strip(),
                        "type": row["type"],
                        "category": row["category"] or "caption",
                    }) + "\n")
                    written += 1
        print(f"{subset}: {written} samples ({missing} skipped, image missing)")


if __name__ == "__main__":
    main()
