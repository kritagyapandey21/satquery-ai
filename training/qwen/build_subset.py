"""Build the BigEarthNet.txt training/validation/benchmark subset.

Recipe from the project report (Data -> Subset plan):
  1. Sample 8,000 train patches and 500 validation patches; keep all bench rows.
  2. Per patch keep the caption plus up to 6 questions from presence, area,
     count, adjacency and relative position (binary + MCQ).
  3. Drop country, climate-zone and season questions.
  Optional: --boxes-per-patch adds bounding-box rows for the grounding stretch goal.

Usage:
    python training/qwen/build_subset.py \
        --parquet datasets/bigearthnet_txt/BigEarthNet.txt.parquet --out work/ben_subset

Outputs (in --out):
    subset.parquet   rows with a `subset` column in {train, val, bench}
    patches.csv      patch_id,s1_name,subset   (images to extract)
    subset_stats.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

KEEP_CATEGORIES = ["presence", "area", "count", "adjacency", "relative pos"]
COLUMNS = ["ID", "patch_id", "s1_name", "input", "output", "type", "category",
           "split", "country", "season"]


def sample_rows(lf: pl.LazyFrame, split: str, n_patches: int, questions: int,
                boxes: int, seed: int) -> pl.DataFrame:
    patches = (lf.filter(pl.col("split") == split)
               .select("patch_id").unique().collect()
               .sort("patch_id")
               .sample(n=n_patches, seed=seed))
    rows = (lf.filter(pl.col("split") == split)
            .join(patches.lazy(), on="patch_id", how="semi")
            .select(COLUMNS).collect())
    rng_col = pl.int_range(pl.len()).shuffle(seed=seed).over("patch_id")

    captions = (rows.filter(pl.col("type") == "captioning")
                .with_columns(rank=rng_col).filter(pl.col("rank") < 1))
    qa = (rows.filter(pl.col("type").is_in(["binary", "mcq"])
                      & pl.col("category").is_in(KEEP_CATEGORIES))
          .with_columns(rank=rng_col).filter(pl.col("rank") < questions))
    parts = [captions, qa]
    if boxes:
        parts.append(rows.filter(pl.col("type") == "bounding box")
                     .with_columns(rank=rng_col).filter(pl.col("rank") < boxes))
    return pl.concat(parts).drop("rank")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("work/ben_subset"))
    parser.add_argument("--train-patches", type=int, default=8000)
    parser.add_argument("--val-patches", type=int, default=500)
    parser.add_argument("--questions-per-patch", type=int, default=6)
    parser.add_argument("--boxes-per-patch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    lf = pl.scan_parquet(args.parquet)
    train = sample_rows(lf, "train", args.train_patches, args.questions_per_patch,
                        args.boxes_per_patch, args.seed).with_columns(subset=pl.lit("train"))
    val = sample_rows(lf, "validation", args.val_patches, args.questions_per_patch,
                      args.boxes_per_patch, args.seed).with_columns(subset=pl.lit("val"))
    bench = (lf.filter(pl.col("split") == "bench").select(COLUMNS).collect()
             .with_columns(subset=pl.lit("bench")))
    subset = pl.concat([train, val, bench])
    subset.write_parquet(args.out / "subset.parquet")

    patches = subset.select("patch_id", "s1_name", "subset").unique(
        subset=["patch_id", "subset"]).sort("subset", "patch_id")
    patches.write_csv(args.out / "patches.csv")

    stats = {
        "seed": args.seed,
        "rows": subset.group_by("subset").len().sort("subset").to_dicts(),
        "patches": patches.group_by("subset").len().sort("subset").to_dicts(),
        "by_type": subset.group_by("subset", "type").len()
                         .sort("subset", "type").to_dicts(),
        "train_by_category": train.group_by("category").len()
                                  .sort("category").to_dicts(),
    }
    (args.out / "subset_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats["rows"]), json.dumps(stats["patches"]))
    print(f"Wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
