"""LoRA fine-tuning of Qwen2-VL on the BigEarthNet.txt subset (GPU required).

Settings from the project report: LoRA on the language-model attention layers,
rank 16, alpha 32, learning rate 1e-4, one epoch. Run a pilot first
(--max-steps 200) to measure seconds/step, then size the full run with
--max-train-samples to fit the GPU session.

Usage:
    python training/qwen/train_lora.py --train work/jsonl/train.jsonl \
        --val work/jsonl/val.jsonl --out work/qwen2vl-ben-lora
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from qwen_common import TrainCollator, load_model, load_processor, read_jsonl


class JsonlDataset(Dataset):
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--out", type=Path, default=Path("work/qwen2vl-ben-lora"))
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=400)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_rows = read_jsonl(args.train)
    random.shuffle(train_rows)
    if args.max_train_samples:
        train_rows = train_rows[:args.max_train_samples]
    val_rows = (read_jsonl(args.val, args.max_val_samples)
                if args.val and args.max_val_samples > 0 else [])
    print(f"train samples={len(train_rows)} val samples={len(val_rows)}")

    processor = load_processor(args.model)
    model, dtype = load_model(args.model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
        # Language-model attention only; the vision tower uses `qkv`/`proj` names.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    for param in model.parameters():  # fp32 master weights for LoRA params (fp16 AMP)
        if param.requires_grad:
            param.data = param.data.float()
    model.print_trainable_parameters()

    per_step = args.batch_size * args.grad_accum
    total_steps = (args.max_steps if args.max_steps > 0
                   else int(np.ceil(len(train_rows) / per_step * args.epochs)))
    ta_kwargs = dict(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.03 * total_steps)),  # 3% warmup (warmup_ratio is gone in v5)
        weight_decay=0.0,
        logging_steps=10,
        eval_strategy="steps" if val_rows else "no",
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=2,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )
    # Keep working across transformers versions: drop arguments this version lacks.
    accepted = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" not in accepted and "evaluation_strategy" in accepted:
        ta_kwargs["evaluation_strategy"] = ta_kwargs.pop("eval_strategy")
    dropped = [k for k in ta_kwargs if k not in accepted]
    for key in dropped:
        ta_kwargs.pop(key)
    if dropped:
        print(f"TrainingArguments: ignoring unsupported {dropped}")
    training_args = TrainingArguments(**ta_kwargs)
    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=JsonlDataset(train_rows),
        eval_dataset=JsonlDataset(val_rows) if val_rows else None,
        data_collator=TrainCollator(processor),
    )
    started = time.time()
    trainer.train(resume_from_checkpoint=args.resume or None)
    minutes = (time.time() - started) / 60

    final = args.out / "final"
    model.save_pretrained(final)
    processor.save_pretrained(final)
    steps = trainer.state.global_step
    info = {
        "base_model": args.model,
        "train_samples": len(train_rows),
        "steps": steps,
        "seconds_per_step": round(minutes * 60 / max(steps, 1), 2),
        "training_minutes": round(minutes, 1),
        "lora": {"rank": args.rank, "alpha": args.alpha,
                 "targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        "lr": args.lr, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "log_history": trainer.state.log_history,
    }
    (final / "training_info.json").write_text(json.dumps(info, indent=2))
    print(f"Saved LoRA adapter to {final.resolve()} ({info['seconds_per_step']} s/step)")


if __name__ == "__main__":
    main()
