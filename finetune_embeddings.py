#!/usr/bin/env python3
"""
Fine-tune embedding models on same-label headline pairs produced by prepare_topic_pairs.py.

Defaults: trains NVIDIA Llama Embed Nemotron 8B and Qwen3-Embedding-8B with a
contrastive InfoNCE objective (in-batch negatives), saving to ./models.

Usage examples:
  python finetune_embeddings.py \\
      --train-path data/topic_pairs_train.csv \\
      --val-path data/topic_pairs_val.csv \\
      --models nvidia/llama-embed-nemotron-8b Qwen/Qwen3-Embedding-8B
"""

from __future__ import annotations

import argparse
import os
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from transformers import BitsAndBytesConfig

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Keep HF cache inside the repo to avoid home directory permission issues.
HF_CACHE_ROOT = Path("outputs/hf_cache").resolve()
os.environ.setdefault("HF_HOME", str(HF_CACHE_ROOT))
os.environ.setdefault("HF_DATASETS_CACHE", str(HF_CACHE_ROOT / "datasets"))
os.environ.setdefault("HF_MODULES_CACHE", str(HF_CACHE_ROOT / "modules"))
os.environ.setdefault("HF_EVALUATE_CACHE", str(HF_CACHE_ROOT / "evaluate"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE_ROOT / "transformers"))
for env_var in (
    "HF_DATASETS_CACHE",
    "HF_MODULES_CACHE",
    "HF_EVALUATE_CACHE",
    "TRANSFORMERS_CACHE",
):
    Path(os.environ[env_var]).mkdir(parents=True, exist_ok=True)


class PairDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.text_a = df["text_a"].tolist()
        self.text_b = df["text_b"].tolist()

    def __len__(self) -> int:
        return len(self.text_a)

    def __getitem__(self, idx: int) -> Tuple[str, str]:
        return self.text_a[idx], self.text_b[idx]


@dataclass
class TrainConfig:
    train_path: Path
    val_path: Path
    output_root: Path
    models: List[str]
    batch_size: int = 8
    max_length: int = 128
    lr: float = 1e-5
    epochs: int = 1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    use_lora: bool = True
    gradient_accumulation: int = 1
    fp16: bool = True
    temperature: float = 0.05
    load_in_4bit: bool = False
    device_map: str | None = None


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def contrastive_loss(emb_a: torch.Tensor, emb_b: torch.Tensor, temperature: float) -> torch.Tensor:
    emb_a = nn.functional.normalize(emb_a, dim=-1)
    emb_b = nn.functional.normalize(emb_b, dim=-1)
    logits = torch.matmul(emb_a, emb_b.T) / temperature
    labels = torch.arange(len(emb_a), device=emb_a.device)
    loss_a = nn.functional.cross_entropy(logits, labels)
    loss_b = nn.functional.cross_entropy(logits.T, labels)
    return 0.5 * (loss_a + loss_b)


def collate_fn(
    batch: List[Tuple[str, str]],
    tokenizer,
    max_length: int,
):
    a_texts, b_texts = zip(*batch)
    a = tokenizer(
        list(a_texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    b = tokenizer(
        list(b_texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return a, b


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not {"text_a", "text_b"}.issubset(df.columns):
        raise ValueError(f"CSV must contain text_a and text_b columns: {path}")
    return df[["text_a", "text_b"]]


def maybe_apply_lora(model: nn.Module, cfg: TrainConfig, model_name: str) -> nn.Module:
    if not cfg.use_lora or LoraConfig is None or get_peft_model is None:
        return model
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="FEATURE_EXTRACTION",
        target_modules=target_modules,
    )
    if prepare_model_for_kbit_training:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    print(f"Applied LoRA to {model_name}")
    return model


def evaluate(model, tokenizer, dataloader, device, temperature: float, max_batches: int = 20) -> float:
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for step, (a_batch, b_batch) in enumerate(dataloader):
            if step >= max_batches:
                break
            for k in a_batch:
                a_batch[k] = a_batch[k].to(device)
                b_batch[k] = b_batch[k].to(device)
            out_a = model(**a_batch)
            out_b = model(**b_batch)
            emb_a = mean_pool(out_a.last_hidden_state, a_batch["attention_mask"])
            emb_b = mean_pool(out_b.last_hidden_state, b_batch["attention_mask"])
            loss = contrastive_loss(emb_a, emb_b, temperature)
            total_loss += loss.item()
            count += 1
    model.train()
    return total_loss / max(1, count)


def train_one_model(model_name: str, cfg: TrainConfig) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Training {model_name} on {device} ===")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    quant_config = None
    torch_dtype = torch.float16 if cfg.fp16 else torch.float32
    if cfg.load_in_4bit:
        if BitsAndBytesConfig is None:
            raise ImportError("bitsandbytes is required for --load-in-4bit")
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )

    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map=cfg.device_map if cfg.device_map else ("auto" if cfg.load_in_4bit else None),
        quantization_config=quant_config,
        low_cpu_mem_usage=True,
    )
    model = maybe_apply_lora(model, cfg, model_name)
    if not (cfg.device_map or cfg.load_in_4bit):
        model.to(device)

    train_df = load_csv(cfg.train_path)
    val_df = load_csv(cfg.val_path)

    train_ds = PairDataset(train_df)
    val_ds = PairDataset(val_df)

    collate = lambda batch: collate_fn(batch, tokenizer, cfg.max_length)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=True,
        collate_fn=collate,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = math.ceil(len(train_loader) / cfg.gradient_accumulation) * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.fp16 and device.type == "cuda")

    step = 0
    for epoch in range(cfg.epochs):
        for batch_idx, (a_batch, b_batch) in enumerate(train_loader):
            for k in a_batch:
                a_batch[k] = a_batch[k].to(device)
                b_batch[k] = b_batch[k].to(device)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                out_a = model(**a_batch)
                out_b = model(**b_batch)
                emb_a = mean_pool(out_a.last_hidden_state, a_batch["attention_mask"])
                emb_b = mean_pool(out_b.last_hidden_state, b_batch["attention_mask"])
                loss = contrastive_loss(emb_a, emb_b, cfg.temperature)
                loss = loss / cfg.gradient_accumulation

            scaler.scale(loss).backward()

            if (batch_idx + 1) % cfg.gradient_accumulation == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                step += 1

                if step % 10 == 0:
                    print(
                        f"Epoch {epoch+1} Step {step}/{total_steps} "
                        f"lr={scheduler.get_last_lr()[0]:.2e} "
                        f"loss={loss.item():.4f}"
                    )

        val_loss = evaluate(model, tokenizer, val_loader, device, cfg.temperature, max_batches=30)
        print(f"Epoch {epoch+1} validation contrastive loss: {val_loss:.4f}")

    save_dir = cfg.output_root / model_name.replace("/", "--")
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved fine-tuned model to {save_dir}")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-path", type=Path, default=Path("data/topic_pairs_train.csv"))
    parser.add_argument("--val-path", type=Path, default=Path("data/topic_pairs_val.csv"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            # "Qwen/Qwen3-Embedding-0.6B",
            "HIT-TMG/KaLM-embedding-multilingual-mini-v1"
        ],
        help="Model IDs to fine-tune.",
    )
    parser.add_argument("--output-root", type=Path, default=Path("models"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--use-lora", dest="use_lora", action="store_true", default=True, help="Enable LoRA.")
    parser.add_argument("--no-lora", dest="use_lora", action="store_false", help="Disable LoRA (full fine-tune).")
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--fp16", dest="fp16", action="store_true", default=True, help="Use FP16 if CUDA available.")
    parser.add_argument("--no-fp16", dest="fp16", action="store_false", help="Disable FP16.")
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--load-in-4bit", action="store_true", help="Load models in 4-bit (QLoRA-style).")
    parser.add_argument("--device-map", type=str, default=None, help="Device map for model loading, e.g., 'auto'.")
    args = parser.parse_args()

    return TrainConfig(
        train_path=args.train_path,
        val_path=args.val_path,
        output_root=args.output_root,
        models=args.models,
        batch_size=args.batch_size,
        max_length=args.max_length,
        lr=args.lr,
        epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_lora=args.use_lora,
        gradient_accumulation=args.gradient_accumulation,
        fp16=args.fp16,
        temperature=args.temperature,
        load_in_4bit=args.load_in_4bit,
        device_map=args.device_map,
    )


def main() -> None:
    cfg = parse_args()
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    for model_name in cfg.models:
        train_one_model(model_name, cfg)

if __name__ == "__main__":
    main()
