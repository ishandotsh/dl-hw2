from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from mteb import MTEB, get_tasks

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


DEFAULT_TASKS = [
    "STSBenchmark",
]

DEFAULT_OUTPUT_ROOT = Path("outputs/mteb")
DEFAULT_BATCH_SIZE = 32
DEFAULT_MAX_LENGTH = 512
DEFAULT_NORMALIZE = True
DEFAULT_DEVICE: str = 'cuda'


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


@dataclass
class EvalConfig:
    local_model: str
    base_model: str
    tasks: List[str] | None
    output_root: Path
    batch_size: int
    max_length: int
    normalize: bool
    device: str | None = None


class HFEmbeddingModel:
    """Minimal wrapper implementing the encode API expected by MTEB."""

    def __init__(self, model_id: str | Path, cfg: EvalConfig):
        self.model_id = str(model_id)
        self.cfg = cfg
        self.device = torch.device(cfg.device) if cfg.device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            # Some embedding checkpoints ship without an explicit pad token.
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token

        torch_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        model_kwargs = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        self.model = AutoModel.from_pretrained(
            self.model_id,
            dtype=torch_dtype,
            **model_kwargs,
        ).to(self.device)
        
        self.model.eval()

        self.model_name = Path(self.model_id).name
        self.revision = getattr(self.model.config, "_commit_hash", None) or getattr(
            self.model.config, "revision", None
        ) or "main"
        self.max_seq_length = cfg.max_length

    def _batch_to_texts(self, batch: object) -> list[str]:
        """Normalize dataloader or list batches into a list of string inputs."""
        if isinstance(batch, dict):
            # Most MTEB dataloaders return a dict with a "text" column.
            if "text" in batch:
                texts = batch["text"]
            else:
                # Fallback: grab the first column.
                texts = next(iter(batch.values()))
        elif isinstance(batch, (list, tuple)) and batch and isinstance(batch[0], dict):
            # List of dataset rows that each contain text.
            texts = [row.get("text", "") for row in batch]
        else:
            texts = batch

        if torch.is_tensor(texts):
            texts = texts.tolist()
        if isinstance(texts, (list, tuple)):
            return [str(x) for x in texts]
        return [str(texts)]

    def _encode_batch(self, batch_texts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            model_out = self.model(**tokens)
            pooled = mean_pool(model_out.last_hidden_state, tokens["attention_mask"])
            if self.cfg.normalize:
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.cpu()

    def _encode(self, texts: Sequence[str] | Iterable[str], batch_size: int) -> np.ndarray:
        outputs: list[torch.Tensor] = []

        if isinstance(texts, torch.utils.data.DataLoader):
            for batch in texts:
                batch_texts = self._batch_to_texts(batch)
                outputs.append(self._encode_batch(batch_texts))
        else:
            text_list = list(texts)
            for start in range(0, len(text_list), batch_size):
                batch_texts = [str(x) for x in text_list[start : start + batch_size]]
                outputs.append(self._encode_batch(batch_texts))

        if not outputs:
            return np.empty((0, self.model.config.hidden_size))
        return torch.cat(outputs, dim=0).numpy()

    def encode(self, sentences: Sequence[str], batch_size: int | None = None, **_) -> np.ndarray:
        return self._encode(sentences, batch_size or self.cfg.batch_size)


def run_mteb(model_id: str | Path, cfg: EvalConfig, dest: Path) -> list[dict]:
    dest.mkdir(parents=True, exist_ok=True)
    task_list = get_tasks(tasks=cfg.tasks)
    runner = MTEB(tasks=task_list)
    wrapper = HFEmbeddingModel(model_id, cfg)
    print(f"Running MTEB for {model_id} on {cfg.tasks or 'all tasks'} using {wrapper.device}")
    results = runner.run(model=wrapper, output_folder=str(dest), eval_splits=["test"])
    # Make results JSON-serializable (TaskResult -> dict)
    return [r.to_dict() if hasattr(r, "to_dict") else r for r in results]


def main() -> None:

    models = [("Qwen/Qwen3-Embedding-0.6B", "models/Qwen--Qwen3-Embedding-0.6B"), 
              ("HIT-TMG/KaLM-embedding-multilingual-mini-v1", "models/HIT-TMG--KaLM-embedding-multilingual-mini-v1")]
    
    for base_model, local_model in models:

        cfg = EvalConfig(
            local_model=local_model,
            base_model=base_model,
            tasks=DEFAULT_TASKS,
            output_root=DEFAULT_OUTPUT_ROOT,
            batch_size=DEFAULT_BATCH_SIZE,
            max_length=DEFAULT_MAX_LENGTH,
            normalize=DEFAULT_NORMALIZE,
            device=DEFAULT_DEVICE,
        )

        cfg.output_root.mkdir(parents=True, exist_ok=True)

        base_dest = cfg.output_root / "base" / cfg.base_model.replace("/", "--")
        local_dest = cfg.output_root / "local" / cfg.local_model.split("/")[1]

        base_results = run_mteb(cfg.base_model, cfg, base_dest)
        local_results = run_mteb(cfg.local_model, cfg, local_dest)

        comparison = {
            "base_model": cfg.base_model,
            "local_model": str(cfg.local_model),
            "tasks": cfg.tasks or "all",
            "batch_size": cfg.batch_size,
            "max_length": cfg.max_length,
            "normalize": cfg.normalize,
            "base_results": base_results,
            "local_results": local_results,
        }
        comparison_filename = f"comparison_{cfg.base_model.replace('/', '--')}.json"
        comparison_path = cfg.output_root / comparison_filename
        with comparison_path.open("w") as f:
            json.dump(comparison, f, indent=2, default=json_default)
        print(f"Wrote combined results to {comparison_path}")


if __name__ == "__main__":
    main()
