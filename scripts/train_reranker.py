"""MAINTiDOC Étape 2 (L2.4) — Fine-tune and version a compact multilingual reranker.

Trains a multilingual cross-encoder (default:
``cross-encoder/mmarco-mMiniLMv2-L12-H384-v1``, ~117M params, multilingual EN/FR,
fits comfortably in 4 GB VRAM) on the document-split L2.3 dataset produced by
``scripts/build_reranker_dataset.py``.

Saves:
- Versioned model directory: ``models/reranker/maintidoc-reranker-<version>/``
- ``training_manifest.json`` with dataset hashes, split counts, hyperparameters,
  and dev-set validation metrics.

Example:
    poetry run python scripts/train_reranker.py --version v1 --epochs 2 --batch-size 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from sentence_transformers import CrossEncoder
from torch.utils.data import DataLoader, Dataset

DEFAULT_DATASET_DIR = Path("data/annotations/finetuning/reranker_dataset_v1")
DEFAULT_BASE_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_OUTPUT_ROOT = Path("models/reranker")
SEED = 20261231


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def verify_no_document_leakage(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> None:
    """Assert strict document-level separation across train, dev, and test."""
    def doc_set(rows: list[dict[str, Any]]) -> set[str]:
        docs: set[str] = set()
        for r in rows:
            docs.add(r["positive"]["document_sha256"])
            for neg in r.get("hard_negatives", []):
                docs.add(neg["document_sha256"])
        return docs

    tr, dv, te = doc_set(train_rows), doc_set(dev_rows), doc_set(test_rows)
    if tr & dv:
        raise ValueError(f"Document leakage detected between train and dev: {len(tr & dv)} docs")
    if tr & te:
        raise ValueError(f"Document leakage detected between train and test: {len(tr & te)} docs")
    if dv & te:
        raise ValueError(f"Document leakage detected between dev and test: {len(dv & te)} docs")


def build_training_pairs(
    rows: list[dict[str, Any]],
    *,
    max_negatives_per_query: int = 3,
    seed: int = SEED,
) -> list[tuple[str, str, float]]:
    """Convert JSONL query rows into balanced (query, passage, label) pairs."""
    pairs: list[tuple[str, str, float]] = []
    for row in rows:
        query = row["query"]
        pos_text = row["positive"]["text"]
        pairs.append((query, pos_text, 1.0))
        for neg in row.get("hard_negatives", [])[:max_negatives_per_query]:
            pairs.append((query, neg["text"], 0.0))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs


class PairDataset(Dataset):
    """Lightweight dataset of (query, passage, binary_label) pairs."""

    def __init__(self, pairs: list[tuple[str, str, float]]) -> None:
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str, float]:
        return self.pairs[idx]


def train_cross_encoder_pytorch(
    model: CrossEncoder,
    pairs: list[tuple[str, str, float]],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    max_length: int,
    device: str,
    use_amp: bool,
) -> list[float]:
    """Fine-tune a CrossEncoder with BCEWithLogitsLoss using pure PyTorch (no datasets/Trainer dependency)."""
    tokenizer = model.tokenizer
    net = model.model
    net.to(device)
    net.train()

    def collate(batch: list[tuple[str, str, float]]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        queries = [b[0] for b in batch]
        docs = [b[1] for b in batch]
        labels = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        enc = tokenizer(
            queries,
            docs,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return enc, labels

    loader = DataLoader(PairDataset(pairs), batch_size=batch_size, shuffle=True, collate_fn=collate)
    total_steps = max(1, len(loader) * epochs)
    warmup_steps = math.ceil(total_steps * 0.1)

    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epoch_losses: list[float] = []
    for epoch in range(1, epochs + 1):
        net.train()
        running_loss = 0.0
        for step, (enc, labels) in enumerate(loader, start=1):
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = net(**enc).logits.squeeze(-1)
                loss = loss_fn(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item())
            if step % 100 == 0 or step == len(loader):
                print(
                    f"  Epoch {epoch}/{epochs} | Step {step}/{len(loader)} | "
                    f"Avg Loss: {running_loss / step:.4f}",
                    flush=True,
                )
        epoch_losses.append(round(running_loss / max(1, len(loader)), 6))

    net.eval()
    return epoch_losses


def evaluate_dev_mrr(
    model: CrossEncoder,
    dev_rows: list[dict[str, Any]],
    batch_size: int = 16,
) -> float:
    """Quick MRR check on dev rows (1 positive + its mined hard negatives)."""
    if not dev_rows:
        return 0.0
    rr_sum = 0.0
    for row in dev_rows:
        query = row["query"]
        docs = [row["positive"]["text"]] + [n["text"] for n in row.get("hard_negatives", [])]
        scores = model.predict(
            [(query, d) for d in docs],
            batch_size=batch_size,
            show_progress_bar=False,
        )
        ranked = sorted(range(len(docs)), key=lambda i: float(scores[i]), reverse=True)
        rank = ranked.index(0) + 1
        rr_sum += 1.0 / rank
    return round(rr_sum / len(dev_rows), 6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--max-negatives", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    root = args.root.resolve()
    dataset_dir = args.dataset_dir if args.dataset_dir.is_absolute() else (root / args.dataset_dir)
    output_root = args.output_root if args.output_root.is_absolute() else (root / args.output_root)
    output_dir = output_root / f"maintidoc-reranker-{args.version}"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = dataset_dir / "train.jsonl"
    dev_path = dataset_dir / "dev.jsonl"
    test_path = dataset_dir / "test.jsonl"
    for p in (train_path, dev_path, test_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing dataset split: {p}")

    train_rows = load_jsonl(train_path)
    dev_rows = load_jsonl(dev_path)
    test_rows = load_jsonl(test_path)
    verify_no_document_leakage(train_rows, dev_rows, test_rows)

    pairs = build_training_pairs(
        train_rows,
        max_negatives_per_query=args.max_negatives,
        seed=args.seed,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    print(f"MAINTiDOC L2.4 — Fine-tuning reranker ({args.base_model})", flush=True)
    print(
        f"Device: {device} | AMP: {use_amp} | Train queries: {len(train_rows)} "
        f"| Train pairs: {len(pairs)} | Dev queries: {len(dev_rows)}",
        flush=True,
    )

    model = CrossEncoder(
        args.base_model,
        num_labels=1,
        max_length=args.max_length,
        device=device,
    )

    dev_mrr_before = evaluate_dev_mrr(model, dev_rows, batch_size=max(8, args.batch_size))
    print(f"Dev MRR (before fine-tuning): {dev_mrr_before:.4f}", flush=True)

    epoch_losses = train_cross_encoder_pytorch(
        model,
        pairs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        device=device,
        use_amp=use_amp,
    )

    dev_mrr_after = evaluate_dev_mrr(model, dev_rows, batch_size=max(8, args.batch_size))
    print(f"Dev MRR (after fine-tuning):  {dev_mrr_after:.4f}", flush=True)

    model.save(str(output_dir))

    manifest = {
        "version": args.version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": args.base_model,
        "output_dir": str(output_dir),
        "device": device,
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "max_length": args.max_length,
            "max_negatives_per_query": args.max_negatives,
            "use_amp": use_amp,
            "seed": args.seed,
        },
        "epoch_losses": epoch_losses,
        "dataset": {
            "dir": str(dataset_dir),
            "train_sha256": sha256_file(train_path),
            "dev_sha256": sha256_file(dev_path),
            "test_sha256": sha256_file(test_path),
            "train_queries": len(train_rows),
            "train_pairs": len(pairs),
            "dev_queries": len(dev_rows),
            "test_queries": len(test_rows),
        },
        "dev_mrr_before": dev_mrr_before,
        "dev_mrr_after": dev_mrr_after,
        "dev_mrr_delta": round(dev_mrr_after - dev_mrr_before, 6),
        "note": "Observed dev metrics on held-out manuals; run scripts/evaluate_reranker.py for final test nDCG@5 and MRR@10.",
    }
    (output_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved versioned reranker to {output_dir}")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
