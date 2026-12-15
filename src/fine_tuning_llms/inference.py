from __future__ import annotations

import argparse
import json
import math
from numbers import Integral
from pathlib import Path

import torch
from peft import AutoPeftModelForSequenceClassification
from transformers import AutoTokenizer, PreTrainedTokenizerBase


PredictionRecord = dict[str, str | float | bool]


def _auto_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_adapter(
    adapter_dir: Path,
    device: str = "auto",
) -> tuple[AutoPeftModelForSequenceClassification, PreTrainedTokenizerBase, torch.device]:
    selected_device = _auto_device() if device == "auto" else torch.device(device)
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    model = AutoPeftModelForSequenceClassification.from_pretrained(adapter_dir)
    model.to(selected_device)
    model.eval()
    return model, tokenizer, selected_device


def predict(
    texts: list[str],
    model: AutoPeftModelForSequenceClassification,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    max_length: int = 256,
    positive_threshold: float = 0.5,
    batch_size: int = 16,
    abstain_below: float | None = None,
) -> list[PredictionRecord]:
    texts = _clean_texts(texts)
    if isinstance(max_length, bool) or not isinstance(max_length, Integral) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if not math.isfinite(positive_threshold) or positive_threshold <= 0 or positive_threshold >= 1:
        raise ValueError("positive_threshold must be between 0 and 1")
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if abstain_below is not None and (not math.isfinite(abstain_below) or not 0.5 <= abstain_below < 1.0):
        raise ValueError("abstain_below must be in [0.5, 1)")

    records = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            logits = model(**encoded).logits
            if logits.shape != (len(batch_texts), 2) or not torch.isfinite(logits).all():
                raise ValueError("model logits must be finite with shape (batch_size, 2)")
            probabilities = torch.softmax(logits, dim=-1)
        positive_probability = probabilities[:, 1].cpu().tolist()
        predictions = [
            1 if score >= positive_threshold else 0
            for score in positive_probability
        ]
        confidence = [
            score if label == 1 else 1.0 - score
            for label, score in zip(predictions, positive_probability)
        ]
        entropy_bits = [
            float(-sum(
                float(probability) * math.log2(max(float(probability), 1e-12))
                for probability in row
                if probability > 0
            ))
            for row in probabilities.cpu().tolist()
        ]
        for text, label, score, score_for_positive, entropy in zip(
            batch_texts,
            predictions,
            confidence,
            positive_probability,
            entropy_bits,
        ):
            abstained = abstain_below is not None and score < abstain_below
            records.append(
                {
                    "text": text,
                    "label": (
                        "abstain"
                        if abstained
                        else "positive" if label == 1 else "negative"
                    ),
                    "abstained": abstained,
                    "confidence": float(score),
                    "positive_probability": float(score_for_positive),
                    "positive_threshold": positive_threshold,
                    "decision_margin": float(abs(score_for_positive - positive_threshold)),
                    "entropy_bits": float(entropy),
                }
            )
    return records


def _clean_texts(texts: list[str]) -> list[str]:
    if not texts:
        raise ValueError("at least one text is required")
    cleaned = [text.strip() for text in texts]
    if any(not text for text in cleaned):
        raise ValueError("texts must not be empty")
    return cleaned


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run sentiment inference with a LoRA adapter.")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--text", nargs="+", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--positive-threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--abstain-below", type=float)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    model, tokenizer, device = load_adapter(args.adapter_dir, args.device)
    print(
        json.dumps(
            predict(
                args.text,
                model,
                tokenizer,
                device,
                args.max_length,
                args.positive_threshold,
                args.batch_size,
                args.abstain_below,
            ),
            indent=2,
        )
    )
