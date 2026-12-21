
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from torch.utils.data import DataLoader

import hashlib 
import json
def checkpoint_fingerprint(spec: dict[str, Any]) -> str:
    raw = json.dumps(spec, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]

def resolve_device(device: str | None = None) -> torch.device:
    """Return the requested torch.device, defaulting to CUDA if available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """Run a single training epoch over a dict-yielding DataLoader."""
    model.train()
    start = time.time()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return {
        "loss": running_loss / total if total > 0 else 0.0,
        "accuracy": correct / total if total > 0 else 0.0,
        "time_sec": time.time() - start,
    }


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a classifier and return loss, accuracy, balanced accuracy, and raw predictions."""
    model.eval()
    running_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []
    all_centers: list[int] = []

    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)

            running_loss += loss.item() * targets.size(0)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())
            if "center" in batch:
                all_centers.extend(batch["center"].tolist())

    total = len(all_targets)
    avg_loss = running_loss / total if total > 0 else 0.0
    acc = float(accuracy_score(all_targets, all_preds)) if total > 0 else float("nan")
    try:
        bal_acc = (
            float(balanced_accuracy_score(all_targets, all_preds))
            if total > 0
            else float("nan")
        )
    except Exception:
        bal_acc = float("nan")

    return {
        "n": total,
        "loss": avg_loss,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "preds": all_preds,
        "targets": all_targets,
        "centers": all_centers,
    }


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    metadata: dict[str, Any],
    *,
    expected_spec: dict[str, Any] | None = None,
) -> None:
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "timestamp": time.time(),
        **metadata,
    }
    if expected_spec is not None:
        payload["config_spec"] = expected_spec
        payload["config_hash"] = checkpoint_fingerprint(expected_spec)
    torch.save(payload, ckpt_path)



def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    device: torch.device,
    *,
    expected_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"Invalid checkpoint structure in {ckpt_path}")

    if expected_spec is not None:
        expected_hash = checkpoint_fingerprint(expected_spec)
        stored_hash = payload.get("config_hash")
        if stored_hash != expected_hash:
            raise ValueError(
                f"Checkpoint config mismatch for {ckpt_path.name}: "
                f"expected {expected_hash}, found {stored_hash}"
            )

    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    return payload