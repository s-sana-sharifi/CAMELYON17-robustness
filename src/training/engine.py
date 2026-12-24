import time
import json
import hashlib
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score


def checkpoint_fingerprint(spec):
    raw = json.dumps(spec, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def resolve_device(device=None):
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    t0 = time.time()
    tot_loss = 0.0
    correct = 0
    n = 0

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        targs = batch['target'].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(imgs)
        loss = criterion(logits, targs)
        loss.backward()
        optimizer.step()

        bs = targs.size(0)
        tot_loss += loss.item() * bs
        preds = logits.argmax(dim=1)
        correct += (preds == targs).sum().item()
        n += bs

    if n > 0:
        avg_loss = tot_loss / n
        acc = correct / n
    else:
        avg_loss = 0.0
        acc = 0.0

    res = {
        "loss": avg_loss,
        "accuracy": acc,
        "time_sec": time.time() - t0,
    }
    return res


def evaluate_classifier(model, loader, criterion, device):
    model.eval()
    tot_loss = 0.0
    preds_all = []
    targs_all = []
    centers_all = []

    with torch.inference_mode():
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=True)
            targs = batch["target"].to(device, non_blocking=True)

            logits = model(imgs)
            loss = criterion(logits, targs)

            tot_loss += loss.item() * targs.size(0)
            preds = logits.argmax(dim=1)

            preds_all.extend(preds.cpu().tolist())
            targs_all.extend(targs.cpu().tolist())
            if "center" in batch:
                centers_all.extend(batch["center"].tolist())

    n = len(targs_all)
    if n > 0:
        avg_loss = tot_loss / n
        acc = float(accuracy_score(targs_all, preds_all))
        # can fail if only one class shows up in split
        try:
            bal_acc = float(balanced_accuracy_score(targs_all, preds_all))
        except Exception:
            bal_acc = float("nan")
    else:
        avg_loss = 0.0
        acc = float("nan")
        bal_acc = float("nan")

    out = {
        "n": n,
        "loss": avg_loss,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "preds": preds_all,
        "targets": targs_all,
        "centers": centers_all,
    }
    return out


def save_checkpoint(path, model, metadata, *, expected_spec=None):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "timestamp": time.time(),
        **metadata,
    }
    if expected_spec is not None:
        payload["config_spec"] = expected_spec
        payload["config_hash"] = checkpoint_fingerprint(expected_spec)
    torch.save(payload, p)


def load_checkpoint(path, model, device, *, expected_spec=None):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint not found: {p}")

    # weights_only=False needed for metdata dict on newer torch
    payload = torch.load(p, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"invalid checkpoint in {p}")

    if expected_spec is not None:
        exp_hash = checkpoint_fingerprint(expected_spec)
        got_hash = payload.get("config_hash")
        if got_hash != exp_hash:
            raise ValueError(f"config mismatch for {p.name}: expected {exp_hash}, got {got_hash}")

    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    return payload