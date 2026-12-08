from pathlib import Path

import torch


def save_checkpoint(path, model, optimizer=None, epoch=0, best_metric=None, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "best_metric": best_metric,
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(path, model=None, optimizer=None, map_location="cpu", strict=True):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint 不存在：{path}")
    ckpt = torch.load(path, map_location=map_location)
    state = ckpt.get("model", ckpt)
    if model is not None:
        model.load_state_dict(state, strict=strict)
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt

