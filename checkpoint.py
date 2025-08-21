import torch
import os

def save_checkpoint(path, model, optimizer, epoch, history=None, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "history": history or {},
        "extra": extra or {},
    }
    torch.save(payload, path)

def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    epoch = ckpt.get("epoch", -1)
    history = ckpt.get("history", {})
    extra = ckpt.get("extra", {})
    return epoch, history, extra
