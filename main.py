import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from PIL import ImageDraw

from coco_dataset import COCODetectionDataset, coco_collate_fn
from faster_rcnn import FasterRCNN as FasterRCNNScratch
from eval_utils import evaluate_ap50
from plot_utils import plot_history
from checkpoint import save_checkpoint, load_checkpoint

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = "checkpoints"
BEST_CKPT = os.path.join(CKPT_DIR, "best.pth")
LAST_CKPT = os.path.join(CKPT_DIR, "last.pth")

if __name__ == "__main__":
    debug_mode = True

    torch.manual_seed(0)

    # 1) Point to your data
    root = "archive"
    SPL_TRN = "train"
    SPL_TST = "test"
    SPL_VAL = "valid"

    # 2) Build datasets & loaders
    train_ds = COCODetectionDataset(root=root, split=SPL_TRN, ann_file="archive/train/_annotations.coco.json")
    test_ds  = COCODetectionDataset(root=root, split=SPL_TST, ann_file="archive/test/_annotations.coco.json")
    val_ds   = COCODetectionDataset(root=root, split=SPL_VAL, ann_file="archive/valid/_annotations.coco.json")

    print("Num classes (excl. background):", len(train_ds.idx_to_name))
    print("Class idx→name:", train_ds.idx_to_name)

    if debug_mode:
        N = 20  # number of images
        train_ds_small = Subset(train_ds, range(N))
        val_ds_small   = Subset(val_ds, range(5))

        train_loader = DataLoader(train_ds_small, batch_size=2, shuffle=True,
                                num_workers=2, collate_fn=coco_collate_fn)
        val_loader   = DataLoader(val_ds_small, batch_size=2, shuffle=False,
                                num_workers=2, collate_fn=coco_collate_fn)
    else:
        train_loader = DataLoader(train_ds, batch_size=2, shuffle=True,  num_workers=2, collate_fn=coco_collate_fn, pin_memory=True)
        val_loader   = DataLoader(val_ds,   batch_size=2, shuffle=False, num_workers=2, collate_fn=coco_collate_fn, pin_memory=True)

    # 3) Model + optimizer
    num_classes = 1 + len(train_ds.idx_to_name)
    model = FasterRCNNScratch(num_classes=num_classes).to(DEVICE)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                          lr=5e-3, momentum=0.9, weight_decay=5e-4)

    start_epoch = 0
    history = {"epoch": [], "train_loss": [], "ap50": [], "prec05": [], "rec05": []}
    if os.path.isfile(LAST_CKPT):
        ep, old_hist, _ = load_checkpoint(LAST_CKPT, model, opt, map_location=DEVICE)
        if ep >= 0:
            start_epoch = ep + 1
            # merge old history
            for k, v in old_hist.items():
                history[k] = v

    # 4) Train a few epochs on real data
    EPOCHS = 1
    best_ap = -1.0

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        running = 0.0
        count = 0
        for i, (images, targets, _) in enumerate(train_loader):
            images  = [img.to(DEVICE) for img in images]
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

            opt.zero_grad()
            loss_dict = model(torch.stack(images), targets)
            loss = sum(loss_dict.values())
            loss.backward()
            opt.step()

            running += loss.item()
            count += 1
            if (i + 1) % 50 == 0:
                print(f"epoch {epoch} iter {i+1}/{len(train_loader)} "
                        + ", ".join([f"{k}={v.item():.3f}" for k, v in loss_dict.items()])
                        + f" | total={running/50:.3f}")
                running = 0.0

        avg_train_loss = (running / max(1, count)) if count > 0 else float("nan")

        # --- validation ---
        val_metrics = evaluate_ap50(model, val_loader, DEVICE, iou_thresh=0.5)
        ap50 = val_metrics["ap50"]
        prec05 = val_metrics["precision@0.5"]
        rec05  = val_metrics["recall@0.5"]
        print(f"[epoch {epoch}] loss={avg_train_loss:.4f} | AP@0.5={ap50:.3f}  P@0.5={prec05:.3f}  R@0.5={rec05:.3f}")

        # --- log history & plots ---
        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train_loss)
        history["ap50"].append(ap50)
        history["prec05"].append(prec05)
        history["rec05"].append(rec05)
        plot_history(history, out_dir="outputs")

        # --- checkpointing ---
        save_checkpoint(LAST_CKPT, model, opt, epoch, history=history)

        if ap50 > best_ap:
            best_ap = ap50
            save_checkpoint(BEST_CKPT, model, opt, epoch, history=history, extra={"best_ap50": best_ap})
            print(f"★ New best AP@0.5 = {best_ap:.3f}. Saved {BEST_CKPT}.")