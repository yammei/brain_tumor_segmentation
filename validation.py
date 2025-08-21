import os
import json
import random
import argparse
from datetime import datetime

import torch
import torchvision.transforms.functional as TF
from PIL import ImageDraw

from coco_dataset import COCODetectionDataset
from faster_rcnn import FasterRCNN as FasterRCNNScratch
from checkpoint import load_checkpoint

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def draw_boxes(pil_img, boxes, labels, scores, idx_to_name, score_thresh=0.5, max_dets=50):
    """Draw predicted boxes (xyxy) on a PIL image."""
    draw = ImageDraw.Draw(pil_img)
    count = 0
    for box, label, score in zip(boxes, labels, scores):
        if score < score_thresh:
            continue
        if count >= max_dets:
            break
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        # rectangle + caption
        draw.rectangle([x1, y1, x2, y2], width=3)
        name = idx_to_name.get(int(label), f"id:{int(label)}")
        draw.text((x1, max(0, y1 - 12)), f"{name} {score:.2f}")
        count += 1
    return pil_img

def main():
    ap = argparse.ArgumentParser(description="Validate a random image from archive/valid")
    ap.add_argument("--root", default="archive", help="dataset root (default: archive)")
    ap.add_argument("--split", default="valid", help="split name (default: valid)")
    ap.add_argument("--ann", default="archive/valid/_annotations.coco.json",
                    help="annotation json for the split")
    ap.add_argument("--ckpt", default="checkpoints/best.pth", help="checkpoint path")
    ap.add_argument("--score-thr", type=float, default=0.5, help="score threshold for drawing")
    ap.add_argument("--max-dets", type=int, default=50, help="max detections to draw")
    ap.add_argument("--seed", type=int, default=None, help="rng seed for image choice")
    ap.add_argument("--outdir", default="outputs", help="where to save outputs")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # dataset (no loader needed; we read a single item)
    ds = COCODetectionDataset(root=args.root, split=args.split, ann_file=args.ann)
    num_classes = 1 + len(ds.idx_to_name)

    # random index
    if args.seed is not None:
        random.seed(args.seed)
    idx = random.randrange(len(ds))
    img_t, tgt, img_path = ds[idx]

    # model
    model = FasterRCNNScratch(num_classes=num_classes).to(DEVICE)
    if not os.path.isfile(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    load_checkpoint(args.ckpt, model, optimizer=None, map_location=DEVICE)
    model.eval()

    # run inference
    with torch.no_grad():
        out = model(img_t.unsqueeze(0).to(DEVICE))[0]  # single image

    # convert to PIL for drawing
    pil_img = TF.to_pil_image(img_t)
    pil_img = draw_boxes(
        pil_img,
        out["boxes"].cpu(),
        out["labels"].cpu(),
        out["scores"].cpu(),
        ds.idx_to_name,
        score_thresh=args.score_thr,
        max_dets=args.max_dets,
    )

    # filenames
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.splitext(os.path.basename(img_path))[0]
    out_img_path = os.path.join(args.outdir, f"{base}_pred_{stamp}.jpg")
    out_json_path = os.path.join(args.outdir, f"{base}_pred_{stamp}.json")

    # save visualization
    pil_img.save(out_img_path)

    # save detections (handy for debugging / later eval)
    dets = []
    for box, label, score in zip(out["boxes"].cpu().tolist(),
                                 out["labels"].cpu().tolist(),
                                 out["scores"].cpu().tolist()):
        dets.append({
            "image_path": img_path,
            "label": int(label),
            "label_name": ds.idx_to_name.get(int(label), f"id:{int(label)}"),
            "score": float(score),
            "bbox_xyxy": [float(v) for v in box],  # [x1,y1,x2,y2]
        })
    with open(out_json_path, "w") as f:
        json.dump({"image_path": img_path, "detections": dets}, f, indent=2)

    print(f"✓ Image: {img_path}")
    print(f"✓ Saved visualization → {out_img_path}")
    print(f"✓ Saved detections JSON → {out_json_path}")
    print(f"Shown detections: score ≥ {args.score_thr}, max {args.max_dets}")

if __name__ == "__main__":
    main()
