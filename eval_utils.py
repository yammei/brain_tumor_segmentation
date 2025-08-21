import torch
from torchvision.ops import box_iou
import numpy as np

@torch.no_grad()
def evaluate_ap50(model, data_loader, device, iou_thresh=0.5, score_thresholds=None):
    """
    Returns:
      - ap50: average precision @ IoU=0.5 over all classes (micro-averaged)
      - pr_at_05: dict with precision/recall at score=0.5 (or nearest threshold)
    """
    model.eval()
    if score_thresholds is None:
        score_thresholds = np.linspace(0.05, 0.95, 19)  # 19-point sweep

    # collect all predictions/gts across dataset
    all_scores = []
    all_matches = []
    total_gts = 0

    # also track P/R at ~0.5
    pr_fixed = {"tp": 0, "fp": 0, "fn": 0}
    fixed_thr = 0.5
    # loop
    for images, targets, _ in data_loader:
        images_t = torch.stack([im.to(device) for im in images])
        outs = model(images_t)  # list of dicts

        for out, tgt in zip(outs, targets):
            gt_boxes = tgt["boxes"].to(device)
            gt_labels = tgt["labels"].to(device)
            total_gts += gt_boxes.size(0)

            if out["boxes"].numel() == 0:
                # all GTs count as FN
                pr_fixed["fn"] += gt_boxes.size(0)
                continue

            # sort predictions by score desc
            scores = out["scores"].to(device)
            order = torch.argsort(scores, descending=True)
            pred_boxes = out["boxes"][order].to(device)
            pred_labels = out["labels"][order].to(device)
            scores = scores[order]

            # per-class matching but micro-aggregated
            matched_gt = set()
            for i in range(pred_boxes.size(0)):
                pb, pl, sc = pred_boxes[i], int(pred_labels[i].item()), float(scores[i].item())
                # match only within same class
                same_cls = (gt_labels == pl)
                if same_cls.any():
                    ious = box_iou(pb.view(1,4), gt_boxes[same_cls]).squeeze(0)
                    # map back to original gt index
                    candidates = torch.nonzero(same_cls).flatten()
                    j_rel = torch.argmax(ious).item()
                    j = int(candidates[j_rel].item())
                    iou = float(ious[j_rel].item())
                    is_match = (iou >= iou_thresh) and (j not in matched_gt)
                    all_scores.append(sc)
                    all_matches.append(1 if is_match else 0)
                    if sc >= fixed_thr:
                        if is_match:
                            pr_fixed["tp"] += 1
                            matched_gt.add(j)
                        else:
                            pr_fixed["fp"] += 1
                else:
                    # no GT of that class -> this is FP
                    all_scores.append(sc)
                    all_matches.append(0)
                    if sc >= fixed_thr:
                        pr_fixed["fp"] += 1

            # any GTs not matched at fixed threshold are FNs
            # (we already added TP above)
            matched_here = len([m for m in matched_gt])
            pr_fixed["fn"] += (gt_boxes.size(0) - matched_here)

    # compute precision-recall curve over thresholds
    if len(all_scores) == 0:
        ap50 = 0.0
        precision_05 = 0.0
        recall_05 = 0.0
    else:
        scores_np = np.array(all_scores)
        matches_np = np.array(all_matches, dtype=np.int32)
        ap_points = []
        for thr in score_thresholds:
            keep = scores_np >= thr
            if keep.sum() == 0:
                ap_points.append((0.0, 0.0))
                continue
            tp = matches_np[keep].sum()
            fp = keep.sum() - tp
            fn = total_gts - tp
            prec = tp / (tp + fp + 1e-9)
            rec  = tp / (tp + fn + 1e-9)
            ap_points.append((prec, rec))
        # 11-point VOC-like AP (interpolate precision at fixed recalls)
        recalls = np.array([p[1] for p in ap_points])
        precisions = np.array([p[0] for p in ap_points])
        # monotonic precision envelope
        for i in range(len(precisions) - 2, -1, -1):
            precisions[i] = max(precisions[i], precisions[i+1])
        # sample recalls at 0..1 step 0.1
        recall_samples = np.linspace(0.0, 1.0, 11)
        interp = []
        for r in recall_samples:
            # best precision where recall >= r
            mask = recalls >= r
            interp.append(precisions[mask].max() if mask.any() else 0.0)
        ap50 = float(np.mean(interp))

        # fixed P/R at 0.5
        tp, fp, fn = pr_fixed["tp"], pr_fixed["fp"], pr_fixed["fn"]
        precision_05 = tp / (tp + fp + 1e-9)
        recall_05    = tp / (tp + fn + 1e-9)

    return {
        "ap50": ap50,
        "precision@0.5": precision_05,
        "recall@0.5": recall_05,
    }