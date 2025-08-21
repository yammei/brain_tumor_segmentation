import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align, nms, box_iou

from box_coder import encode_boxes, decode_boxes, clip_boxes_to_image

# two multi-layer perceptrons
class TwoMLPHead(nn.Module):
    def __init__(self, in_channels, pool_size=7, hidden=1024):
        super().__init__()
        # in_channels * pool_size * pool_size -> hidden -> hidden
        self.fc1 = nn.Linear(in_channels * pool_size * pool_size, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        for l in [self.fc1, self.fc2]:
            nn.init.normal_(l.weight, std=0.01); nn.init.constant_(l.bias, 0)

    def forward(self, x):
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x

# region of interests
class RoIHeads(nn.Module):
    def __init__(self, in_channels, num_classes,
                 batch_size_per_image=128, positive_fraction=0.25,
                 fg_iou_thresh=0.5, bg_iou_thresh=0.5, score_thresh=0.05,
                 nms_thresh=0.5, detections_per_img=100, pool_size=7):
        super().__init__()
        self.box_head = TwoMLPHead(in_channels, pool_size, hidden=1024)
        self.cls_score = nn.Linear(1024, num_classes)
        self.bbox_pred = nn.Linear(1024, num_classes * 4)
        nn.init.normal_(self.cls_score.weight, std=0.01); nn.init.constant_(self.cls_score.bias, 0)
        nn.init.normal_(self.bbox_pred.weight, std=0.001); nn.init.constant_(self.bbox_pred.bias, 0)

        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction
        self.fg_iou_thresh = fg_iou_thresh
        self.bg_iou_thresh = bg_iou_thresh
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.detections_per_img = detections_per_img
        self.pool_size = pool_size

    def assign_and_sample(self, proposals, gt_boxes, gt_labels):
        """
        Returns sampled proposals + matched gt for training.
        """
        labels_out, reg_targets_out, sampled_out = [], [], []
        for props, gtb, gtl in zip(proposals, gt_boxes, gt_labels):
            if gtb.numel() == 0:
                # All background
                num_bg = min(self.batch_size_per_image, props.size(0))
                perm = torch.randperm(props.size(0), device=props.device)[:num_bg]
                sampled_out.append(props[perm])
                labels_out.append(torch.zeros((num_bg,), dtype=torch.int64, device=props.device))
                reg_targets_out.append(torch.zeros((num_bg,4), dtype=torch.float32, device=props.device))
                continue

            ious = box_iou(props, gtb)  # [P,G]
            max_iou, m_idx = ious.max(dim=1)
            labels = gtl[m_idx]
            labels[max_iou < self.bg_iou_thresh] = 0  # background is 0
            # sample
            pos_idx = torch.nonzero(max_iou >= self.fg_iou_thresh).flatten()
            neg_idx = torch.nonzero((max_iou < self.bg_iou_thresh)).flatten()
            num_pos = int(self.batch_size_per_image * self.positive_fraction)
            num_pos = min(pos_idx.numel(), num_pos)
            num_neg = self.batch_size_per_image - num_pos
            num_neg = min(neg_idx.numel(), num_neg)
            perm_pos = pos_idx[torch.randperm(pos_idx.numel(), device=props.device)[:num_pos]]
            perm_neg = neg_idx[torch.randperm(neg_idx.numel(), device=props.device)[:num_neg]]
            keep = torch.cat([perm_pos, perm_neg], dim=0)

            sampled = props[keep]
            labels = labels[keep]
            # regression targets only for positives (others zero)
            reg_tgt = torch.zeros((keep.numel(),4), device=props.device, dtype=torch.float32)
            if perm_pos.numel() > 0:
                reg_tgt[:perm_pos.numel()] = encode_boxes(gtb[m_idx[perm_pos]], props[perm_pos])

            sampled_out.append(sampled)
            labels_out.append(labels)
            reg_targets_out.append(reg_tgt)
        return sampled_out, labels_out, reg_targets_out

    def forward(self, features, proposals, images, targets=None):
        """
        features: [B,C,Hf,Wf]; proposals: list of [N,4]
        targets: list of dicts with 'boxes' and 'labels' (labels in [1..K-1], 0=background)
        """
        B, C, Hf, Wf = features.shape
        device = features.device

        if self.training:
            gt_boxes = [t["boxes"].to(device) for t in targets]
            gt_labels = [t["labels"].to(device) for t in targets]
            sampled_props, sampled_labels, reg_targets = self.assign_and_sample(proposals, gt_boxes, gt_labels)
        else:
            sampled_props = proposals

        # RoIAlign
        # Build batch indices for roi_align: [idx, x1,y1,x2,y2]
        rois = []
        batch_ixs = []
        for b, props in enumerate(sampled_props):
            if props.numel() == 0:
                continue
            batch_ix = torch.full((props.size(0),1), b, device=device)
            rois.append(torch.cat([batch_ix, props], dim=1))
            batch_ixs.append(b)
        if len(rois) == 0:
            # degenerate case
            return [{"boxes": torch.empty((0,4), device=device),
                     "labels": torch.empty((0,), dtype=torch.int64, device=device),
                     "scores": torch.empty((0,), device=device)}], {}

        rois = torch.cat(rois, dim=0)  # [M,5]
        pooled = roi_align(features, rois, output_size=self.pool_size, spatial_scale=1/16, aligned=True)  # assumes stride=16

        # Head
        x = self.box_head(pooled)
        class_logits = self.cls_score(x)             # [M, K]
        bbox_deltas  = self.bbox_pred(x)             # [M, 4K]

        results = []
        losses = {}
        if self.training:
            # Build targets concat
            labels_cat = torch.cat([l for l in sampled_labels], dim=0) if len(sampled_labels)>1 else sampled_labels[0]
            reg_tgt_cat = torch.cat([r for r in reg_targets], dim=0) if len(reg_targets)>1 else reg_targets[0]

            # Classification loss
            losses["roi_cls_loss"] = F.cross_entropy(class_logits, labels_cat)

            # Box regression loss (only for positives)
            K = class_logits.shape[1]
            pos_mask = labels_cat > 0
            if pos_mask.any():
                # gather proper deltas per class
                # from [M, 4K] select [num_pos, 4] according to class
                inds = torch.arange(class_logits.size(0), device=device)
                pos_inds = inds[pos_mask]
                pos_labels = labels_cat[pos_mask]
                # index: 4 * class_id .. 4*class_id+4
                deltas_pos = bbox_deltas[pos_inds].view(-1, K, 4)[torch.arange(pos_inds.numel(), device=device), pos_labels]
                losses["roi_box_loss"] = F.smooth_l1_loss(deltas_pos, reg_tgt_cat[pos_mask], beta=1/9, reduction="sum") / max(1, pos_mask.sum())
            else:
                losses["roi_box_loss"] = torch.tensor(0.0, device=device)

        # Inference: decode, per image NMS
        if not self.training:
            start = 0
            for b, props in enumerate(sampled_props):
                P = props.size(0)
                if P == 0:
                    results.append({"boxes": torch.empty((0,4), device=device),
                                    "labels": torch.empty((0,), dtype=torch.int64, device=device),
                                    "scores": torch.empty((0,), device=device)})
                    continue
                cls_logits_b = class_logits[start:start+P]
                bbox_deltas_b = bbox_deltas[start:start+P]
                start += P

                scores = cls_logits_b.softmax(dim=1)  # [P,K]
                # skip background id=0
                boxes_per_class = []
                labels_per_class = []
                scores_per_class = []
                for c in range(1, scores.size(1)):
                    sc = scores[:, c]
                    keep = sc > self.score_thresh
                    if keep.sum() == 0: 
                        continue
                    deltas_c = bbox_deltas_b[keep].view(-1, scores.size(1), 4)[:, c]
                    boxes_c = decode_boxes(deltas_c, props[keep])
                    # NMS
                    keep2 = nms(boxes_c, sc[keep], self.nms_thresh)[:self.detections_per_img]
                    boxes_per_class.append(boxes_c[keep2])
                    labels_per_class.append(torch.full((keep2.numel(),), c, dtype=torch.int64, device=device))
                    scores_per_class.append(sc[keep][keep2])

                if len(boxes_per_class) == 0:
                    results.append({"boxes": torch.empty((0,4), device=device),
                                    "labels": torch.empty((0,), dtype=torch.int64, device=device),
                                    "scores": torch.empty((0,), device=device)})
                else:
                    boxes_all  = torch.cat(boxes_per_class, dim=0)
                    labels_all = torch.cat(labels_per_class, dim=0)
                    scores_all = torch.cat(scores_per_class, dim=0)
                    H, W = images.shape[-2:]
                    boxes_all = clip_boxes_to_image(boxes_all, H, W)
                    results.append({"boxes": boxes_all, "labels": labels_all, "scores": scores_all})

        return results, losses