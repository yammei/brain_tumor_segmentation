import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, box_iou

from anchors import generate_anchors, meshgrid_anchors
from box_coder import encode_boxes, decode_boxes, clip_boxes_to_image

class RPNHead(nn.Module):
    def __init__(self, in_channels, num_anchors):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.obj_logits = nn.Conv2d(in_channels, num_anchors, 1)
        self.box_deltas = nn.Conv2d(in_channels, num_anchors*4, 1)
        for l in [self.conv, self.obj_logits, self.box_deltas]:
            nn.init.normal_(l.weight, std=0.01)
            nn.init.constant_(l.bias, 0)

    def forward(self, x):
        t = F.relu(self.conv(x))
        return self.obj_logits(t), self.box_deltas(t)

class RPN(nn.Module):
    def __init__(self, in_channels, stride=16,
                 ratios=(0.5,1.0,2.0), scales=(8,16,32),
                 pre_nms_topk=6000, post_nms_topk=1000,
                 nms_thresh=0.7, batch_size_per_image=256, positive_fraction=0.5):
        super().__init__()
        self.stride = stride
        self.base_anchors = generate_anchors(base_size=stride, ratios=ratios, scales=scales)
        self.head = RPNHead(in_channels, num_anchors=len(ratios)*len(scales))
        self.pre_nms_topk = pre_nms_topk
        self.post_nms_topk = post_nms_topk
        self.nms_thresh = nms_thresh
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction

    @staticmethod
    def _assign_labels(anchors, gt_boxes, pos_iou=0.7, neg_iou=0.3):
        # Match each anchor to best GT; label: 1 pos, 0 neg, -1 ignore
        if gt_boxes.numel() == 0:
            labels = anchors.new_full((anchors.size(0),), 0, dtype=torch.int64)
            matched = anchors.new_zeros((anchors.size(0),4))
            return labels, matched
        ious = box_iou(anchors, gt_boxes)  # [A,G]
        max_iou, matched_idx = ious.max(dim=1)
        labels = torch.full_like(max_iou, -1, dtype=torch.int64)
        labels[max_iou >= pos_iou] = 1
        labels[max_iou <  neg_iou] = 0
        matched = gt_boxes[matched_idx]
        return labels, matched

    def _sample(self, labels):
        # Subsample to fixed batch size with pos:neg ratio
        pos_idx = torch.nonzero(labels == 1).flatten()
        neg_idx = torch.nonzero(labels == 0).flatten()
        num_pos = int(self.batch_size_per_image * self.positive_fraction)
        num_pos = min(pos_idx.numel(), num_pos)
        num_neg = self.batch_size_per_image - num_pos
        num_neg = min(neg_idx.numel(), num_neg)
        perm_pos = pos_idx[torch.randperm(pos_idx.numel(), device=labels.device)[:num_pos]]
        perm_neg = neg_idx[torch.randperm(neg_idx.numel(), device=labels.device)[:num_neg]]
        sample_idx = torch.cat([perm_pos, perm_neg], dim=0)
        return sample_idx, perm_pos, perm_neg

    def forward(self, feat, images, targets=None):
        """
        feat: [B,C,Hf,Wf]; images: [B,3,H,W]
        returns: proposals (list of [N,4]), and loss dict if training
        """
        B, _, Hf, Wf = feat.shape
        device = feat.device
        obj_logits, box_deltas = self.head(feat)  # [B,A,Hf,Wf], [B,4A,Hf,Wf]

        A = self.base_anchors.size(0)
        base = self.base_anchors.to(device)
        anchors = meshgrid_anchors(Hf, Wf, self.stride, base)  # [K*A, 4]; K=Hf*Wf

        obj_logits = obj_logits.permute(0,2,3,1).reshape(B, -1)       # [B, K*A]
        box_deltas = box_deltas.permute(0,2,3,1).reshape(B, -1, 4)    # [B, K*A, 4]

        proposals = []
        losses = {}
        for b in range(B):
            scores = obj_logits[b].sigmoid()
            deltas = box_deltas[b]
            topk = min(self.pre_nms_topk, scores.numel())
            vals, idxs = scores.topk(topk, sorted=False)
            prop = decode_boxes(deltas[idxs], anchors[idxs])
            H, W = images.shape[-2:]
            prop = clip_boxes_to_image(prop, H, W)

            keep = nms(prop, vals, self.nms_thresh)
            keep = keep[:self.post_nms_topk]
            proposals.append(prop[keep])

        if self.training and targets is not None:
            rpn_cls_loss = torch.tensor(0.0, device=device)
            rpn_reg_loss = torch.tensor(0.0, device=device)
            for b in range(B):
                with torch.no_grad():
                    labels, matched = self._assign_labels(anchors, targets[b]["boxes"])
                    # sample
                    sample_idx, pos_idx, neg_idx = self._sample(labels)
                # classification loss (binary)
                logits = obj_logits[b][sample_idx]
                labels_s = labels[sample_idx].float()
                rpn_cls_loss = rpn_cls_loss + F.binary_cross_entropy_with_logits(logits, labels_s)

                # box regression loss for positives
                if pos_idx.numel() > 0:
                    deltas_pos = box_deltas[b][pos_idx]
                    targets_pos = encode_boxes(matched[pos_idx], anchors[pos_idx])
                    rpn_reg_loss = rpn_reg_loss + F.smooth_l1_loss(deltas_pos, targets_pos, beta=1/9, reduction='sum') / max(1, pos_idx.numel())

            losses = {"rpn_cls_loss": rpn_cls_loss / B, "rpn_reg_loss": rpn_reg_loss / B}

        return proposals, losses