import torch
import torch.nn as nn

from cnn import CNN as CnnBackbone
from rpn import RPN
from box_regressor import RoIHeads

class FasterRCNN(nn.Module):
    def __init__(self, num_classes, backbone=None):
        super().__init__()
        self.backbone = backbone if backbone is not None else CnnBackbone(c_out=256)
        self.rpn = RPN(in_channels=self.backbone.out_channels, stride=16)
        self.roi_heads = RoIHeads(in_channels=self.backbone.out_channels, num_classes=num_classes)

    def forward(self, images, targets=None):
        """
        images: Tensor [B,3,H,W]; targets: list of dicts {boxes:[N,4], labels:[N]}
        Training: returns loss dict. Inference: returns detections.
        """
        features = self.backbone(images)
        proposals, rpn_losses = self.rpn(features, images, targets)
        detections, roi_losses = self.roi_heads(features, proposals, images, targets)

        if self.training:
            losses = {}
            losses.update(rpn_losses)
            losses.update(roi_losses)
            return losses
        return detections
