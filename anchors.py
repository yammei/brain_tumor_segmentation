import math
import torch

def generate_anchors(base_size=16, ratios=(0.5,1.0,2.0), scales=(8,16,32)):
    """
    Make A = len(ratios)*len(scales) base anchors centered at (0,0).
    Format: [x1,y1,x2,y2]
    """
    anchors = []
    for r in ratios:
        w = base_size * math.sqrt(1.0/r)
        h = base_size * math.sqrt(r)
        for s in scales:
            ws = w * s
            hs = h * s
            x1, y1 = -ws/2, -hs/2
            x2, y2 =  ws/2,  hs/2
            anchors.append([x1,y1,x2,y2])
    return torch.tensor(anchors, dtype=torch.float32)  # [A,4]

def meshgrid_anchors(feat_h, feat_w, stride, base_anchors):
    """
    Shift base anchors over the grid of the feature map.
    """
    device = base_anchors.device
    shifts_x = torch.arange(0, feat_w, device=device) * stride
    shifts_y = torch.arange(0, feat_h, device=device) * stride
    shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
    shifts = torch.stack((shift_x.reshape(-1), shift_y.reshape(-1),
                        shift_x.reshape(-1), shift_y.reshape(-1)), dim=1)  # [K,4]
    A = base_anchors.size(0)
    K = shifts.size(0)
    anchors = base_anchors.view(1,A,4) + shifts.view(K,1,4)
    return anchors.view(K*A, 4)  # [K*A,4]
