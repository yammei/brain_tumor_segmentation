import torch

# encode and decode boxes
def clip_boxes_to_image(boxes, h, w):
    boxes[:, 0::2].clamp_(min=0, max=w-1)
    boxes[:, 1::2].clamp_(min=0, max=h-1)
    return boxes

def encode_boxes(gt, anchors, weights=(1.0,1.0,1.0,1.0)):
    # gt/anchors: [N,4] in xyxy
    ax = (anchors[:,0] + anchors[:,2]) * 0.5
    ay = (anchors[:,1] + anchors[:,3]) * 0.5
    aw = (anchors[:,2] - anchors[:,0]).clamp(min=1.0)
    ah = (anchors[:,3] - anchors[:,1]).clamp(min=1.0)

    gx = (gt[:,0] + gt[:,2]) * 0.5
    gy = (gt[:,1] + gt[:,3]) * 0.5
    gw = (gt[:,2] - gt[:,0]).clamp(min=1.0)
    gh = (gt[:,3] - gt[:,1]).clamp(min=1.0)

    wx, wy, ww, wh = weights
    tx = wx * (gx - ax) / aw
    ty = wy * (gy - ay) / ah
    tw = ww * torch.log(gw / aw)
    th = wh * torch.log(gh / ah)
    return torch.stack([tx,ty,tw,th], dim=1)

def decode_boxes(deltas, anchors, weights=(1.0,1.0,1.0,1.0)):
    wx, wy, ww, wh = weights
    ax = (anchors[:,0] + anchors[:,2]) * 0.5
    ay = (anchors[:,1] + anchors[:,3]) * 0.5
    aw = (anchors[:,2] - anchors[:,0]).clamp(min=1.0)
    ah = (anchors[:,3] - anchors[:,1]).clamp(min=1.0)

    dx = deltas[:,0] / wx
    dy = deltas[:,1] / wy
    dw = deltas[:,2] / ww
    dh = deltas[:,3] / wh

    px = dx * aw + ax
    py = dy * ah + ay
    pw = torch.exp(dw).clamp(max=1e4) * aw
    ph = torch.exp(dh).clamp(max=1e4) * ah

    x1 = px - 0.5*pw
    y1 = py - 0.5*ph
    x2 = px + 0.5*pw
    y2 = py + 0.5*ph
    return torch.stack([x1,y1,x2,y2], dim=1)