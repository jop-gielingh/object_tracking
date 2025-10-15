"""
Box operations and IOU/CIOU utilities used by training and evaluation.

Conventions:
- Boxes are represented in either xywh ([x,y,w,h]) or xyxy ([x1,y1,x2,y2]).
- All tensors are PyTorch tensors.
"""
import math
import torch
import torch.nn.functional as F


def xywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [x,y,w,h] to [x1,y1,x2,y2] keeping leading dims."""
    x, y, w, h = boxes.unbind(-1)
    return torch.stack([x, y, x + w, y + h], dim=-1)


def xyxy_to_xywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert [x1,y1,x2,y2] to [x,y,w,h] keeping leading dims."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([x1, y1, x2 - x1, y2 - y1], dim=-1)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between two sets of xyxy boxes.

    Args:
        boxes1: [N,4]
        boxes2: [M,4]
    Returns:
        IoU matrix [N,M]
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter + 1e-6
    return inter / union


def ciou_loss(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Complete IoU (CIoU) loss for paired xyxy boxes.

    boxes1[i] is compared with boxes2[i]; returns a vector of losses.
    """
    iou = box_iou(boxes1, boxes2).diag()  # pairwise
    # enclosing box
    lt = torch.min(boxes1[:, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, 2:], boxes2[:, 2:])
    c2 = ((rb - lt) ** 2).sum(-1).clamp(min=1e-6)
    # centers
    c1 = (boxes1[:, :2] + boxes1[:, 2:]) / 2
    c2c = (boxes2[:, :2] + boxes2[:, 2:]) / 2
    rho2 = ((c1 - c2c) ** 2).sum(-1)
    # aspect ratio
    w1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=1e-6)
    h1 = (boxes1[:, 3] - boxes1[:, 1]).clamp(min=1e-6)
    w2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=1e-6)
    h2 = (boxes2[:, 3] - boxes2[:, 1]).clamp(min=1e-6)
    v = (4 / math.pi**2) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)) ** 2
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-6)
    ciou = iou - (rho2 / c2 + alpha * v)
    return 1 - ciou
