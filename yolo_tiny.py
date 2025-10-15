"""
Minimal YOLO-style detector with mask prototypes (inspired by YOLOv5-seg).

Design goals:
- Keep the model small and readable while preserving the gist of modern YOLO heads.
- Single stride head (stride=32) to simplify shape math and decoding.
- Anchor-free outputs: each spatial cell predicts
  [obj, cx, cy, w, h, cls(C), mask_coeffs(K)].
- Prototype masks are produced once per image and combined via per-detection coefficients.

Main APIs:
- `forward(x)` -> (pred, protos)
- `decode(pred, img_size, conf_thres)` -> per-image lists of boxes/scores/labels/coeffs
- `build_masks(protos, coeffs, boxes, img_shape)` -> masks aligned to image space
"""
import math
from typing import Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNAct(nn.Module):
    """Conv2d + BatchNorm + SiLU (with padding inferred from kernel)."""
    def __init__(self, c1, c2, k=3, s=1, p=None):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class CSPBlock(nn.Module):
    """A very small CSP-like block using stacked ConvBNAct layers.

    This is a placeholder for a richer residual/CSP design; kept compact
    for readability and brevity.
    """
    def __init__(self, c, n=1):
        super().__init__()
        m = []
        for _ in range(n):
            m += [ConvBNAct(c, c), ConvBNAct(c, c, k=1)]
        self.m = nn.Sequential(*m)
    def forward(self, x):
        return self.m(x)

class YoloTinySeg(nn.Module):
    """Tiny YOLO-like detector with segmentation prototypes.

    Args:
        num_classes: number of detection classes
        mask_dim: number of prototype channels (coeff dimensions)
        proto_channels: intermediate channels for prototype head
    """
    def __init__(self, num_classes: int = 1, mask_dim: int = 32, proto_channels: int = 64):
        super().__init__()
        self.num_classes = num_classes
        self.mask_dim = mask_dim
        self.stride = 32
        # Backbone
        self.stem = ConvBNAct(3, 32, 3, 2)
        self.b1 = ConvBNAct(32, 64, 3, 2)
        self.c1 = CSPBlock(64, 1)
        self.b2 = ConvBNAct(64, 128, 3, 2)
        self.c2 = CSPBlock(128, 2)
        self.b3 = ConvBNAct(128, 256, 3, 2)
        self.c3 = CSPBlock(256, 2)
        self.b4 = ConvBNAct(256, 256, 3, 2)  # P5 ~ stride 32
        self.c4 = CSPBlock(256, 2)
        ch = 256
        # Detection head: out channels = obj(1)+box(4)+cls(C)+mask coeffs(K)
        self.head = nn.Conv2d(ch, 1 + 4 + num_classes + mask_dim, 1)
        # Prototypes
        self.proto = nn.Sequential(
            ConvBNAct(ch, proto_channels, 3, 1),
            ConvBNAct(proto_channels, proto_channels, 3, 1),
            nn.Conv2d(proto_channels, mask_dim, 1)
        )
        self._init_bias()

    def _init_bias(self):
        """Initialize detection head bias for obj/cls logits.

        Setting a low objectness bias at start can reduce early false positives.
        We update the in-place tensor under `torch.no_grad()` to avoid autograd issues.
        """
        with torch.no_grad():
            b = self.head.bias.view(-1)
            b[0] = -4.5  # obj
            start = 1 + 4  # skip obj + box(4)
            if self.num_classes > 0:
                b[start:start + self.num_classes] = -4.0

    def forward(self, x):
        """Forward pass producing raw predictions and prototype masks.

        Returns:
            pred:   [B, 1+4+C+K, Hs, Ws]
            protos: [B, K, Hs, Ws]
        """
        b, c, h, w = x.shape
        x = self.stem(x)
        x = self.c1(self.b1(x))
        x = self.c2(self.b2(x))
        x = self.c3(self.b3(x))
        f = self.c4(self.b4(x))
        pred = self.head(f)  # [B, 1+4+C+K, Hs, Ws]
        protos = self.proto(f)  # [B, K, Hs, Ws]
        return pred, protos

    @torch.no_grad()
    def decode(self, pred: torch.Tensor, img_size: Tuple[int, int], conf_thres=0.25) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode raw predictions into boxes, scores, labels, and mask coefficients.

        Args:
            pred: [B, 1+4+C+K, Hs, Ws]
            img_size: (H,W) of the original image to clamp decoded boxes
            conf_thres: filter low confidence by `obj * max(cls)`

        Returns: lists (per batch element) of tensors
            boxes:  [Ni,4] absolute xyxy
            scores: [Ni]
            labels: [Ni]
            coeff:  [Ni,K]
        """
        # pred: [B, 1+4+C+K, Hs, Ws]
        B, E, Hs, Ws = pred.shape
        device = pred.device
        S = Hs * Ws
        pred = pred.permute(0, 2, 3, 1).reshape(B, S, E)
        obj = pred[..., 0].sigmoid()
        box = pred[..., 1:5]
        cls = pred[..., 5:5+self.num_classes].sigmoid()
        coeff = pred[..., 5+self.num_classes:]  # [B,S,K]

        # grid for center decoding
        gy, gx = torch.meshgrid(torch.arange(Hs, device=device), torch.arange(Ws, device=device), indexing='ij')
        gx = gx.reshape(1, S)
        gy = gy.reshape(1, S)
        stride = self.stride
        # decode xywh (YOLO style: sigmoid + offsets)
        cx = (gx + torch.sigmoid(box[..., 0])) * stride
        cy = (gy + torch.sigmoid(box[..., 1])) * stride
        w = (torch.exp(box[..., 2]).clamp(max=math.log(1e4))) * stride
        h = (torch.exp(box[..., 3]).clamp(max=math.log(1e4))) * stride
        x1 = (cx - w / 2).clamp(min=0, max=img_size[1])
        y1 = (cy - h / 2).clamp(min=0, max=img_size[0])
        x2 = (cx + w / 2).clamp(min=0, max=img_size[1])
        y2 = (cy + h / 2).clamp(min=0, max=img_size[0])
        boxes = torch.stack([x1, y1, x2, y2], dim=-1)
        scores, labels = cls.max(-1)
        conf = (scores * obj).reshape(B, S)
        mask = conf > conf_thres
        out_boxes, out_scores, out_labels, out_coeff = [], [], [], []
        for b in range(B):
            m = mask[b]
            if m.any():
                out_boxes.append(boxes[b, m])
                out_scores.append(conf[b, m])
                out_labels.append(labels[b, m])
                out_coeff.append(coeff[b, m])
            else:
                out_boxes.append(torch.zeros((0,4), device=device))
                out_scores.append(torch.zeros((0,), device=device))
                out_labels.append(torch.zeros((0,), dtype=torch.long, device=device))
                out_coeff.append(torch.zeros((0, coeff.shape[-1]), device=device))
        return out_boxes, out_scores, out_labels, out_coeff

    @torch.no_grad()
    def build_masks(self, protos: torch.Tensor, coeffs: torch.Tensor, boxes: torch.Tensor, img_shape: Tuple[int,int]) -> List[torch.Tensor]:
        """Build per-instance masks from prototypes and coefficients and align to image.

        Args:
            protos: [B,K,Hs,Ws]
            coeffs: list of [Ni,K] per image
            boxes:  list of [Ni,4] per image, used to crop mask regions
            img_shape: (H,W)

        Returns:
            list of [Ni,H,W] float masks per image in the batch
        """
        B, K, Hs, Ws = protos.shape
        device = protos.device
        masks = []
        for b in range(B):
            if coeffs[b].numel() == 0:
                masks.append(torch.zeros((0, img_shape[0], img_shape[1]), device=device))
                continue
            proto = protos[b]  # [K, Hs, Ws]
            n = coeffs[b].shape[0]
            pm = (coeffs[b] @ proto.reshape(K, -1)).reshape(n, Hs, Ws)
            pm = F.interpolate(pm.unsqueeze(1), size=img_shape, mode='bilinear', align_corners=False).squeeze(1)
            pm = pm.sigmoid()
            # crop to boxes
            full = torch.zeros((n, img_shape[0], img_shape[1]), device=device)
            for i in range(n):
                x1, y1, x2, y2 = boxes[b][i].long()
                x1 = x1.clamp(0, img_shape[1]-1)
                y1 = y1.clamp(0, img_shape[0]-1)
                x2 = x2.clamp(0, img_shape[1]-1)
                y2 = y2.clamp(0, img_shape[0]-1)
                if (y2>y1) and (x2>x1):
                    full[i, y1:y2, x1:x2] = pm[i, y1:y2, x1:x2]
            masks.append(full)
        return masks
