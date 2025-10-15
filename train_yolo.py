"""
Training entrypoint for a tiny YOLO-style detector with optional segmentation prototypes.

This script is designed to be "run-and-forget":
- It auto-detects a default video (DrivingVideo.mp4) if you don't pass --data/--video.
- It can auto-build a minimal YOLO dataset from a video, with optional weak labels via background subtraction.
- It caches the built dataset (dataset_meta.json) and reuses it unless --rebuild is provided.
- It shows progress bars (tqdm if available) for dataset extraction, training, and validation.
- It safely bootstraps into the .venv311 interpreter if needed so Torch is available.

High-level flow:
1) Resolve dataset
   - If --video is set (or default video exists), build a dataset next to the video and cache metadata.
   - Else, assume --data points at an existing YOLO-style dataset root.
2) Construct model + optimizer
   - Tiny architecture with a single prediction head: [obj, box(4), cls(C), mask_coeff(K)] per spatial location.
   - Optional AMP on CUDA; on non-CUDA backends we use a no-op scaler/context for portability.
3) Training loop
   - Very simple responsibility assignment by cell containing GT center.
   - Losses: objectness (BCE), bbox regression (CIOU), classification (BCE), optional mask loss (BCE).
4) Validation loop
   - Decodes predictions and runs NMS; uses naive detection count as a placeholder score.
5) Checkpointing
   - Saves best.pt when score improves and last.pt every epoch.
"""
import os
import sys
import math
import argparse
from typing import Tuple
import cv2
import numpy as np
import json

# progress bars
try:
    from tqdm.auto import tqdm as _tqdm
    def tqdm(iterable=None, total=None, desc=None, leave=True):
        if iterable is None:
            # create manual bar object compatible with update()/close()
            return _tqdm(total=total, desc=desc, leave=leave)
        return _tqdm(iterable, total=total, desc=desc, leave=leave)
except Exception:  # robust minimal fallback
    class _SimpleTqdm:
        def __init__(self, total=None, desc=None, leave=True):
            self.total = total or 0
            self.n = 0
            self.desc = desc or ""
        def update(self, n=1):
            self.n += n
            if self.total:
                pct = 100.0 * self.n / max(1, self.total)
                print(f"\r{self.desc or 'Progress'} {self.n}/{self.total} ({pct:5.1f}%)", end="", flush=True)
            else:
                print(f"\r{self.desc or 'Progress'} {self.n}", end="", flush=True)
        def close(self):
            print()
    def tqdm(iterable=None, total=None, desc=None, leave=True):
        if iterable is None:
            return _SimpleTqdm(total=total, desc=desc, leave=leave)
        # if wrapping an iterable, just return it (no bar), caller should iterate normally
        return iterable

# --- bootstrap: ensure we run in a venv that has torch installed ---
try:
    import torch  # noqa: F401
except Exception:
    alt = os.path.join(os.path.dirname(__file__), ".venv311", "bin", "python")
    if os.path.exists(alt) and os.path.realpath(sys.executable) != os.path.realpath(alt):
        os.execv(alt, [alt] + sys.argv)
    else:
        raise

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from contextlib import nullcontext

from datasets.yolo_dataset import YoloDetectionSegDataset
from models.yolo_tiny import YoloTinySeg
from utils.box_ops import xyxy_to_xywh, ciou_loss
from utils.nms import nms


def collate(batch):
    """Custom collate function for detection+segmentation batches.

    Each item in the dataset returns:
      - img_t:  float tensor [C,H,W]
      - target: dict with keys 'boxes' [N,4], 'labels' [N], 'masks' [N,H,W] (or empty)
      - name:   image identifier

    Because the number of instances per image varies, we batch images as a stack,
    but keep per-sample lists for boxes/labels/masks.
    """
    imgs, targets, names = zip(*batch)
    imgs = torch.stack(imgs, 0)              # [B,C,H,W]
    boxes = [t["boxes"] for t in targets]    # list of [Ni,4]
    labels = [t["labels"] for t in targets]  # list of [Ni]
    masks = [t["masks"] for t in targets]    # list of [Ni,H,W]
    return imgs, boxes, labels, masks, names


def build_dataloader(data_root: str, split: str, img_size: Tuple[int,int], batch: int,
                     workers: int, shuffle: bool, pin_memory: bool):
    """Create a DataLoader over a YOLO-style dataset split.

    Args:
        data_root: dataset root folder containing images/{train,val}, labels/{train,val}
        split: 'train' or 'val'
        img_size: (H,W) resize target
        batch: batch size
        workers: dataloader worker count (set 0 for main-process debugging)
        shuffle: whether to shuffle this split
        pin_memory: only useful on CUDA; disabled for MPS/CPU to silence warnings
    """
    ds = YoloDetectionSegDataset(data_root, split=split, img_size=img_size, augment=shuffle)
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=pin_memory,
        collate_fn=collate,
    )


def bce_pos_weight(pos_weight: float = 1.0):
    """Factory for BCEWithLogitsLoss with a scalar positive weight.

    Useful if positives are rare (objectness or mask pixels), although the current
    setup uses standard BCE for clarity.
    """
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))


def _ensure_dirs(root: str):
    """Create the minimal YOLO directory structure under root if missing."""
    for sub in [
        os.path.join(root, 'images', 'train'),
        os.path.join(root, 'images', 'val'),
        os.path.join(root, 'labels', 'train'),
        os.path.join(root, 'labels', 'val'),
    ]:
        os.makedirs(sub, exist_ok=True)


def _yolo_write_labels(path: str, boxes_xyxy, img_w: int, img_h: int, cls: int = 0):
    """Write YOLO txt labels given absolute xyxy boxes.

    Each line: class cx cy w h (normalized). This function ensures the label
    directory exists and writes one line per box.
    """
    # Ensure the label directory exists
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for (x1, y1, x2, y2) in boxes_xyxy:
            # Convert absolute xyxy to normalized (cx,cy,w,h)
            w = max(1.0, x2 - x1)
            h = max(1.0, y2 - y1)
            cx = x1 + w / 2.0
            cy = y1 + h / 2.0
            f.write(f"{cls} {cx/img_w:.6f} {cy/img_h:.6f} {w/img_w:.6f} {h/img_h:.6f}\n")


def build_dataset_from_video(video_path: str, out_root: str, split_ratio: float = 0.8,
                             frame_stride: int = 1, weak_labels: bool = False, min_area: int = 800,
                             rebuild: bool = False) -> str:
    """Extract a minimal YOLO dataset from a video.

    - Splits frames into train/val by index.
    - Optionally creates weak labels using background subtraction (approximate boxes
      around moving regions). If disabled, labels will be empty (useful for bootstrapping).
    - Caches a metadata JSON to avoid re-extracting unless inputs change or --rebuild is passed.

    Args:
        video_path: input video; must be readable by OpenCV.
        out_root: target dataset root to create images/ and labels/ subtrees under.
        split_ratio: proportion of frames for train (rest for val).
        frame_stride: take every Nth frame for speed/variety.
        weak_labels: enable weak label generation via background subtraction.
        min_area: min contour area to accept as a detection box in weak labels.
        rebuild: bypass the cache check and force re-extraction.

    Returns:
        Path to the dataset root (out_root).
    """
    # cache metadata
    meta_path = os.path.join(out_root, 'dataset_meta.json')
    os.makedirs(out_root, exist_ok=True)
    vstat = {
        'video_path': os.path.abspath(video_path),
        'video_mtime': os.path.getmtime(video_path) if os.path.exists(video_path) else None,
        'video_size': os.path.getsize(video_path) if os.path.exists(video_path) else None,
        'split_ratio': float(split_ratio),
        'frame_stride': int(frame_stride),
        'weak_labels': bool(weak_labels),
        'min_area': int(min_area),
    }
    # if cache exists and matches and not forcing rebuild, skip extraction
    if not rebuild and os.path.exists(meta_path):
        try:
            with open(meta_path, 'r') as f:
                meta_old = json.load(f)
            if all(meta_old.get(k) == vstat.get(k) for k in vstat.keys()):
                print(f"[cache] Using cached dataset at {out_root}. Not rebuilt. Pass --rebuild to refresh.")
                return out_root
        except Exception:
            pass

    _ensure_dirs(out_root)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    split_idx = int(total * split_ratio)

    # Background subtractor for weak labels
    fgbg = None
    if weak_labels:
        fgbg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=32, detectShadows=False)
        # quick warmup over first ~60 frames
        pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for _ in range(min(60, total)):
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            _ = fgbg.apply(g, learningRate=0.5)
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)

    idx = 0
    basename = os.path.splitext(os.path.basename(video_path))[0]
    # Estimate how many frames will be processed for progress bar
    est = total // max(1, frame_stride)
    pbar = tqdm(total=est, desc="Building dataset", leave=False)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_stride > 1 and (idx % frame_stride != 0):
            idx += 1
            continue

        subset = 'train' if idx < split_idx else 'val'  # simple index-based split
        img_name = f"{basename}_{idx:06d}.jpg"
        img_path = os.path.join(out_root, 'images', subset, img_name)
        lbl_path = os.path.join(out_root, 'labels', subset, os.path.splitext(img_name)[0] + '.txt')
        cv2.imwrite(img_path, frame)

        boxes = []
        if weak_labels:
            # produce rough boxes by detecting moving blobs
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mask = fgbg.apply(g)
            mask = cv2.medianBlur(mask, 7)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9,9), np.uint8))
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                if cv2.contourArea(c) < min_area:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                boxes.append((float(x), float(y), float(x+w), float(y+h)))

        _yolo_write_labels(lbl_path, boxes, img_w, img_h, cls=0)
        idx += 1
        pbar.update(1)

    cap.release()
    try:
        pbar.close()
    except Exception:
        pass
    # write meta
    try:
        with open(meta_path, 'w') as f:
            json.dump(vstat, f, indent=2)
    except Exception:
        pass
    return out_root

def train(args):
    """Main training routine.

    Steps:
      1) (Optional) Build a dataset from video if --video is provided, with caching.
      2) Create model and optimizer, and set up AMP if on CUDA.
      3) Train for N epochs with basic assignment and losses.
      4) Evaluate via a simple decoded detection count proxy; save best/last checkpoints.
    """
    # Optionally construct dataset from a video
    if args.video is not None:
        args.data = build_dataset_from_video(
            video_path=args.video,
            out_root=args.video_out or os.path.join(os.path.dirname(args.video), "yolo_video_dataset"),
            split_ratio=args.split_ratio,
            frame_stride=args.frame_stride,
            weak_labels=args.weak_labels,
            min_area=args.min_area,
            rebuild=args.rebuild,
        )

    # Choose device: prefer CUDA if available and not forced to CPU
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    model = YoloTinySeg(num_classes=args.num_classes, mask_dim=args.mask_dim).to(device)

    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    # AMP setup that works across versions and backends
    if device.type == 'cuda' and args.amp:
        scaler = torch.cuda.amp.GradScaler()
        autocast_ctx = torch.cuda.amp.autocast()
    else:
        class _NoScaler:
            def scale(self, x):
                return x
            def step(self, opt):
                opt.step()
            def update(self):
                pass
        scaler = _NoScaler()
        autocast_ctx = nullcontext()

    # pin_memory helps only on CUDA; disable for MPS/CPU to avoid warnings
    pin_mem = (device.type == 'cuda')
    train_loader = build_dataloader(args.data, 'train', (args.img_size, args.img_size), args.batch, args.workers, shuffle=True, pin_memory=pin_mem)
    val_loader = build_dataloader(args.data, 'val', (args.img_size, args.img_size), args.batch, args.workers, shuffle=False, pin_memory=pin_mem)

    obj_loss_fn = nn.BCEWithLogitsLoss()
    cls_loss_fn = nn.BCEWithLogitsLoss()
    mask_loss_fn = nn.BCEWithLogitsLoss()

    best_val = 0.0
    os.makedirs(args.out, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        tot = 0.0
        # Iterate the train loader (wrapped with tqdm if available)
        for imgs, boxes_list, labels_list, masks_list, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", leave=False):
            imgs = imgs.to(device)
            with autocast_ctx:
                pred, protos = model(imgs)
                B, E, Hs, Ws = pred.shape
                stride = model.stride
                S = Hs * Ws
                pred_flat = pred.permute(0,2,3,1).reshape(B, S, E)
                # Split predictions: obj, box, cls, mask coeff
                obj = pred_flat[..., 0]
                box = pred_flat[..., 1:5]
                cls = pred_flat[..., 5:5+args.num_classes]
                coeff = pred_flat[..., 5+args.num_classes:]

                # build grid
                # Build a grid for decoding cell centers
                gy, gx = torch.meshgrid(torch.arange(Hs, device=device), torch.arange(Ws, device=device), indexing='ij')
                gx = gx.reshape(1, S)
                gy = gy.reshape(1, S)

                # Simple assignment: for each GT select the cell containing its center
                loss_obj = torch.zeros((), device=device)
                loss_box = torch.zeros((), device=device)
                loss_cls = torch.zeros((), device=device)
                loss_mask = torch.zeros((), device=device)
                for b in range(B):
                    if boxes_list[b].numel() == 0:
                        # encourage low obj
                        loss_obj = loss_obj + obj[b].sigmoid().mean()
                        continue
                    gtb = boxes_list[b].to(device)
                    gtcls = labels_list[b].to(device)
                    # choose responsible cell by gt center
                    cx = (gtb[:, 0] + gtb[:, 2]) / 2 / stride
                    cy = (gtb[:, 1] + gtb[:, 3]) / 2 / stride
                    cxcy = torch.stack([cx, cy], dim=1)
                    idx = (cy.long() * Ws + cx.long()).clamp(0, S-1)

                    # objectness targets
                    obj_t = torch.zeros((S,), device=device)
                    obj_t[idx] = 1.0
                    loss_obj = loss_obj + obj[b].unsqueeze(0).sigmoid().squeeze().sub(obj_t).abs().mean()

                    # Box regression: decode prediction centered at the chosen cells
                    sel_box = box[b, idx]
                    # decode prediction to xyxy roughly for loss
                    px = (gx[:, idx] + sel_box[:, 0].sigmoid()) * stride
                    py = (gy[:, idx] + sel_box[:, 1].sigmoid()) * stride
                    pw = torch.exp(sel_box[:, 2]).clamp(max=math.log(1e4)) * stride
                    ph = torch.exp(sel_box[:, 3]).clamp(max=math.log(1e4)) * stride
                    pxyxy = torch.stack([px - pw/2, py - ph/2, px + pw/2, py + ph/2], dim=-1).squeeze(0)
                    loss_box = loss_box + ciou_loss(pxyxy, gtb)

                    # Classification BCE at assigned cells (one-hot targets)
                    sel_cls = cls[b, idx]
                    t = torch.zeros_like(sel_cls)
                    t[torch.arange(t.shape[0]), gtcls] = 1.0
                    loss_cls = loss_cls + cls_loss_fn(sel_cls, t)

                    # mask loss using prototypes
                    n_inst = gtb.shape[0]
                    if n_inst > 0:
                        K = coeff.shape[-1]
                        sel_coeff = coeff[b, idx]
                        # Optional prototype mask loss via linear combination of protos
                        proto = protos[b]  # [K,Hs,Ws]
                        pm = (sel_coeff @ proto.reshape(K, -1)).reshape(n_inst, Hs, Ws)
                        pm = torch.nn.functional.interpolate(pm.unsqueeze(1), size=(imgs.shape[2], imgs.shape[3]), mode='bilinear', align_corners=False).squeeze(1)
                        pm = pm  # logits
                        # build target mask from provided masks if available else skip
                        if masks_list[b].numel() > 0:
                            gt_mask = masks_list[b].to(device)
                            gt_mask = (gt_mask > 0.5).float()
                            loss_mask = loss_mask + mask_loss_fn(pm, gt_mask)

                # ensure tensor scalars
                loss = loss_obj + args.box_loss_weight * (loss_box if loss_box.ndim == 0 else loss_box.mean()) + loss_cls + args.mask_loss_weight * (loss_mask if loss_mask.ndim == 0 else loss_mask.mean())

            # Backprop with mixed precision scaler on CUDA (no-op elsewhere)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            tot += loss.item()
        avg = tot / max(1, len(train_loader))

        # simple val: decode and compute #detections as a proxy (placeholder)
        model.eval()
        with torch.no_grad():
            det_count = 0
            # Validation loop: decode predictions and count detections (placeholder metric)
            for imgs, boxes_list, labels_list, masks_list, _ in tqdm(val_loader, desc="Val", leave=False):
                imgs = imgs.to(device)
                pred, protos = model(imgs)
                boxes_b, scores_b, labels_b, coeffs_b = model.decode(pred, (imgs.shape[2], imgs.shape[3]), conf_thres=0.25)
                for b in range(len(boxes_b)):
                    if boxes_b[b].numel() > 0:
                        keep = nms(boxes_b[b], scores_b[b], 0.5)
                        det_count += keep.numel()
            score = float(det_count)
        if score >= best_val:
            best_val = score
            torch.save({'model': model.state_dict(), 'args': vars(args)}, os.path.join(args.out, 'best.pt'))
        torch.save({'model': model.state_dict(), 'args': vars(args)}, os.path.join(args.out, 'last.pt'))
        print(f"epoch {epoch+1}/{args.epochs} train_loss={avg:.4f} val_score={score:.1f} best={best_val:.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=str, help='dataset root (images/, labels/, masks/)')
    p.add_argument('--video', type=str, help='path to a video file to auto-build a dataset from')
    p.add_argument('--video-out', dest='video_out', type=str, help='where to place the auto-built dataset (default: <video_dir>/yolo_video_dataset)')
    p.add_argument('--split-ratio', dest='split_ratio', type=float, default=0.8, help='train/val split when building from video')
    p.add_argument('--frame-stride', dest='frame_stride', type=int, default=1, help='use every Nth frame from the video')
    p.add_argument('--weak-labels', action='store_true', help='generate weak labels using background subtraction (otherwise creates empty labels)')
    p.add_argument('--min-area', dest='min_area', type=int, default=800, help='min contour area for weak labels')
    p.add_argument('--rebuild', action='store_true', help='force dataset rebuild even if cache matches')
    p.add_argument('--out', type=str, default='runs/yolo_tiny')
    p.add_argument('--img-size', dest='img_size', type=int, default=640)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--wd', type=float, default=0.01)
    p.add_argument('--num-classes', dest='num_classes', type=int, default=1)
    p.add_argument('--mask-dim', dest='mask_dim', type=int, default=32)
    p.add_argument('--box-loss-weight', dest='box_loss_weight', type=float, default=1.0)
    p.add_argument('--mask-loss-weight', dest='mask_loss_weight', type=float, default=1.0)
    p.add_argument('--amp', action='store_true')
    p.add_argument('--cpu', action='store_true')
    args = p.parse_args()
    if args.data is None and args.video is None:
        dv = os.path.join(os.path.dirname(__file__), 'DrivingVideo.mp4')
        if os.path.exists(dv):
            args.video = dv
            print(f"[info] --data/--video not provided, defaulting to video: {dv}")
        else:
            raise SystemExit('--data or --video must be provided')
    train(args)
