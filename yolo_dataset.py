"""
YOLO-style detection/segmentation dataset.

Layout expected under a dataset root:
    root/
      images/{train,val}/*.jpg|png     # input images
      labels/{train,val}/*.txt         # YOLO labels: class cx cy w h (normalized 0..1)
      masks/{train,val}/*.png          # optional binary mask(s) per sample (project-specific)

Notes:
- We resize to a fixed size if img_size is provided. Boxes/masks are scaled accordingly.
- Images are returned as float tensors in CHW layout, normalized to [0,1].
- Variable-size targets (boxes/labels/masks) are kept as per-sample tensors in the collate step.
"""
import os
from typing import List, Tuple, Optional
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

class YoloDetectionSegDataset(Dataset):
    """Dataset for YOLO-style detection with optional segmentation masks.

    Args:
        root: dataset root directory
        split: 'train' or 'val'
        img_size: optional (H,W) to resize images to a common size
        augment: whether to apply simple augmentations (placeholder flag)
    """
    def __init__(self, root: str, split: str = "train", img_size: Optional[Tuple[int,int]] = None, augment: bool = False):
        super().__init__()
        self.root = root
        self.split = split
        self.img_dir = os.path.join(root, "images", split)
        self.lbl_dir = os.path.join(root, "labels", split)
        self.msk_dir = os.path.join(root, "masks", split)
        self.has_masks = os.path.isdir(self.msk_dir)
        # capture basenames (without extension) for available images
        self.names = [os.path.splitext(f)[0] for f in os.listdir(self.img_dir) if f.lower().endswith((".jpg",".jpeg",".png"))]
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        """Number of samples in the split."""
        return len(self.names)

    def _load_boxes(self, path: str, w: int, h: int) -> torch.Tensor:
        """Load YOLO txt labels and convert to absolute xyxy boxes.

        File format per line: class cx cy w h (all normalized to 0..1). We scale
        by the image width/height and convert to xyxy for convenience.
        """
        boxes = []
        if os.path.exists(path):
            with open(path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls, x, y, bw, bh = parts[:5]
                    x = float(x) * w
                    y = float(y) * h
                    bw = float(bw) * w
                    bh = float(bh) * h
                    x1 = x - bw/2
                    y1 = y - bh/2
                    x2 = x + bw/2
                    y2 = y + bh/2
                    boxes.append([float(cls), x1, y1, x2, y2])
        if not boxes:
            return torch.zeros((0,5), dtype=torch.float32)
        return torch.tensor(boxes, dtype=torch.float32)

    def __getitem__(self, idx):
        """Load a single sample: image, targets dict, and sample name.

        Returns:
            img_t:  torch.FloatTensor [C,H,W] in RGB, range [0,1]
            target: dict with keys
                - boxes:  [N,4] absolute xyxy
                - labels: [N]   integer class ids
                - masks:  [N,H,W] float mask per instance (optional, may be empty)
            name:   basename of the sample (without extension)
        """
        name = self.names[idx]
        img_path = os.path.join(self.img_dir, name + ".jpg")
        if not os.path.exists(img_path):
            # try png
            img_path = os.path.join(self.img_dir, name + ".png")
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(img_path)
        h, w = img.shape[:2]
        lbl_path = os.path.join(self.lbl_dir, name + ".txt")
        boxes = self._load_boxes(lbl_path, w, h)

        masks = None
        if self.has_masks:
            mpath = os.path.join(self.msk_dir, name + ".png")
            if os.path.exists(mpath):
                m = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    # Binary mask (project-specific encoding). Convert to {0,1}.
                    masks = (m > 127).astype(np.uint8)  # HxW
        if self.img_size is not None:
            ih, iw = self.img_size
            scale_y = ih / h
            scale_x = iw / w
            img = cv2.resize(img, (iw, ih), interpolation=cv2.INTER_LINEAR)
            if boxes.numel() > 0:
                boxes[:, 1] *= scale_x
                boxes[:, 2] *= scale_y
                boxes[:, 3] *= scale_x
                boxes[:, 4] *= scale_y
            if masks is not None:
                masks = cv2.resize(masks, (iw, ih), interpolation=cv2.INTER_NEAREST)

        # HWC BGR -> CHW RGB (robust, contiguous)
        # We avoid negative stride issues by using cvtColor + ascontiguousarray and copying after transpose.
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        chw = np.transpose(rgb, (2, 0, 1)).copy()
        img_t = torch.from_numpy(chw).float() / 255.0
        target = {
            "boxes": boxes[:, 1:5] if boxes.numel() > 0 else torch.zeros((0,4), dtype=torch.float32),
            "labels": boxes[:, 0].long() if boxes.numel() > 0 else torch.zeros((0,), dtype=torch.long),
            # Ensure mask tensor is contiguous; if no masks, return an empty [0,H,W] tensor
            "masks": torch.from_numpy(np.ascontiguousarray(masks[None])).float() if masks is not None else torch.zeros((0, img_t.shape[1], img_t.shape[2]))
        }
        return img_t, target, name
