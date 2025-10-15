import os
from typing import Tuple, List
import cv2
import numpy as np
import torch

from models.yolo_tiny import YoloTinySeg
from utils.nms import nms


class YoloTinyInfer:
    def __init__(self, weights: str, device: str = None, conf_thres: float = 0.25, iou_thres: float = 0.5):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        ckpt = torch.load(weights, map_location=self.device)
        args = ckpt.get('args', {})
        num_classes = args.get('num_classes', 1)
        mask_dim = args.get('mask_dim', 32)
        self.model = YoloTinySeg(num_classes=num_classes, mask_dim=mask_dim).to(self.device)
        self.model.load_state_dict(ckpt['model'])
        self.model.eval()
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

    @torch.no_grad()
    def detect_frame(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        # Robust conversion: BGR -> RGB with contiguous memory to avoid negative strides
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        chw = np.transpose(rgb, (2, 0, 1)).copy()
        img = torch.from_numpy(chw).float().to(self.device) / 255.0
        img = img.unsqueeze(0)
        pred, protos = self.model(img)
        boxes_b, scores_b, labels_b, coeffs_b = self.model.decode(pred, (h, w), conf_thres=self.conf_thres)
        boxes = boxes_b[0]
        scores = scores_b[0]
        labels = labels_b[0]
        coeffs = coeffs_b[0]
        if boxes.numel() == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64), []
        keep = nms(boxes, scores, self.iou_thres)
        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]
        coeffs = coeffs[keep]
        masks = self.model.build_masks(protos, [coeffs], [boxes], (h, w))[0]
        # to numpy
        boxes_np = boxes.detach().cpu().numpy().astype(np.float32)
        scores_np = scores.detach().cpu().numpy().astype(np.float32)
        labels_np = labels.detach().cpu().numpy().astype(np.int64)
        masks_np = [m.detach().cpu().numpy() for m in masks]
        return boxes_np, scores_np, labels_np, masks_np


def demo(weights: str, video_path: str):
    infer = YoloTinyInfer(weights)
    cap = cv2.VideoCapture(video_path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        boxes, scores, labels, masks = infer.detect_frame(frame)
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f"{scores[i]:.2f}", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow('yolo_tiny_infer', frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=str, required=True)
    p.add_argument('--video', type=str, required=True)
    args = p.parse_args()
    demo(args.weights, args.video)
