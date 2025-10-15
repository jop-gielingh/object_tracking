"""
Object tracking and evaluation script built around a tiny YOLO-style detector.

This file is the high-level, "run-and-forget" entrypoint for your project.

What it does:
- Ensures we are running under an interpreter that has PyTorch available (re-execs
  into .venv311 if necessary).
- If trained weights are missing, it triggers training by invoking train_yolo.py
  against the default video. The training script itself takes care of dataset
  caching so subsequent runs are quick.
- Loads the trained model weights and performs inference across a range of frames
  in the target video, generating:
  - Per-frame annotated images (optional)
  - An annotated summary video
  - A CSV with detection summaries

Reading strategy:
- First skim the configuration variables to understand what gets produced and where.
- Then follow the bootstrap block (interpreter + auto-training).
- Finally, read the main processing loop to see how detections are drawn and saved.
"""
import cv2, os, time, csv, numpy as np
from datetime import timedelta
import matplotlib.pyplot as plt
import sys, subprocess

# bootstrap to a Python that has torch before importing infer_yolo
try:
    import torch  # noqa: F401
except Exception:
    alt = os.path.join(os.path.dirname(__file__), ".venv311", "bin", "python")
    if os.path.exists(alt) and os.path.realpath(sys.executable) != os.path.realpath(alt):
        os.execv(alt, [alt] + sys.argv)
    else:
        pass

from infer_yolo import YoloTinyInfer
def progress_bar(current, total, prefix="Processing frames", bar_len=30):
    """Minimal console progress visualization.

    We keep a custom bar here so the script can run without tqdm. The training
    script uses tqdm for richer bars. You can remove this and use tqdm if you
    prefer consistent behavior in both places.
    """
    if total and total > 0:
        filled = int(bar_len * (current + 1) / total)
        percent = (current + 1) * 100.0 / total
        bar = "#" * filled + "-" * (bar_len - filled)
        print(f"\r{prefix} |{bar}| {percent:5.1f}% ({current+1}/{total})", end="", flush=True)
        if current + 1 >= total:
            print()
    else:
        spin = "|/-\\"
        ch = spin[current % len(spin)]
        print(f"\r{prefix} {ch} {current+1}", end="", flush=True)

# OpenCV runtime optimizations
cv2.setUseOptimized(True)
cv2.setNumThreads(max(1, os.cpu_count() - 1))

""" Runtime controls (speed vs. quality) """
# Save JPEG frames every N frames (set to 0 to disable JPEG saving)
SAVE_JPEGS_EVERY_N = 10
# Update progress bar every N frames
PROGRESS_EVERY_N = 10
# Buffer CSV rows in memory and write once at end
BUFFER_CSV = True
# Detector configuration
weights_path = "runs/yolo_tiny/best.pt"
CONF_THRES = 0.25
IOU_THRES = 0.5

video_path = "DrivingVideo.mp4"
split_ratio = 0.8
subset = "train"  # "train" or "test"
clean_output = True
use_run_folder = False
run_tag = time.strftime("%Y%m%d_%H%M%S")

# derive subset ranges and outputs later after reading metadata

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise RuntimeError(f"❌ Could not open {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# compute split indices and outputs
split_index = int(total_frames * split_ratio)
if subset.lower() == "train":
    start_frame, end_frame = 0, split_index
else:
    start_frame, end_frame = split_index, total_frames
process_total = max(0, end_frame - start_frame)

base_folder = f"tracked_frames_{subset}"
output_folder = f"{base_folder}_{run_tag}" if use_run_folder else base_folder
csv_path = f"tracked_metadata_{subset}.csv"
summary_video_path = f"tracked_summary_{subset}.mp4"

def ensure_clean_dir(path, clean):
    os.makedirs(path, exist_ok=True)
    if not clean:
        return
    for name in os.listdir(path):
        p = os.path.join(path, name)
        if os.path.isfile(p) or os.path.islink(p):
            try:
                os.unlink(p)
            except Exception:
                pass
        elif os.path.isdir(p):
            for root, dirs, files in os.walk(p, topdown=False):
                for f in files:
                    try:
                        os.unlink(os.path.join(root, f))
                    except Exception:
                        pass
                for d in dirs:
                    try:
                        os.rmdir(os.path.join(root, d))
                    except Exception:
                        pass
            try:
                os.rmdir(p)
            except Exception:
                pass

ensure_clean_dir(output_folder, clean_output)
if clean_output and os.path.exists(csv_path):
    try:
        os.remove(csv_path)
    except Exception:
        pass
if clean_output and os.path.exists(summary_video_path):
    try:
        os.remove(summary_video_path)
    except Exception:
        pass

# Video writer for summary (fallback to AVI/MJPG if MP4 fails)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(summary_video_path, fourcc, max(fps, 1.0), (w, h))
if not out.isOpened():
    print("[warn] mp4v VideoWriter failed; falling back to AVI/MJPG for compatibility")
    summary_video_path = os.path.join(os.path.dirname(summary_video_path), f"{os.path.splitext(os.path.basename(summary_video_path))[0]}.avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    out = cv2.VideoWriter(summary_video_path, fourcc, max(fps, 1.0), (w, h))
    if not out.isOpened():
        raise RuntimeError("Failed to open any VideoWriter (mp4v, MJPG). Check OpenCV build/codecs.")

# If weights are missing, trigger training automatically (uses caching)
#
# The training script will:
# - Auto-detect the default video if none is specified
# - Build and cache the dataset next to the video
# - Train and save weights under runs/yolo_tiny/
#
# We run with --workers 0 for stability and reproducibility across platforms.
if not os.path.exists(weights_path):
    print(f"[setup] Weights not found at {weights_path}. Starting training from video: {video_path}...")
    alt = os.path.join(os.path.dirname(__file__), ".venv311", "bin", "python")
    py = alt if os.path.exists(alt) else sys.executable
    cmd = [py, os.path.join(os.path.dirname(__file__), "train_yolo.py"),
           "--video", video_path,
           "--out", os.path.join(os.path.dirname(__file__), "runs", "yolo_tiny"),
           "--workers", "0",
           "--weak-labels"
           ]
    try:
        subprocess.run(cmd, check=True)
    except Exception as e:
        raise RuntimeError(f"Auto-training failed: {e}")

# Initialize custom detector
infer = YoloTinyInfer(weights_path, conf_thres=CONF_THRES, iou_thres=IOU_THRES)
cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

next_id = 0  # reserved if you later add ID assignment

# ------------------------------------------------------
# CSV setup
# ------------------------------------------------------
rows = [] if BUFFER_CSV else None

start_time = time.time()

for frame_index in range(process_total):
        ret, frame = cap.read()
        if not ret:
            break

        global_index = start_frame + frame_index
        timestamp = str(timedelta(seconds=(global_index) / fps))
        annotated = frame.copy()

        # Detect with custom model every frame
        boxes, scores, labels, masks = infer.detect_frame(frame)

        # Draw masks and boxes
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i].astype(int)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, f"{float(scores[i]):.2f}", (x1, max(0, y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        if isinstance(masks, list) and len(masks) > 0:
            for m in masks:
                if m.size == 0:
                    continue
                m8 = (m > 0.5).astype(np.uint8) * 80
                colored = np.zeros_like(annotated)
                colored[:, :, 1] = m8  # green tint
                annotated = cv2.addWeighted(annotated, 1.0, colored, 0.4, 0)

        # Save annotated frame and video
        if SAVE_JPEGS_EVERY_N and (global_index % SAVE_JPEGS_EVERY_N == 0):
            frame_path = os.path.join(output_folder, f"frame_{global_index:05d}.jpg")
            cv2.imwrite(frame_path, annotated)
        out.write(annotated)

        # CSV row buffering or direct write
        if BUFFER_CSV:
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i]
                rows.append([global_index, timestamp, int(labels[i]), float(scores[i]), float(x1), float(y1), float(x2 - x1), float(y2 - y1)])
        else:
            with open(csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes[i]
                    writer.writerow([global_index, timestamp, int(labels[i]), float(scores[i]), float(x1), float(y1), float(x2 - x1), float(y2 - y1)])

        if (frame_index % PROGRESS_EVERY_N == 0) or (frame_index + 1 >= process_total):
            progress_bar(frame_index, process_total, "Processing frames")

cap.release()
out.release()

# write buffered CSV once
if BUFFER_CSV:
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_index", "timestamp", "label", "score", "x", "y", "w", "h"])
        writer.writerows(rows)

print(f"✅ Subset: {subset} ({start_frame}-{end_frame}) | Processed {process_total} frames with custom detector")
print(f"✅ Annotated frames: {output_folder}/")
print(f"✅ CSV metadata: {csv_path}")
print(f"✅ Summary video: {summary_video_path}")
print(f"⏱️ Runtime: {time.time()-start_time:.2f}s")
