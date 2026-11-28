"""
Step 7 - ball trajectory video.

Draws the ball's recent path (a trail of the last N predicted positions) on
every frame of the source video. Modelled on
Step8-Trajectory/show_trajectory.ipynb from TrackNet-Pickleball, which keeps
the last 8 positions in a queue and draws them on each frame.

Differences from the reference:
  * frames with no ball leave a gap in the trail instead of a dot at (-1, -1);
  * older points fade and shrink, and consecutive points are joined by lines
    (use --style rings for the reference look: equal-size yellow rings);
  * tracker-extrapolated points (Source=predicted) are drawn hollow;
  * --labels overlays the ground-truth trail in a second colour, so the
    prediction and the label can be compared by eye.

Usage (run from the repository root):
    python Step7-Trajectory/show_trajectory.py vidoes/1_1.mp4 predictions/1_1/1_1_pred.csv
    python Step7-Trajectory/show_trajectory.py vidoes/1_1.mp4 predictions/1_1/new/1_1_pred.csv \
        --labels fixed_csv/1_1_fixed.csv --trail 12
    python Step7-Trajectory/show_trajectory.py frames/1_1_frames predictions/1_1/1_1_pred.csv --fps 30

The first argument can be a video file or a folder of frames from Step 1
(0.png, 1.png, ...). Output defaults to <pred_dir>/<stem>_trajectory.mp4.
"""
import argparse
import glob
import os
import os.path as osp
import re
import sys
from collections import deque

import cv2
import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(it, **_):
        return it

# BGR colours
PRED_COLOR = (0, 255, 255)   # yellow, as in the reference
LABEL_COLOR = (0, 200, 0)    # green


# ---------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------
def load_points(path, is_label=False):
    """Return {frame: (x, y, extrapolated)} for frames with a ball.

    Accepts the infer_video.py format (Frame,Visibility,X,Y,Score,Source) and
    the fixed_csv label format (Frame,Visibility,X,Y with 0,0 = no ball).
    """
    df = pd.read_csv(path).rename(columns={"Ball": "Visibility", "x": "X", "y": "Y"})
    x = pd.to_numeric(df["X"], errors="coerce")
    y = pd.to_numeric(df["Y"], errors="coerce")
    vis = (df["Visibility"].fillna(0).astype(int) == 1) & x.notna() & y.notna() & (x >= 0) & (y >= 0)
    if is_label:
        vis &= ~((x == 0) & (y == 0))
    src = df["Source"].astype(str) if "Source" in df.columns else pd.Series([""] * len(df))
    pts = {}
    for f, ok, xi, yi, s in zip(df["Frame"].astype(int), vis, x, y, src):
        if ok:
            pts[f] = (int(round(xi)), int(round(yi)), s == "predicted")
    return pts


def frame_source(src, fps_arg):
    """Yield (index, frame) from a video file or a folder of numbered images; also return fps and size."""
    if osp.isdir(src):
        files = glob.glob(osp.join(src, "*.png")) + glob.glob(osp.join(src, "*.jpg"))

        def key(p):
            m = re.search(r"(\d+)", osp.basename(p))
            return int(m.group(1)) if m else -1

        files = sorted(files, key=key)
        if not files:
            sys.exit(f"no .png/.jpg frames in {src}")
        first = cv2.imread(files[0])
        h, w = first.shape[:2]

        def gen():
            for p in files:
                img = cv2.imread(p)
                if img is not None:
                    yield key(p), img

        return gen(), fps_arg or 30.0, (w, h), len(files)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"cannot open {src}")
    fps = fps_arg or cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def gen():
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield i, img
            i += 1
        cap.release()

    return gen(), fps, (w, h), n


# ---------------------------------------------------------------------------
# drawing
# ---------------------------------------------------------------------------
def draw_trail(img, trail, color, style, radius, thickness):
    """trail[0] is the current frame, trail[-1] the oldest; None marks a frame with no ball."""
    n = len(trail)
    if style == "rings":  # reference look: same-size rings, no lines, no fading
        for p in trail:
            if p is not None:
                cv2.circle(img, (p[0], p[1]), radius, color, thickness, cv2.LINE_AA)
        return img

    overlay = img.copy()
    # lines between consecutive frames that both have a ball, oldest first so new ones sit on top
    if style in ("line", "comet"):
        for k in range(n - 1, 0, -1):
            a, b = trail[k], trail[k - 1]
            if a is None or b is None:
                continue
            fade = 1.0 - k / n
            t = max(1, int(round(thickness * (0.5 + fade))))
            cv2.line(overlay, (a[0], a[1]), (b[0], b[1]), color, t, cv2.LINE_AA)
    # dots, shrinking with age; extrapolated points drawn hollow
    if style in ("dots", "comet"):
        for k in range(n - 1, -1, -1):
            p = trail[k]
            if p is None:
                continue
            fade = 1.0 - k / n
            r = max(2, int(round(radius * (0.4 + 0.6 * fade))))
            fill = thickness if p[2] else -1
            cv2.circle(overlay, (p[0], p[1]), r, color, fill, cv2.LINE_AA)
    elif style == "line" and trail[0] is not None:
        p = trail[0]
        cv2.circle(overlay, (p[0], p[1]), radius, color, thickness if p[2] else -1, cv2.LINE_AA)

    # blend: newest points fully opaque, trail slightly transparent
    return cv2.addWeighted(overlay, 0.85, img, 0.15, 0)


def draw_legend(img, items, scale):
    y = int(30 * scale)
    for text, color in items:
        cv2.circle(img, (int(20 * scale), y - int(6 * scale)), int(7 * scale), color, -1, cv2.LINE_AA)
        cv2.putText(img, text, (int(35 * scale), y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale,
                    (0, 0, 0), max(1, int(4 * scale)), cv2.LINE_AA)
        cv2.putText(img, text, (int(35 * scale), y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale,
                    (255, 255, 255), max(1, int(1.5 * scale)), cv2.LINE_AA)
        y += int(28 * scale)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="source video, or a folder of frames from Step 1")
    ap.add_argument("pred_csv", help="prediction CSV from infer_video.py / Step 5")
    ap.add_argument("--labels", default=None, help="ground-truth CSV (fixed_csv/<stem>_fixed.csv) to overlay")
    ap.add_argument("--out", default=None, help="output video (default: <pred_dir>/<stem>_trajectory.mp4)")
    ap.add_argument("--trail", type=int, default=8, help="number of frames in the trail (default: 8)")
    ap.add_argument("--style", choices=["comet", "dots", "line", "rings"], default="comet",
                    help="comet = fading dots joined by lines (default); rings = reference look")
    ap.add_argument("--radius", type=int, default=None, help="dot radius in px (default: scales with frame size)")
    ap.add_argument("--start", type=int, default=0, help="first frame to write")
    ap.add_argument("--end", type=int, default=None, help="last frame to write (exclusive)")
    ap.add_argument("--fps", type=float, default=None, help="output fps (default: source fps, or 30 for frames)")
    ap.add_argument("--no-legend", action="store_true", help="hide the colour legend")
    ap.add_argument("--save-frames", action="store_true", help="also save every output frame as a PNG")
    args = ap.parse_args()

    pred = load_points(args.pred_csv)
    label = load_points(args.labels, is_label=True) if args.labels else None

    frames, fps, (W, H), n = frame_source(args.source, args.fps)
    stem = osp.splitext(osp.basename(osp.normpath(args.source)))[0]
    stem = stem[:-len("_frames")] if stem.endswith("_frames") else stem
    out_path = args.out or osp.join(osp.dirname(args.pred_csv) or ".", f"{stem}_trajectory.mp4")
    os.makedirs(osp.dirname(out_path) or ".", exist_ok=True)
    frames_dir = osp.splitext(out_path)[0] + "_frames"
    if args.save_frames:
        os.makedirs(frames_dir, exist_ok=True)

    scale = max(W, H) / 1280.0
    radius = args.radius or max(4, int(round(8 * scale)))
    thickness = max(1, int(round(2 * scale)))
    print(f"source: {args.source}  {W}x{H} @ {fps:.1f} fps, {n} frames")
    print(f"predictions: {len(pred)} frames with a ball" +
          (f", labels: {len(label)} frames with a ball" if label is not None else ""))

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    pred_trail = deque([None] * args.trail, maxlen=args.trail)
    label_trail = deque([None] * args.trail, maxlen=args.trail)
    legend = [("prediction", PRED_COLOR)] + ([("label", LABEL_COLOR)] if label is not None else [])

    written = 0
    for i, img in tqdm(frames, total=n, desc="trajectory"):
        if args.end is not None and i >= args.end:
            break
        # the trail is built from every frame, so it is already full when --start is reached
        pred_trail.appendleft(pred.get(i))
        if label is not None:
            label_trail.appendleft(label.get(i))
        if i < args.start:
            continue
        if img.shape[1] != W or img.shape[0] != H:
            img = cv2.resize(img, (W, H))
        if label is not None:
            img = draw_trail(img, list(label_trail), LABEL_COLOR, args.style, radius, thickness)
        img = draw_trail(img, list(pred_trail), PRED_COLOR, args.style, radius, thickness)
        if not args.no_legend:
            draw_legend(img, legend, scale)
        writer.write(img)
        if args.save_frames:
            cv2.imwrite(osp.join(frames_dir, f"{i}.png"), img)
        written += 1
    writer.release()

    print(f"trajectory video saved: {out_path} ({written} frames)")
    if args.save_frames:
        print(f"trajectory frames saved: {frames_dir}")


if __name__ == "__main__":
    main()
