"""
Step 6 - model performance.

Compares prediction CSVs (from infer_video.py / Step 5) against ground-truth
labels (from Step 3, fixed_csv/<stem>_fixed.csv) and reports TP, TN, FP1,
FP2, FN, accuracy, precision, recall and F1. Modelled on
Step7-Performance/model_performance.ipynb from TrackNet-Pickleball.

Per-frame outcome (pred = model output, true = label):
    TP   ball labelled, ball predicted, distance <= tolerance
    FP1  ball labelled, ball predicted, distance >  tolerance (wrong location)
    FP2  no ball labelled, ball predicted                     (ghost ball)
    FN   ball labelled, no ball predicted                     (missed ball)
    TN   no ball labelled, no ball predicted

    accuracy  = (TP + TN) / all frames
    precision = TP / (TP + FP1 + FP2)
    recall    = TP / (TP + FN)          (add --strict to count FP1 as a miss too)
    F1        = 2 * precision * recall / (precision + recall)

The distance tolerance scales with the frame size, as in the reference:
    tolerance_px = --tol * sqrt(width^2 + height^2)     (0.0075 -> 16.5 px at 1920x1080)
or set it directly with --tol-px.

Usage (run from the repository root):
    # one labels file, prediction CSVs found automatically under predictions/<stem>/
    python Step6-Performance/model_performance.py fixed_csv/1_1_fixed.csv

    # explicit prediction CSVs, named so the table can compare them
    python Step6-Performance/model_performance.py fixed_csv/1_1_fixed.csv
        --pred new=predictions/1_1/new/1_1_pred.csv old=predictions/1_1/old/1_1_pred.csv

    # every labels file, split into frame ranges, coasted points counted as "no ball"
    python Step6-Performance/model_performance.py fixed_csv/*.csv --range 0:500 500: --detections-only
"""
import argparse
import glob
import math
import os
import os.path as osp
import sys

import cv2
import numpy as np
import pandas as pd

OUTCOMES = ["TP", "TN", "FP1", "FP2", "FN"]
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def label_stem(labels_csv):
    stem = osp.splitext(osp.basename(labels_csv))[0]
    return stem[:-len("_fixed")] if stem.endswith("_fixed") else stem


def load_labels(path):
    """fixed_csv format: Frame,Visibility,X,Y in pixels (0,0 when no ball)."""
    df = pd.read_csv(path)
    df = df.rename(columns={"Ball": "Visibility", "x": "X", "y": "Y"})
    vis = df["Visibility"].fillna(0).astype(int) == 1
    return pd.DataFrame({
        "Frame": df["Frame"].astype(int),
        "true_vis": vis,
        "true_x": pd.to_numeric(df["X"], errors="coerce").where(vis),
        "true_y": pd.to_numeric(df["Y"], errors="coerce").where(vis),
    }).drop_duplicates("Frame").set_index("Frame")


def load_preds(path, detections_only=False):
    """infer_video.py format: Frame,Visibility,X,Y,Score,Source (blank X/Y when no ball)."""
    df = pd.read_csv(path)
    x = pd.to_numeric(df["X"], errors="coerce")
    y = pd.to_numeric(df["Y"], errors="coerce")
    vis = (df["Visibility"].fillna(0).astype(int) == 1) & x.notna() & y.notna() & (x >= 0) & (y >= 0)
    if detections_only and "Source" in df.columns:
        vis &= df["Source"].astype(str) != "predicted"
    return pd.DataFrame({
        "Frame": df["Frame"].astype(int),
        "pred_vis": vis,
        "pred_x": x.where(vis),
        "pred_y": y.where(vis),
    }).drop_duplicates("Frame").set_index("Frame")


def find_pred_csvs(stem, pred_root):
    """predictions/<stem>/<stem>_pred.csv       -> version 'default'
       predictions/<stem>/<ver>/<stem>_pred.csv -> version '<ver>'"""
    found = []
    flat = osp.join(pred_root, stem, f"{stem}_pred.csv")
    if osp.exists(flat):
        found.append(("default", flat))
    for p in sorted(glob.glob(osp.join(pred_root, stem, "*", f"{stem}_pred.csv"))):
        found.append((osp.basename(osp.dirname(p)), p))
    return found


def frame_size(stem, args):
    """Original frame size, used to scale the distance tolerance."""
    if args.width and args.height:
        return args.width, args.height
    candidates = [args.video] if args.video else []
    candidates += [p for p in glob.glob(osp.join("vidoes", stem + ".*")) if p.lower().endswith(VIDEO_EXTS)]
    for v in candidates:
        cap = cv2.VideoCapture(v)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w and h:
            return w, h
    frames_dir = osp.join("frames", f"{stem}_frames")
    imgs = sorted(glob.glob(osp.join(frames_dir, "*.png")) + glob.glob(osp.join(frames_dir, "*.jpg")))
    if imgs:
        img = cv2.imread(imgs[0])
        if img is not None:
            return img.shape[1], img.shape[0]
    return None


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def classify(df, tol_px):
    """Add 'outcome' and 'dist' columns to a joined labels+preds frame."""
    dist = np.hypot(df["pred_x"] - df["true_x"], df["pred_y"] - df["true_y"])
    tv, pv = df["true_vis"], df["pred_vis"]
    outcome = np.select(
        [tv & pv & (dist <= tol_px), tv & pv, ~tv & pv, tv & ~pv],
        ["TP", "FP1", "FP2", "FN"],
        default="TN",
    )
    out = df.copy()
    out["dist"] = dist
    out["outcome"] = outcome
    return out


def metrics_from_counts(c, strict=False):
    tp, tn, fp1, fp2, fn = (c[k] for k in OUTCOMES)
    total = tp + tn + fp1 + fp2 + fn
    miss = fn + (fp1 if strict else 0)

    def ratio(a, b):
        return a / b if b else 0.0

    prec = ratio(tp, tp + fp1 + fp2)
    rec = ratio(tp, tp + miss)
    return {
        "accuracy": round(100 * ratio(tp + tn, total), 2),
        "precision": round(100 * prec, 2),
        "recall": round(100 * rec, 2),
        "f1": round(100 * ratio(2 * prec * rec, prec + rec), 2),
    }


def summarize(df, strict=False):
    c = {k: int((df["outcome"] == k).sum()) for k in OUTCOMES}
    tp_dist = df.loc[df["outcome"] == "TP", "dist"]
    return {
        "frames": sum(c.values()),
        **c,
        **metrics_from_counts(c, strict),
        "mean_tp_err_px": round(float(tp_dist.mean()), 2) if len(tp_dist) else float("nan"),
        "median_tp_err_px": round(float(tp_dist.median()), 2) if len(tp_dist) else float("nan"),
    }


def parse_range(text):
    """'0:500' -> (0, 500), '500:' -> (500, None), ':' or 'all' -> (None, None). END is exclusive."""
    if text in ("all", ":"):
        return None, None
    if ":" not in text:
        sys.exit(f"--range must look like START:END, got {text}")
    a, b = text.split(":", 1)
    return (int(a) if a else None), (int(b) if b else None)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels", nargs="+", help="ground-truth CSV(s) from Step 3, e.g. fixed_csv/1_1_fixed.csv")
    ap.add_argument("--pred", nargs="+", default=None, metavar="[NAME=]PATH",
                    help="prediction CSV(s) to score (only with a single labels file). "
                         "Default: search --pred-root/<stem>/ for <stem>_pred.csv")
    ap.add_argument("--pred-root", default="predictions",
                    help="where to search for predictions (default: predictions)")
    ap.add_argument("--tol", type=float, default=0.0075,
                    help="distance tolerance as a fraction of the frame diagonal (default: 0.0075)")
    ap.add_argument("--tol-px", type=float, default=None, help="distance tolerance in pixels (overrides --tol)")
    ap.add_argument("--video", default=None, help="source video, used only to read the frame size")
    ap.add_argument("--width", type=int, default=None, help="frame width in pixels")
    ap.add_argument("--height", type=int, default=None, help="frame height in pixels")
    ap.add_argument("--range", nargs="+", default=["all"], metavar="START:END",
                    help="frame ranges to score separately, END exclusive, e.g. 0:500 500: (default: all)")
    ap.add_argument("--detections-only", action="store_true",
                    help="treat tracker-extrapolated points (Source=predicted) as 'no ball'")
    ap.add_argument("--strict", action="store_true",
                    help="count a wrong-location detection (FP1) as a miss in recall too")
    ap.add_argument("--out", default=osp.join("predictions", "metrics.csv"),
                    help="metrics table to write (default: predictions/metrics.csv)")
    ap.add_argument("--per-frame", action="store_true",
                    help="also write <pred>_outcomes.csv next to each prediction CSV")
    args = ap.parse_args()

    if args.pred and len(args.labels) > 1:
        sys.exit("--pred can only be used with a single labels file")

    ranges = [parse_range(r) for r in args.range]
    results = []
    for labels_csv in args.labels:
        stem = label_stem(labels_csv)
        labels = load_labels(labels_csv)

        if args.pred:
            preds = [tuple(s.split("=", 1)) if "=" in s else (osp.splitext(osp.basename(s))[0], s)
                     for s in args.pred]
        else:
            preds = find_pred_csvs(stem, args.pred_root)
        if not preds:
            print(f"[skip] {stem}: no prediction CSV under {osp.join(args.pred_root, stem)}")
            continue

        w = h = None
        if args.tol_px is not None:
            tol_px = args.tol_px
        else:
            size = frame_size(stem, args)
            if size is None:
                print(f"[skip] {stem}: frame size unknown, pass --video, --width/--height or --tol-px")
                continue
            w, h = size
            tol_px = args.tol * math.hypot(w, h)

        for name, pred_csv in preds:
            pred = load_preds(pred_csv, args.detections_only)
            # score every labelled frame; a labelled frame with no prediction row counts as "no ball"
            df = labels.join(pred, how="left")
            df["pred_vis"] = df["pred_vis"].astype("boolean").fillna(False).astype(bool)
            missing = int((~labels.index.isin(pred.index)).sum())
            df = classify(df, tol_px)

            if args.per_frame:
                per_frame_path = osp.splitext(pred_csv)[0] + "_outcomes.csv"
                df.reset_index().to_csv(per_frame_path, index=False)
                print(f"per-frame outcomes: {per_frame_path}")

            for start, end in ranges:
                sub = df
                if start is not None:
                    sub = sub[sub.index >= start]
                if end is not None:
                    sub = sub[sub.index < end]
                if sub.empty:
                    continue
                results.append({
                    "video": stem,
                    "weights_version": name,
                    "start_frame": int(sub.index.min()),
                    "end_frame": int(sub.index.max()),
                    **summarize(sub, args.strict),
                    "tol_px": round(tol_px, 2),
                    "vid_width": w,
                    "vid_height": h,
                    "labelled_frames_without_pred": missing,
                    "pred_csv": pred_csv,
                })

    if not results:
        sys.exit("nothing scored")

    table = pd.DataFrame(results)
    out_dir = osp.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    table.to_csv(args.out, index=False)

    show = ["video", "weights_version", "start_frame", "end_frame", "frames", *OUTCOMES,
            "accuracy", "precision", "recall", "f1", "mean_tp_err_px", "tol_px"]
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(table[show].to_string(index=False))

    if table["video"].nunique() > 1:
        print("\noverall, counts summed over videos (first --range only):")
        full = table.drop_duplicates(["video", "weights_version"])
        for name, grp in full.groupby("weights_version"):
            c = {k: int(grp[k].sum()) for k in OUTCOMES}
            m = metrics_from_counts(c, args.strict)
            print(f"  {name:<10} frames {sum(c.values()):>7}  acc {m['accuracy']:6.2f}  "
                  f"prec {m['precision']:6.2f}  rec {m['recall']:6.2f}  f1 {m['f1']:6.2f}")
    print(f"\nmetrics saved: {args.out}")


if __name__ == "__main__":
    main()
