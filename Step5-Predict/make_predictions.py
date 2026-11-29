"""
Step 5 - batch predictions.

Runs infer_video.py on one or more videos with one or more weight files and
writes one prediction CSV per (video, weights version). Modelled on
Step6-Predict/make_predictions.ipynb from TrackNet-Pickleball, which compares
"old" (pre-trained) and "new" (fine-tuned) weights on the same clips.

Each run writes:
    predictions/<stem>/<version>/<stem>_pred.csv       Frame,Visibility,X,Y,Score,Source
    predictions/<stem>/<version>/<stem>_annotated.mp4
    predictions/<stem>/<version>/<stem>_annotated_frames/

Usage (run from the repository root):
    # fine-tuned weights only (auto-detected, version name "new")
    python Step5-Predict/make_predictions.py vidoes/1_1.mp4 vidoes/1_2.mp4

    # every video in a folder, fine-tuned vs zero-shot tennis weights
    python Step5-Predict/make_predictions.py vidoes --weights new=weights/wasb_pickleball.pth.zip old=tennis

    # anything after "--" is passed straight to infer_video.py
    python Step5-Predict/make_predictions.py vidoes -- --score-threshold 0.4
    python Step5-Predict/make_predictions.py vidoes -- --tracker online --no-coast

The special weights value "tennis" means the zero-shot WASB tennis checkpoint
(weights/wasb_tennis_best.pth.tar), downloaded on first use.
"""
import argparse
import glob
import os
import os.path as osp
import subprocess
import sys
import time

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
INFER_SCRIPT = osp.join(REPO_ROOT, "infer_video.py")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".m4v")


def collect_videos(inputs):
    videos = []
    for item in inputs:
        if osp.isdir(item):
            for p in sorted(glob.glob(osp.join(item, "*"))):
                if p.lower().endswith(VIDEO_EXTS):
                    videos.append(p)
        elif osp.isfile(item):
            videos.append(item)
        else:
            sys.exit(f"not found: {item}")
    if not videos:
        sys.exit("no videos found")
    return videos


def parse_weights(specs):
    """['new=path', 'old=tennis'] -> [('new', 'path'), ('old', 'tennis')]"""
    if not specs:
        return [("new", None)]  # None -> infer_video.py picks the fine-tuned checkpoint itself
    out = []
    for spec in specs:
        if "=" not in spec:
            sys.exit(f"--weights entries must look like NAME=PATH, got: {spec}")
        name, path = spec.split("=", 1)
        out.append((name.strip(), path.strip()))
    return out


def resolve_tennis():
    """Return the zero-shot tennis checkpoint path, downloading it if needed."""
    sys.path.insert(0, REPO_ROOT)
    cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        from infer_video import ensure_tennis_checkpoint
        return osp.abspath(ensure_tennis_checkpoint())
    finally:
        os.chdir(cwd)


def main():
    argv = sys.argv[1:]
    passthrough = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1:]

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="video files and/or folders of videos")
    ap.add_argument("--weights", nargs="+", default=None, metavar="NAME=PATH",
                    help="weight versions to compare, e.g. new=weights/wasb_pickleball.pth.zip old=tennis "
                         "(default: the fine-tuned checkpoint, named 'new')")
    ap.add_argument("--out-root", default="predictions", help="root output folder (default: predictions)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip a (video, version) pair whose prediction CSV already exists")
    args = ap.parse_args(argv)

    videos = collect_videos(args.inputs)
    versions = parse_weights(args.weights)
    versions = [(n, resolve_tennis() if p == "tennis" else p) for n, p in versions]

    print(f"{len(videos)} video(s) x {len(versions)} weight version(s)")
    summary = []
    for video in videos:
        stem = osp.splitext(osp.basename(video))[0]
        for name, weights in versions:
            out_dir = osp.join(args.out_root, stem, name)
            csv_path = osp.join(out_dir, f"{stem}_pred.csv")
            if args.skip_existing and osp.exists(csv_path):
                print(f"[skip] {csv_path} exists")
                summary.append((stem, name, "skipped", csv_path))
                continue

            cmd = [sys.executable, INFER_SCRIPT, osp.abspath(video), "--out-dir", osp.abspath(out_dir)]
            if weights:
                cmd += ["--weights", osp.abspath(weights)]
            cmd += passthrough
            print(f"\n=== {stem} / {name} ===")
            print(" ".join(cmd))
            t0 = time.time()
            ret = subprocess.call(cmd, cwd=REPO_ROOT)
            status = "ok" if ret == 0 else f"failed (exit {ret})"
            summary.append((stem, name, f"{status}, {time.time() - t0:.0f}s", csv_path))

    print("\nsummary:")
    for stem, name, status, path in summary:
        print(f"  {stem:<20} {name:<10} {status:<20} {path}")
    if any("failed" in s[2] for s in summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
