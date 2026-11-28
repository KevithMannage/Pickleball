"""
Fine-tune an existing pixel-coordinate CSV (Frame,Visibility,X,Y) against a
folder of already-extracted frames (e.g. frames/2_1_frames/0.png, 1.png, ...),
instead of re-reading a video with labelling_tool.py's normalized-coordinate
format.

Usage:
    python Step2-Labelling/labelling_tool_frames.py \
        --frames_dir frames/2_1_frames \
        --csv_path fixed_csv/2_1_1_fixed.csv

Controls (same as labelling_tool.py):
    left-click   : set ball position at cursor
    middle-click : clear ball position (mark frame as no ball)
    n / p        : next / previous frame
    f / l        : jump to first / last frame
    > / <        : fast forward / backward 36 frames
    d            : clear ball position on current frame (mark as no ball)
    s            : save
    e            : exit (warns if unsaved)
"""
import argparse
import os
import os.path as osp
import sys

import cv2


def load_info(csv_path, n_frames):
    info = {idx: {"Frame": idx, "Visibility": 0, "X": -1, "Y": -1} for idx in range(n_frames)}
    with open(csv_path, "r") as f:
        lines = f.readlines()
    for line in lines[1:]:
        frame, vis, x, y = line.strip().split(",")
        frame = int(frame)
        if frame not in info:
            continue
        info[frame] = {"Frame": frame, "Visibility": int(vis), "X": float(x), "Y": float(y)}
    return info


def save_info(info, csv_path):
    try:
        with open(csv_path, "w") as f:
            f.write("Frame,Visibility,X,Y\n")
            for frame in sorted(info):
                row = info[frame]
                x = int(round(row["X"])) if row["Visibility"] == 1 else 0
                y = int(round(row["Y"])) if row["Visibility"] == 1 else 0
                f.write(f"{row['Frame']},{row['Visibility']},{x},{y}\n")
        print("Save info successfully into", csv_path)
        return True
    except Exception as e:
        print("Save info failure:", e)
        return False


def show_image(frame_no, info):
    image = cv2.imread(osp.join(frames_dir, f"{frame_no}.png"))
    row = info[frame_no]
    if row["Visibility"] == 1:
        cv2.circle(image, (int(row["X"]), int(row["Y"])), 5, (0, 0, 255), -1)
    cv2.putText(image, f"Frame: {frame_no}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                2, (255, 0, 0), 3, cv2.LINE_AA)
    return image


def ball_label(event, x, y, flags, param):
    global frame_no, info, image
    if event == cv2.EVENT_LBUTTONDOWN:
        info[frame_no]["X"] = x
        info[frame_no]["Y"] = y
        info[frame_no]["Visibility"] = 1
        image = show_image(frame_no, info)
    elif event == cv2.EVENT_MBUTTONDOWN:
        info[frame_no]["X"] = -1
        info[frame_no]["Y"] = -1
        info[frame_no]["Visibility"] = 0
        image = show_image(frame_no, info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames_dir", required=True, help="folder of <index>.png frames")
    ap.add_argument("--csv_path", required=True, help="pixel-format CSV (Frame,Visibility,X,Y)")
    args = ap.parse_args()

    frames_dir = args.frames_dir
    if not osp.isdir(frames_dir):
        print("Not a valid frames directory!")
        sys.exit(1)
    if not osp.isfile(args.csv_path):
        print("Not a valid csv file!")
        sys.exit(1)

    n_frames = len([f for f in os.listdir(frames_dir) if f.endswith(".png")])
    info = load_info(args.csv_path, n_frames)
    print(f"Loaded {n_frames} frames and labels from {args.csv_path}")

    frame_no = 0
    labelled_frames = [idx for idx, row in info.items() if row["Visibility"] == 1]
    if labelled_frames:
        frame_no = min(max(labelled_frames) + 1, n_frames - 1)
        print("Resuming after last labelled frame. Starting at Frame No.{}".format(frame_no))

    image = show_image(frame_no, info)
    cv2.namedWindow("imgLabel", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("imgLabel", 1280, 720)

    saved_success = False
    while True:
        leave = "y"
        cv2.imshow("imgLabel", image)
        cv2.setMouseCallback("imgLabel", ball_label)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("e"):
            if not saved_success:
                print("You forget to save file!")
                while True:
                    leave = input("Really want to leave without saving? [Y/N]").lower()
                    if leave not in ("y", "n"):
                        print("Please type 'y/Y' or 'n/N'")
                        continue
                    break
            if leave == "y":
                cv2.destroyAllWindows()
                print("Exit label program")
                sys.exit(0)

        elif key == ord("d"):
            info[frame_no]["X"] = -1
            info[frame_no]["Y"] = -1
            info[frame_no]["Visibility"] = 0
            image = show_image(frame_no, info)
            print("Cleared Frame No.{}".format(frame_no))

        elif key == ord("s"):
            saved_success = save_info(info, args.csv_path)

        elif key == ord("n"):
            if frame_no >= n_frames - 1:
                print("This is the last frame")
            else:
                frame_no += 1
                image = show_image(frame_no, info)
                print("Frame No.{}".format(frame_no))

        elif key == ord("p"):
            if frame_no == 0:
                print("This is the first frame")
            else:
                frame_no -= 1
                image = show_image(frame_no, info)
                print("Frame No.{}".format(frame_no))

        elif key == ord("f"):
            frame_no = 0
            image = show_image(frame_no, info)
            print("Frame No.{}".format(frame_no))

        elif key == ord("l"):
            frame_no = n_frames - 1
            image = show_image(frame_no, info)
            print("Frame No.{}".format(frame_no))

        elif key == ord(">"):
            frame_no = min(frame_no + 36, n_frames - 1)
            image = show_image(frame_no, info)
            print("Frame No.{}".format(frame_no))

        elif key == ord("<"):
            frame_no = max(frame_no - 36, 0)
            image = show_image(frame_no, info)
            print("Frame No.{}".format(frame_no))
