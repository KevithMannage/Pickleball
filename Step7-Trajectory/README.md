# Step 7 - Trajectory

Draws the ball's path over the last few frames on every frame of the video. No GPU needed.

```bash
python Step7-Trajectory/show_trajectory.py vidoes/1_1.mp4 predictions/1_1/new/1_1_pred.csv

# compare with the ground truth: prediction in yellow, label in green
python Step7-Trajectory/show_trajectory.py vidoes/1_1.mp4 predictions/1_1/new/1_1_pred.csv --labels fixed_csv/1_1_fixed.csv

# a folder of frames from Step 1 works in place of the video
python Step7-Trajectory/show_trajectory.py frames/1_1_frames predictions/1_1/1_1_pred.csv --fps 30
```

The video is saved as `<video>_trajectory.mp4` next to the prediction CSV, or wherever `--out` points.

| Option | Default | Meaning |
| --- | --- | --- |
| `--trail` | 8 | Number of frames in the trail |
| `--style` | `comet` | `comet`, `dots`, `line`, or `rings` for plain yellow rings |
| `--start`, `--end` | whole video | Frame range to render |
| `--save-frames` | off | Also save each frame as a PNG |

Frames with no ball leave a gap in the trail. Points guessed by the optional tracker are drawn hollow.
