# Pickleball Ball Tracking with WASB

Track pickleballs in video with **WASB (Widely Applicable Strong Baseline)**. This project fine-tunes WASB's pre-trained tennis model on a custom pickleball dataset and evaluates it on 20,000 newly annotated pickleball frames.

## Project workflow

1. Extract frames from pickleball videos.
2. Annotate the ball position in each frame.
3. Convert the normalized labels into original-frame pixel coordinates.
4. Fine-tune the pre-trained tennis WASB weights on the pickleball dataset.
5. Run inference to generate ball-position predictions and annotated videos.
6. Measure performance against the labels.
7. Draw the ball trajectory on the video.

## Training notebook

The transfer-learning notebook is available on Kaggle:

[WASB Transfer Learning on Pickleball](https://www.kaggle.com/code/kevithmalitha/wsab-transfer-learn-on-pickleball)

## Prepare training data

### 1. Install dependencies

From the repository root, run:

```bash
pip install -r reqirement.txt
```

### 2. Add a video

Place a video in `vidoes/`. The commands below use `1.mp4` as an example; replace it with your video filename.

### 3. Extract video frames

```bash
python Step1-Frames/video_to_frames.py vidoes/1.mp4 frames/1_frames
```

This creates one PNG image per video frame in `frames/1_frames/`.

### 4. Label the ball

Launch the labeling tool with the source video:

```bash
python Step2-Labelling/labelling_tool.py --label_video_path vidoes/1.mp4
```

The tool saves labels to `csv/1.csv`. Use the controls in the tool to mark ball positions, press `s` to save, and `e` to exit.

### 5. Convert labels to pixel coordinates

```bash
python Step3-FixLabels/fix_labels.py csv/1.csv 1_fixed.csv --frames_dir frames/1_frames
```

The converted labels are saved to `fixed_csv/1_fixed.csv`.

## Run inference

### Model weights

The fine-tuned pickleball weights are published with the [latest release](https://github.com/KevithMannage/Pickleball/releases/latest) as `wasb_pickleball.pth.zip` (6.1 MB). You don't need to download them by hand. The first time you run inference, the script downloads them into `weights/`. To download them manually instead, save the file as `weights/wasb_pickleball.pth.zip`.

If the download fails, the script warns you and falls back to WASB's original tennis weights, which were never trained on pickleball.

### Run on a video

Run the fine-tuned model on a video:

```bash
python infer_video.py vidoes/1.mp4
```

By default, the script uses the fine-tuned weights in `weights/wasb_pickleball.pth.zip` and writes results to `predictions/1/`. The output includes a prediction CSV and an annotated video. Use `python infer_video.py --help` to see additional options.

By default the ball position comes from the model alone. Add `--tracker online` to also use a trajectory-fit tracker, which fills short gaps and searches near the ball's expected path.

## Example output

Three seconds of `3_4.mp4` (frames 1010 to 1100), with the ball detected by the fine-tuned model alone.

**Original video**

![Original video](assets/3_4_original.gif)

**Annotated video**: a red dot marks the detected ball. The dot is enlarged in this preview so it shows at GIF size. The real output uses a 3-pixel dot, which you can change with `--marker-radius`.

![Annotated video](assets/3_4_annotated.gif)

**Trajectory video**: the yellow trail is the model's prediction over the last 8 frames, and the green trail is the hand-labelled ball.

![Trajectory video](assets/3_4_trajectory.gif)

## Evaluate and visualise

These steps follow the predict, performance and trajectory steps of [TrackNet-Pickleball](https://github.com/AndrewDettor/TrackNet-Pickleball).

```bash
# Step 5: predict on many videos, optionally comparing weights
python Step5-Predict/make_predictions.py vidoes --weights new=weights/wasb_pickleball.pth.zip old=tennis

# Step 6: precision, recall, F1 and accuracy against the fixed labels
python Step6-Performance/model_performance.py fixed_csv/1_1_fixed.csv

# Step 7: draw the ball trajectory, with the labels for comparison
python Step7-Trajectory/show_trajectory.py vidoes/1_1.mp4 predictions/1_1/new/1_1_pred.csv --labels fixed_csv/1_1_fixed.csv
```

See the README in each folder for details.

## Repository structure

| Path | Description |
| --- | --- |
| `Step1-Frames/` | Extract frames from videos |
| `Step2-Labelling/` | Label ball positions |
| `Step3-FixLabels/` | Convert labels to original-frame pixel coordinates |
| `Step4-Model_Training/` | Model training resources |
| `Step5-Predict/` | Batch predictions, optionally comparing weights |
| `Step6-Performance/` | Precision, recall, F1 and accuracy against labels |
| `Step7-Trajectory/` | Ball trajectory video |
| `frames/` | Extracted video frames |
| `csv/` | Raw annotation CSV files |
| `fixed_csv/` | Converted training-label CSV files |
| `weights/` | Model weights |
| `assets/` | Example output previews used in this README |
| `infer_video.py` | Run inference and create annotated outputs |

## Credits

This project builds on [WASB-SBDT](https://github.com/nttcom/WASB-SBDT) and uses its pre-trained tennis model weights as the starting point for pickleball fine-tuning.
