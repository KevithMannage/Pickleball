# Step 5 - Predict

Runs `infer_video.py` on one or more videos with one or more sets of weights, and writes one prediction CSV per video and weights version. Use it to compare the fine-tuned pickleball model against the zero-shot tennis model.

```bash
# fine-tuned weights on every video in vidoes/
python Step5-Predict/make_predictions.py vidoes

# fine-tuned ("new") vs zero-shot tennis ("old") weights
python Step5-Predict/make_predictions.py vidoes/1_1.mp4 --weights new=wasb_pickleball_final.pth.zip old=tennis

# options after "--" go straight to infer_video.py
python Step5-Predict/make_predictions.py vidoes -- --no-coast --score-threshold 0.4
```

Output for each video and version, under `predictions/<video>/<version>/`:

| File | Contents |
| --- | --- |
| `<video>_pred.csv` | `Frame,Visibility,X,Y,Score,Source` in original-frame pixels |
| `<video>_annotated.mp4` | Source video with the predicted ball marked |

The `Source` column says how each point was found: `global` and `local` are heatmap detections, `predicted` is the tracker's trajectory extrapolation. A GPU is recommended. On CPU the model runs at roughly 2 seconds per frame.
