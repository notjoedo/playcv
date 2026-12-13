# playcv: Volleyball digital twin learning plan

Goal: learn computer vision by turning volleyball video into a **digital twin** (a top-down,
moving map of players and ball) and running **analytics** on plays. Recorded video first,
live last.

> Notes marked **(guess)** are my best estimate, not something I checked.
> Tool versions move fast, so check the linked docs before you install anything.

---

## How the pieces fit

```
video frames
  -> detect players + ball (boxes per frame)
  -> track (give each player a stable ID across frames)
  -> homography (pixel coords -> court coords in metres)   <- this is the digital twin
  -> events (serve / pass / set / attack / block / point)
  -> analytics (heatmaps, rally length, attack zones)
  -> live (same pipeline, on a camera stream)
```

Coming from web dev: think of each stage as a pure function that reads JSON-ish data
from the previous stage and writes its own. Save every stage's output to disk
(e.g. one `.parquet` or `.jsonl` per video) so you can rerun one stage without redoing the rest.

---

## Tools (the short list)

| Need | Tool | Why |
|---|---|---|
| Language | Python 3.11+ with `uv` or `venv` | Nearly all CV tooling is Python |
| Video I/O, drawing | **OpenCV** (`opencv-python`) | Read frames, draw boxes, homography (`cv2.findHomography`) |
| Detection | **Ultralytics YOLO** (YOLO11 or the newer YOLO26) | Pretrained "person" + "sports ball" classes, one-line training ([YOLO11 vs YOLO26](https://docs.ultralytics.com/compare/yolo11-vs-yolo26)) |
| Tracking | **ByteTrack** (built into Ultralytics `model.track(...)`, also in `supervision`) | Stable player IDs |
| Glue / visuals | **Roboflow `supervision`** | Annotators, zones, line counters, heatmaps |
| Labeling your own frames | Roboflow (web) or CVAT | Draw boxes / court corners |
| Notebooks | Jupyter or VS Code notebooks | See frames as you go |
| Twin viewer | A small web page (Canvas/SVG or three.js) | Your home turf: replay the twin from JSON |

Hardware: a Mac with Apple Silicon can run YOLO inference via the `mps` device; training
bigger models is easier on free Colab/Kaggle GPUs **(guess: fine for nano/small models
locally, slow for anything larger)**.

---

## Datasets and footage

**Raw video to practise on**
- Your own phone video from the stands, ideally from **behind the end line, elevated**, with
  all four court corners visible. A fixed camera makes homography much easier.
- Full-match uploads from FIVB / NCAA / club channels on YouTube (fine for personal learning;
  check terms before sharing anything derived).

**Labeled datasets**
- **Volleyball dataset (Ibrahim et al., CVPR 2016)**: 55 videos, 4,830 annotated frames,
  player boxes plus individual actions (spiking, setting, digging, blocking...) and team
  activities (left/right spike, set, pass, win point). The classic for play recognition.
  [github.com/mostafa-saad/deep-activity-rec](https://github.com/mostafa-saad/deep-activity-rec)
- **VolleyVision**: volleyball ball detection, player detection and action datasets plus
  trained models, published on Roboflow.
  [github.com/shukkkur/VolleyVision](https://www.github.com/shukkkur/VolleyVision)
- **Roboflow Universe volleyball sets**: many community datasets, e.g.
  [ball tracking](https://universe.roboflow.com/anaslab21/volleyball_track_ball/dataset/),
  [court detection](https://universe.roboflow.com/protom/volleyball-court-detection-tpvsi),
  [activity](https://universe.roboflow.com/shukur-sabzaliev-zc3en/volleyball-activity-dataset/dataset/3).
  Quality varies; check a few images before training.
- **Volleyball backcourt view dataset** (IEEE DataPort), camera angle similar to a phone
  behind the end line. [link](https://ieee-dataport.org/documents/volleyball-backcourt-view-dataset)

**Reading for the hard part (ball)**
- TrackNet: heatmap-based tracking of tiny fast balls, using several frames at once.
  [arXiv 1907.03698](https://arxiv.org/pdf/1907.03698)
- "Widely Applicable Strong Baseline for Sports Ball Detection and Tracking".
  [arXiv 2311.05237](https://arxiv.org/pdf/2311.05237)

---

## Milestones

Each milestone ends with something you can **see**. Rough time is for evenings/weekends **(guess)**.

### M0. Setup and first boxes (1 weekend)
- Python env, `ultralytics`, `opencv-python`, `supervision`.
- Download one 1-2 minute rally clip.
- Run a pretrained YOLO on it and write an annotated MP4.
- **Learn:** what a frame is (a NumPy array), boxes, confidence, classes, FPS.
- **Done when:** you have a video with boxes on players.

### M1. Tracking players (1 week)
- Switch to `model.track(..., tracker="bytetrack.yaml")`.
- Save per-frame rows: `frame, track_id, x1, y1, x2, y2, conf` to a file.
- Notice ID switches when players cross; filter out spectators/refs (e.g. keep only boxes
  inside the court polygon, which comes in M3).
- **Learn:** detection vs tracking, IoU, Kalman filter intuition, ID switches.
- **Done when:** players keep the same ID through most of a rally.

### M2. The ball (2-3 weeks, the hardest part)
- Try the pretrained "sports ball" class first and watch it fail on blur and small size.
- Fine-tune YOLO on a volleyball ball dataset (VolleyVision / Roboflow) at a higher
  input size (e.g. `imgsz=1280`).
- Smooth the trajectory: fill gaps by interpolation, drop outliers that jump too far.
- Stretch: read TrackNet and try a multi-frame model.
- **Learn:** training/val split, mAP, small-object problems, motion blur, augmentation.
- **Done when:** you can draw the ball's trail over a rally with only short gaps.

### M3. Court homography, the digital twin (1-2 weeks)
- Volleyball court is 18 m x 9 m. Click the 4 corners (plus net/attack-line points if
  visible) once per fixed-camera video, then `cv2.findHomography`.
- Project each player's **feet point** (bottom-centre of the box) to court metres.
- Render a top-down court with dots per track ID, side by side with the video.
- Later: auto-detect court keypoints with a keypoint model (Roboflow court dataset) so a
  moving camera works.
- Ball caveat: the ball is in the air, so a 2D homography gives the point *under* it only
  at contact with the floor. For the twin, show the ball's image position or its landing
  spot; true 3D needs two cameras **(stretch goal)**.
- **Learn:** coordinate systems, projective geometry, why feet and not box centres.
- **Done when:** a 2D court animation mirrors the rally.

### M4. Play recognition (2-4 weeks)
- Start rule-based: a "touch" is when the ball's path changes direction near a player.
  Count touches per side: 1st = pass/dig, 2nd = set, 3rd = attack. Ball crossing the
  net line switches sides. Serve = first touch after a pause, from behind the end line.
- Then learn-based: train an action classifier on the Ibrahim Volleyball dataset
  (player crops -> action), or a small sequence model on your tracked positions.
- **Learn:** temporal reasoning, labeling events, precision/recall on events.
- **Done when:** a timeline of events per rally that mostly matches what you see.

### M5. Analytics (ongoing, the fun part)
- Rally length (seconds, touches), side-out %.
- Player heatmaps on the court (`supervision` has a heatmap annotator).
- Attack zones and serve landing spots.
- Player distance covered (sum of court-metre steps; smooth first).
- Build a small web dashboard that loads the JSON and replays the twin.
- **Done when:** you can answer one real question about a match, like "where did team A
  serve most?".

### M6. Live (when the rest is solid)
- Same pipeline on a webcam/RTSP stream; target ~25-30 FPS.
- Use the smallest model that works, export to Core ML / ONNX / TensorRT, skip frames
  for heavy stages, run analytics on a lag.
- Stream twin state over WebSocket to your web viewer.
- **Learn:** latency budgets, model export, batching.

---

## First hands-on step (about an hour)

1. Make a Python environment in this repo and install `ultralytics`, `opencv-python`,
   `supervision`.
2. Put a short rally clip at `data/raw/rally1.mp4` (add `data/` to `.gitignore`; video
   doesn't belong in git).
3. Run pretrained detection and save an annotated video:

   ```python
   from ultralytics import YOLO
   model = YOLO("yolo11n.pt")  # or a YOLO26 nano model; check the docs for the current name
   model.predict("data/raw/rally1.mp4", save=True, classes=[0, 32])  # 0=person, 32=sports ball (COCO)
   ```
4. Watch the output (Ultralytics saves it under `runs/`). Write down what works and what
   doesn't: players found? refs and crowd too? ball missed when fast?

That list of failures becomes your to-do list for M1 and M2.