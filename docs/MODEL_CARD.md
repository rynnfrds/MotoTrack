# Model card

## What this system is

A demonstration pipeline that estimates whether an ego motorcycle has lateral
space to pass, from a single forward-facing camera. It pairs a pretrained object
detector with explicit monocular geometry and a rule layer.

It is a learning project. It is not a rider-assistance system, not a safety
component, and must not be used to make or inform real riding decisions.

## Components

### Detector: `coco` (default)

- Checkpoint: `yolo26n.pt` from the official Ultralytics assets release.
- Architecture: YOLO26n, COCO-pretrained, 80 classes.
- Filtered downstream to road-user classes (person, bicycle, car, motorcycle,
  bus, train, truck).
- Size on disk: 5.5 MB.
- Source: `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt`

### Detector: `mixed`

- Checkpoint: `visaitech/vehicle-mixed-traffic-yolo26n` (`best.pt`).
- Architecture: YOLO26n fine-tuned on the Visaitech Mixed-Traffic Vehicle
  Detection dataset (v0.1).
- Classes: `pedestrian`, `2-wheeler`, `3-wheeler`, `4-wheeler`.
- Size on disk: 5.38 MB.
- Source: `https://huggingface.co/visaitech/vehicle-mixed-traffic-yolo26n`

Its published model card reports, on a 54-image validation split held out by
source video: **mAP50 0.719, recall 0.734** on original frames, and **mAP50
0.629** on the anonymised public frames. It is an early v0.1 baseline trained on
239 images: weak on pedestrians, untested at night. Those are the authors'
numbers, not ours, and they are not a claim about this footage.

### Depth model (present, not used by the default path)

`yolo26n-depth.pt` (13.0 MB) is downloaded by `fetch_models.py --all` for future
experiments. The shipped pipeline uses the pinhole estimate below instead.

## How the decision is made

1. Detect and track each frame (ByteTrack by default).
2. Estimate range per object with the pinhole similar-triangles relation:
   `distance_m = (real_height_m * focal_px) / box_height_px`, with
   `focal_px = (width_px / 2) / tan(hfov / 2)` and an assumed horizontal field
   of view of 78 degrees. Assumed heights per class live in `config.py`.
3. Keep objects whose **horizontal extent overlaps** the ego corridor at the
   object's ground-contact row, where the corridor is a trapezoid fixed in
   relative frame coordinates. The earlier version tested the box's bottom-centre
   point for containment. That works for a dashcam looking down a lane, but it
   discards side traffic in portrait ego-POV footage: a lorry running alongside a
   rider has its bottom-centre outside the narrow corridor, so the corridor was
   reported empty while the rider was squeezing through a 1.5 m slot. Overlap
   counts those lorries. A horizon check keeps gantries and bridge decks, which
   are above the road, out of the count.
4. At the nearest occupied depth band, subtract the blocked x-intervals from the
   corridor to get the free gaps, and take the widest.
5. Normalise: `gap_ratio = widest_free_gap_px / median_vehicle_width_px` **at the
   same band**. Normalising by vehicle width makes the number scale-invariant,
   so it survives zoom and perspective without calibration.
6. Classify against calibrated thresholds, then apply two overrides: a vehicle
   sitting on the corridor centre line caps the verdict at `TIGHT`, and a fast
   closing rate (TTC under ~1.5 s) drops the verdict one severity level.
7. Stabilise with a 2 s median filter and 0.5 s hysteresis.

### Why the thresholds are fitted, not chosen

The first values were guesses (1.6 / 1.2). `scripts/calibrate.py` sweeps 780
threshold pairs against the hand-labelled gold set and selects the pair maximising
agreement while never calling a frame `SAFE` that the human called `BLOCKED`. That
constraint is deliberate: a false `SAFE` invites a rider to commit to a manoeuvre
they cannot abort, while a false `BLOCKED` only costs time.

On the current 30-frame gold set the sweep reports a **plateau** rather than a
single winner: every `safe_ratio` from 1.0 to 1.8 with `tight_ratio` 0.4 scores the
same. The shipped pair stays at 1.8, the conservative end of that plateau, because
the data cannot distinguish the candidates inside it and a lower bar would call a
corridor clear on less evidence. `tests/test_verdict.py` asserts the shipped
numbers so they cannot silently revert to guesses.

## Team models and training data

- **Dashcam detector.** YOLO26n fine-tuned on 236 Motorcycle Dashcam v2 images using Roboflow's person and vehicle boxes. The training notebook is `scripts/colab_train_yolo_boxes.ipynb`.
- **Verdict Classifier.** A weighted linear classifier trained on grayscale intensities and image gradients from the team's SAFE, TIGHT, and BLOCKED labels. The training script groups augmentations by source frame. YOLO26n COCO provides display boxes in this mode and the classifier provides the verdict. Gap and range are not computed in this mode. Training is reproducible with `scripts/colab_train.ipynb`.
- Both experiments use images from one ride. See [evaluation results](METRICS.md#motorcycle-dashcam-experiments) for test sizes and limitations.

## Licence

The Ultralytics package and both checkpoints are **AGPL-3.0**. This project
inherits that obligation: if it is ever offered as a network service, the source
must be made available. Weights are kept in the Git-ignored `models/` directory. The fetch script downloads third-party weights. Team weights come from training or a copy of the corresponding experiment artifact.

## Intended use

Learning, portfolio demonstration, and a worked example of measuring a
monocular-geometry heuristic honestly: state the assumptions, fit the thresholds
to labelled data, and report accuracy against a human rather than claiming a
detector benchmark.