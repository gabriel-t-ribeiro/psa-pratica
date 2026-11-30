<p align="center">
  <img src="assets/hero_banner.svg" alt="AI-Powered Surveillance Camera: person AP50 0.763, 94 FPS tracking on Apple M5, 68 track IDs for 6 pedestrians, pan-tilt gain margin x12" width="100%">
</p>

<p align="center">
  <a href="https://gabriel-t-ribeiro.github.io/psa-pratica/"><img src="https://img.shields.io/badge/live%20demo-GitHub%20Pages-0072B2?style=flat-square" alt="Live demo"></a>
  <a href="presentation/PSA_final_presentation.pdf"><img src="https://img.shields.io/badge/slides-final%20presentation%20(PDF%2C%20PT)-E69F00?style=flat-square" alt="Final presentation slides"></a>
  <img src="https://img.shields.io/badge/python-3.12-009E73?style=flat-square" alt="Python 3.12">
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-56B4E9?style=flat-square" alt="YOLOv8 (Ultralytics)">
  <img src="https://img.shields.io/badge/tests-17%20passing-009E73?style=flat-square" alt="17 unit tests passing">
</p>

# AI-Powered Surveillance Camera

A camera system that **finds people, follows one of them with a pan-tilt unit, recognises known faces and announces them out loud**. Built in the 2026 *Projeto em Sistemas de Automação* (Project in Automation Systems) course at the University of Aveiro by a team of three. The vision code never knows where frames come from or where commands go: MQTT decouples it from the webcam, from a Webots simulation and from the physical pan-tilt hardware.

This repository is the cleaned-up, verified version of that work. Every figure and number below is regenerated from the real models by one script ([`scripts/generate_figures.py`](scripts/generate_figures.py)) and checked by numerical sanity tests.

**▶ Interactive showcase:** <https://gabriel-t-ribeiro.github.io/psa-pratica/>. Drag a person through a virtual camera, close the pan-tilt loop yourself, and browse every chart in light or dark mode.

| Face recognition (webcam) | Simulation over MQTT (Webots) |
|:---:|:---:|
| <img src="assets/media/face_recognition.gif" alt="Webcam demo: person box, face detection, recognised name and movement vector" width="100%"> | <img src="assets/media/simulation_detection.gif" alt="Vision pipeline tracking simulated pedestrians received over MQTT" width="100%"> |
| **Physical pan-tilt tracking** | **BoT-SORT vs ByteTrack (generated)** |
| <img src="assets/media/pan_tilt_tracking.gif" alt="Pan-tilt rig following a person in the lab" width="100%"> | <img src="assets/media/tracker_comparison.gif" alt="Side-by-side trackers on the simulation clip, with unique-ID counters" width="100%"> |

## Team

| Member | Contribution | Where |
|---|---|---|
| **Gabriel Ribeiro** | Vision pipeline: YOLOv8 person tracking, face detection on person crops, DeepFace (SFace) recognition in a worker thread, LIFO face queue, auto-enrolment, text-to-speech, MQTT input/output, performance work | [`visao/`](visao/) |
| **Diana Baldaia** | Webots worlds with six scripted pedestrians and detection obstacles, recorded trajectories, simulated pan-tilt camera and MQTT image bridge | [`simulation/webots/`](simulation/webots/), branches `mqtt_communication`, `webots_tests` |
| **Rita Matias** | Physical pan-tilt unit: polar-vector decomposition, dead-zone, gains, travel limits, 1 Mbaud serial servo commands, MQTT receiver (code kept private) | videos and slides |

Project proposed by Prof. Miguel Riem Oliveira. The final presentation is in [`presentation/PSA_final_presentation.pdf`](presentation/PSA_final_presentation.pdf) (Portuguese; also on [Canva](https://canva.link/3v1ygimsk7le0wv)).

## Architecture

```mermaid
flowchart LR
    CAM["Webcam<br/>(OpenCV)"] --> TRK
    WB["Webots camera<br/>(Diana)"] -- "JPEG" --> B1(("MQTT<br/>Camera"))
    B1 --> TRK
    subgraph PT["PersonTracker · visao/person_tracker.py (Gabriel)"]
        TRK["YOLOv8n + BoT-SORT<br/>people + track IDs"] --> VEC["Aim point + sticky target<br/>vector (m, θ)"]
        TRK --> FACE["YOLOv8-face on person crops<br/>every N frames"]
        FACE --> LIFO["LIFO stack → SFace worker thread<br/>DeepFace · known_faces/"]
        LIFO --> TTS["Text-to-speech<br/>+ auto-enrol"]
        TRK --> LOG["Overlay + CSV log<br/>(main.py)"]
    end
    VEC -- "JSON" --> B2(("MQTT<br/>Movement"))
    B2 --> HW["Pan-tilt unit (Rita)<br/>serial 1 Mbaud"]
    B2 --> SIM["Webots pan/tilt motors<br/>K_SERVO = 0.05"]
```

## Method

**Movement vector.** For the followed person, the aim point $\mathbf{p}$ sits 30 % of the box height below its top edge (head/chest). With frame centre $\mathbf{c}$ and size $W \times H$:

$$m = \frac{\lVert \mathbf{p}-\mathbf{c}\rVert}{\tfrac{1}{2}\sqrt{W^2+H^2}} \in [0,1], \qquad \theta = \operatorname{atan2}(p_y-c_y,\; p_x-c_x),$$

published as `{"magnitude": m, "angle": θ}` (0° = right, 90° = down). The actuators split it into $dx = m\cos\theta$ (pan) and $dy = m\sin\theta$ (tilt). Both components share the same normaliser $R=\tfrac12\sqrt{W^2+H^2}$, so a pixel means the same error on both axes.

**Pinhole geometry.** The true bearing to the target is $\phi = \arctan(u/f)$ with $f = \frac{W/2}{\tan(\mathrm{HFOV}/2)}$. On the 640×480 Webots camera (HFOV 0.9 rad, $f = 662$ px) the small-angle reading $u/f$ over-estimates it by at most **1.89° (7.35 %)** at the image edge.

**Incremental pan-tilt law.** Both the Webots bridge and the hardware move the camera by a gain times the error on each processed frame. With $d$ frames of processing delay:

$$\psi_{k+1} = \operatorname{sat}\!\big(\psi_k + G\,e_{k-d}\big), \qquad e_k = \frac{f\tan(\phi-\psi_k)}{R}, \qquad K = G\,\frac{f}{R}.$$

Linearised, this is stable only if every root of $z^{d+1}-z^{d}+K=0$ lies inside the unit circle, which gives the closed form

$$K_\text{crit}(d) = 2\sin\!\frac{\pi}{4d+2}\qquad(K_\text{crit}=2,\;1,\;0.618,\;\dots\text{ for } d=0,1,2).$$

## Results

All numbers come from [`docs/data/simulation_results.json`](docs/data/simulation_results.json), regenerated by `python scripts/generate_figures.py` (Apple M5, Python 3.12, Ultralytics 8.4, PyTorch 2.15).

### Person detection (YOLOv8n, coco128, person class)

<img src="assets/fig_detection_validation.png" alt="Precision-recall curve with operating points, and precision/recall/F1 versus confidence" width="100%">

| Metric | Value |
|---|---|
| Images / images with people / labelled people | 128 / 61 / 254 |
| **AP50** (Ultralytics) | **0.763** |
| AP50, independent recomputation (greedy IoU ≥ 0.5, 101-point) | 0.772 (Δ 0.009, check passes at 0.02) |
| AP50-95 | 0.536 |

| Threshold used in the code | Confidence | Precision | Recall | F1 |
|---|---|---|---|---|
| Tracker gate (`accept/2`) | 0.25 | 0.840 | 0.661 | **0.740** |
| "Accepted" in the CSV log | 0.50 | 0.919 | 0.492 | 0.641 |
| Best F1 (for reference) | 0.18 | 0.757 | 0.724 | 0.740 |

### Tracking state over time (Webots loft, six pedestrians)

The tracker runs with exactly the settings of `PersonTracker.run()` on Diana's 44-second clip (1334 frames). The world file contains six pedestrians.

<img src="assets/fig_tracking_dashboard.png" alt="Detections per frame, track-ID lifetimes, movement vector and processing time over the simulation clip" width="100%">

| Quantity | Value |
|---|---|
| Unique track IDs / pedestrians | **68 / 6 (×11.3)** |
| Track lifetime, median / mean | 0.35 s / 2.68 s |
| Detections per frame, mean (conf ≥ 0.25 / ≥ 0.50) | 4.10 / 2.93 |
| Frames in which all six pedestrians are detected | 8.5 % |
| Processing time, median (MPS, 640 px) | 9.6 ms (104 FPS) |

### Vector geometry and the pan-tilt loop

<img src="assets/fig_vector_geometry.png" alt="Magnitude field over the image and pinhole linearisation error" width="100%">

<img src="assets/fig_pan_tilt_loop.png" alt="Pan step responses for four gains and the stability limit versus delay" width="100%">

| Quantity | Value |
|---|---|
| Loop gain per unit G, $f/R$ | 1.656 |
| Diana's Webots gain `K_SERVO = 0.05` → $K$ | **0.083** |
| Margin to the 1-frame-delay limit ($K_\text{crit}=1$) | **×12.1** |
| 2 % settling with $K = 0.083$ (no delay) | 45 frames (≈ 1.5 s at 30 FPS) |
| Fastest gain without overshoot for $d=1$ | $K = 0.25$ ($G \approx 0.15$ rad) |
| Local gain increase from $\tan$ at a 20° offset ($\sec^2$) | +13 % |

### Beyond the course: tracker choice, input size, latency

No new recordings were made: these runs reuse the existing footage.

<img src="assets/fig_tracker_comparison.png" alt="Unique track IDs and mean track lifetime for BoT-SORT and ByteTrack across four configurations" width="100%">

| Tracker | Gate | Input | Unique IDs | Mean life (s) | FPS (MPS) |
|---|---|---|---|---|---|
| BoT-SORT | 0.10 | 640 | 65 | 3.02 | 107 |
| BoT-SORT | 0.10 | 960 | 67 | 3.15 | 84 |
| BoT-SORT | 0.25 | 640 | 68 | 2.68 | 104 |
| BoT-SORT | 0.25 | 960 | 72 | 2.82 | 83 |
| ByteTrack | 0.10 | 640 | 67 | 2.93 | 134 |
| ByteTrack | 0.10 | 960 | 71 | 2.96 | 103 |
| ByteTrack | 0.25 | 640 | 69 | 2.64 | 133 |
| ByteTrack | 0.25 | 960 | 73 | 2.77 | 103 |

<img src="assets/fig_latency_benchmark.png" alt="Person tracking latency by device, input size and precision; pipeline FPS versus face-detection interval" width="100%">

| Stage (median per frame) | CPU (M5) | GPU (MPS) |
|---|---|---|
| Person tracking, 320 px | 9.9 ms | 8.9 ms |
| Person tracking, 640 px | 24.4 ms | 10.6 ms |
| Person tracking, 640 px, fp16 | n/a | 10.6 ms |
| Face detector, per person crop | 27.1 ms | 10.2 ms (p90 103 ms) |
| Pipeline, 3 people, face every 5th frame | **24.6 FPS** | 59.9 FPS |

### Historical results (June 2026) and the metric bug

The original end-of-semester validation on the team's private `Human_Dataset_v2` reported **mAP@0.5 = 0.293**. The audit for this showcase found that the number averages the person class (0.585) with an empty **bicycle** class (0.000), a class-map mismatch between the dataset and the COCO-trained model. The correct single-class figure is **person AP50 = 0.585** on that harder dataset; the current script validates the person class only. The original plots are kept unmodified in [`docs/historical/`](docs/historical/).

| Original PR curve | Stale cached face box |
|:---:|:---:|
| <img src="docs/historical/BoxPR_curve.png" alt="Original June PR curve: person 0.585, bicycle 0.000, all classes 0.293" width="100%"> | <img src="docs/historical/stale_face_box.jpg" alt="Webcam frame where a red face box sits on the empty wall next to the person" width="100%"> |

## Engineering conclusions

1. **The detector is adequate; the logging threshold is not.** At the tracker's 0.25 gate, F1 (0.740) matches the optimum. The 0.50 "Accepted" threshold keeps precision at 0.92 but recall falls to 0.49, so about half of the real people are logged as "Rejected".
2. **Identity, not detection speed, is the weak link.** 68 track IDs for 6 pedestrians, with a median life of 0.35 s. Names and voice announcements are keyed by track ID, so each fragment re-triggers recognition (and possibly a new announcement), and the followed target switched 26 times in 44 s even with the new sticky selection.
3. **It is structural, not a tuning problem.** Swapping trackers, lowering the gate or enlarging the input keeps the count between 65 and 73. The fragments come from detection gaps (occlusion by stairs, glass, a mirror, a carried box; small distant figures). The next step is appearance re-identification (BoT-SORT with ReID, or face embeddings as the identity key) rather than more threshold tuning.
4. **Real time holds on a GPU, but face detection dominates on a CPU.** Person tracking takes 10.6 ms on the M5 GPU vs 24.4 ms on its CPU; fp16 brings no gain on MPS. On CPU with three people and N = 5 the pipeline falls to 24.6 FPS, below a 30 FPS camera. The face cadence parameter is the main CPU knob.
5. **The simulated pan-tilt loop is safe but slow.** Diana's gain sits 12× below the stability limit and needs about 1.5 s to settle. Roughly 3× faster is possible without overshoot ($K = 0.25$). Above $K_\text{crit}$ the camera overshoots, loses the person and the loop freezes, which the interactive explorer reproduces.
6. **Caching has a visible cost.** Re-detecting faces every 5th frame leaves stale boxes on moving people (diagnostic frame above).

**Limitations.** coco128 is small (61 images with people), so AP50 carries several points of sampling uncertainty. The simulation ground truth is a count of pedestrians in the world, not per-frame boxes. The tracking clip is Diana's third-person overview, not the pan-tilt feed. Latency was measured on one machine. The control model covers the pan axis only, without motor dynamics; Rita's hardware code is private, so only Diana's Webots gain is taken from code. Face-recognition accuracy was not benchmarked because there is no consented, labelled face set to publish.

## Bugs fixed during the audit

The public API (`PersonTracker(...)`, `run()`, `log_detections()`, `validate()`, `cleanup()`) is unchanged; new behaviour is opt-in or a bug fix. [`tests/test_geometry.py`](tests/test_geometry.py) covers the vector geometry and target selection.

| Issue | Effect before | Fix |
|---|---|---|
| `cleanup()` with DeepFace missing | Crashed with `AttributeError` (reproduced on the original code) | Guard the optional thread; also stop and disconnect MQTT |
| Bare `except:` around the MQTT frame queue | Ctrl+C swallowed in MQTT mode | Catch `queue.Empty` only |
| Target = `boxes[0]` | Camera could jump between people every frame | Sticky target by track ID; most confident on loss |
| `subprocess.run(["…", "enroll.py"])` | Auto-enrol only worked when started from `visao/` | Path resolved next to the module |
| FPS print | Ignored display and logging time | Full-loop EMA plus processing time |
| Face cadence `> 3` | Implicit every-5th-frame rule | `face_detect_interval=5` constructor parameter |
| DeepFace cache deletion | Deleted a file name that DeepFace ≥ 0.0.9x no longer writes | Glob for current and legacy cache names |
| CSV timestamp | 1-second resolution, no date | ISO 8601 with milliseconds |
| Webots controllers | Hard-coded `C:/Users/diana/…` trajectory paths | Paths relative to each controller |

## Repository structure

```
psa-pratica/
├── visao/                      # vision pipeline (run main.py)
│   ├── main.py                 # entry point: tracking view + CSV log
│   ├── person_tracker.py       # PersonTracker class
│   ├── enroll.py               # add a person to known_faces/
│   ├── data.yaml               # example YOLO dataset config
│   ├── yolov8n.pt              # COCO person detector
│   └── yolov8n-face.pt         # face detector
├── simulation/webots/          # Diana's Webots world, pedestrians and MQTT bridge
├── scripts/generate_figures.py # reproduces every figure, number and generated video
├── tests/test_geometry.py      # unit tests (pytest)
├── experiments/                # one-off utilities (custom-dataset validation, TTS voices)
├── assets/                     # README figures, hero banner, GIFs
├── docs/                       # GitHub Pages site (index.html, data/, media/, historical/)
├── presentation/               # final presentation (PDF, Portuguese)
└── requirements.txt
```

## Quick start

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
cd visao && python main.py
```

Press `q` in the video window (or Ctrl+C) to stop. On macOS, allow camera access for your terminal in System Settings → Privacy & Security → Camera. See [`visao/README.md`](visao/README.md) for the API, MQTT mode and face enrolment, and [`simulation/README.md`](simulation/README.md) to run the Webots world.

**Reproduce every figure and number** (downloads the ~7 MB coco128 sample into `datasets/`, takes about 3 minutes on an Apple M5):

```bash
python scripts/generate_figures.py
```

```bash
python -m pytest tests
```

The script exits with an error if any numerical sanity check fails. `--reuse` re-plots from cached runs; `--media-src DIR` re-encodes the original team videos.

## GitHub Pages

The showcase is a single self-contained file, [`docs/index.html`](docs/index.html), with no build step. It reads `docs/data/simulation_results.js`, so it also works when opened directly from disk (`file://`). To publish a fork: **Settings → Pages → Deploy from a branch → `main` / `/docs`**. Add `?theme=light` or `?theme=dark` to the URL to force a theme.

## Acknowledgements

University of Aveiro, *Projeto em Sistemas de Automação* (2026). Detection and tracking by [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics); face model weights from the open YOLOv8-face project; recognition by [DeepFace](https://github.com/serengil/deepface) (SFace); simulation in [Webots](https://cyberbotics.com). Figures use the Okabe-Ito colour-blind-safe palette.
