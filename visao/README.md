# `visao`: real-time person tracking and recognition

The vision module of the project (Gabriel Ribeiro). It detects and tracks people with [YOLOv8](https://github.com/ultralytics/ultralytics), detects faces inside each person box, recognises known faces with [DeepFace](https://github.com/serengil/deepface) (SFace) in a background thread, announces them with text-to-speech, and outputs a movement vector for a pan-tilt camera. Frames can come from a local webcam or over MQTT, and vectors can be published over MQTT.

## Install

From the repository root:

```bash
pip install -r requirements.txt
```

PyTorch picks the best backend automatically: Apple MPS (M-series), NVIDIA CUDA, otherwise CPU. DeepFace is optional; without it the tracker runs and prints that face recognition is disabled.

**Camera permission.** The webcam is opened at index `0`. On macOS, allow your terminal in *System Settings → Privacy & Security → Camera*. On Linux, add your user to the `video` group (`sudo usermod -aG video $USER`).

## Run

```bash
cd visao && python main.py
```

1. A `PersonTracker` is created with `conf_threshold=0.5` (detections are tracked from 0.25 and logged as *Accepted* from 0.5).
2. Each frame is tracked; the annotated view opens in a window called **Tracking View**.
3. Every detection is appended to `surveillance_data.csv`.
4. Press **`q`** in the window or **Ctrl+C** in the terminal to stop; resources are released either way.

Set `PRINT_VECTORS = True` in `main.py` to print the movement vector whenever its magnitude exceeds 0.05.

### Add a known face

```bash
cd visao && python enroll.py
```

Type a name, look at the camera and press **`s`** three times while turning your head (front, left, right); **`q`** quits early. A new photo is accepted only if it differs enough from the previous ones (squared-difference threshold in `enroll.py`). Crops are saved as `known_faces/<name>_<n>.jpg`, and the recogniser picks them up automatically. With `auto_enroll=True`, the tracker launches this script by itself when it sees an unknown face.

## Use `PersonTracker` in your own code

```python
import csv
import cv2
from person_tracker import PersonTracker   # run from visao/, or add it to sys.path

tracker = PersonTracker(conf_threshold=0.5)

with open("my_log.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Timestamp", "ID", "Confidence", "Status"])
    for vector, frame, boxes in tracker.run():
        if vector is not None:
            magnitude, angle = vector          # send these to the actuator
        if boxes is not None:
            tracker.log_detections(writer, boxes)
        cv2.imshow("My View", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
```

`run()` is a generator; leaving the loop (or an exception) calls `cleanup()` automatically.

### Constructor parameters

| Parameter | Default | Description |
|---|---|---|
| `model_path` | `"yolov8n.pt"` | Person detector weights. Relative paths are resolved next to `person_tracker.py`. |
| `face_model_path` | `"yolov8n-face.pt"` | Face detector weights. |
| `conf_threshold` | `0.3` | Detection confidence; also the default `accept_threshold`. |
| `accept_threshold` | `None` | Confidence from which a detection is logged as *Accepted*. Tracking itself uses `accept_threshold / 2`, so borderline detections appear in the log as *Rejected* instead of disappearing. |
| `face_queue_size` | `10` | Capacity of the LIFO stack of face crops waiting for recognition (newest first). |
| `face_detect_interval` | `5` | Run the face detector once every N frames; cached boxes are redrawn in between. |
| `input_source` | `"camera"` | `"camera"` (webcam 0) or `"mqtt"` (JPEG frames on topic `Camera`). |
| `use_mqtt_out` | `False` | Publish the vector as JSON on topic `Movement`. |
| `mqtt_broker` | `"localhost"` | Broker host (port 1883). |
| `auto_enroll` | `False` | Launch `enroll.py` automatically for unknown faces. |

### Outputs

**Movement vector**: `None` when nobody is visible, otherwise `[magnitude, angle]`:

| Field | Range | Meaning |
|---|---|---|
| `magnitude` | 0 – 1 | Distance from the frame centre to the aim point, divided by the half-diagonal (0 = centred, 1 = corner). |
| `angle` | −180° – 180° | Direction from the centre: 0° = right, 90° = down, −90° = up, ±180° = left. |

The aim point is 30 % of the box height below its top edge (head/chest). The tracker follows one **target track ID** and keeps it while it is visible; when it disappears it switches to the most confident person. Over MQTT the vector is sent as `{"magnitude": 0.376, "angle": 3.81}`.

**Annotated frame**: BGR image with person boxes and IDs, red face boxes, recognised names, the vector line and its values.

**Boxes**: the Ultralytics [`Boxes`](https://docs.ultralytics.com/reference/engine/results/#ultralytics.engine.results.Boxes) object (`.xywh`, `.conf`, `.id`), or `None`.

**CSV log** (`log_detections`):

| Column | Example | Description |
|---|---|---|
| `Timestamp` | `2026-06-15T18:46:29.512` | Local time, ISO 8601 with milliseconds |
| `ID` | `3` | Track ID (`N/A` when the tracker has not assigned one yet) |
| `Confidence` | `0.87` | Detector confidence |
| `Status` | `Accepted` | `Accepted` if confidence ≥ `accept_threshold`, else `Rejected` |

### Methods

| Method | Description |
|---|---|
| `run()` | Generator of `(vector, frame, boxes)` until the source closes. |
| `log_detections(csv_writer, boxes)` | One CSV row per detected person. |
| `validate(data_config="data.yaml")` | YOLO validation; prints mAP50 and recall. Use a dataset whose class 0 is `person`: with a different class map, empty classes are averaged into mAP and the number comes out misleadingly low (see `experiments/validate_custom_dataset.py`). |
| `cleanup()` | Stops the recognition thread, releases the camera, disconnects MQTT and closes windows. |

## MQTT mode (simulation or remote camera)

Start a broker (for example [Mosquitto](https://mosquitto.org/download/)), then:

```python
tracker = PersonTracker(conf_threshold=0.5, input_source="mqtt", use_mqtt_out=True)
```

Frames are read from topic `Camera` (JPEG bytes; only the newest frame is kept) and vectors are published on `Movement`. This is how the Webots world in [`../simulation/`](../simulation/) and the physical pan-tilt unit connect to the same code.

## Future work (from the original roadmap)

- **Identity across views.** Key recognition on appearance (ReID or face embeddings) instead of the tracker ID, so a person who leaves the view and comes back keeps their identity.
- **Depth.** Align an Intel RealSense depth stream to reject flat spoofs (a photo has almost no depth variance across the face) and mask the background beyond a clipping distance.
- **Offline testing.** Record RealSense `.bag` files of hard scenarios (masks, photos, crowds) and replay them during development.
