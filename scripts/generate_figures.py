#!/usr/bin/env python3
"""Reproduce every figure, number and generated video in the showcase.

One script, run from the repository root::

    python scripts/generate_figures.py                 # everything
    python scripts/generate_figures.py --reuse         # re-plot from cached runs
    python scripts/generate_figures.py --media-src DIR # also re-encode the raw team videos

What it does (each step runs the real code/models, nothing is hand-typed):

1. **Detection validation** - downloads Ultralytics' public ``coco128`` sample
   (~7 MB, into ``datasets/``), validates ``visao/yolov8n.pt`` on the *person*
   class, and recomputes AP50 independently from raw predictions as a check.
2. **Latency benchmark** - times person tracking and the face detector on CPU
   and Apple MPS for several input sizes (and fp16 on MPS).
3. **Tracking dashboard** - runs the tracker exactly as ``PersonTracker.run()``
   configures it on Diana Baldaia's Webots clip (6 pedestrians in the world
   file) and records the full per-frame state: detections, track IDs, the
   movement vector sent to the pan-tilt unit, and processing time. It also
   compares the detector's confidence on the simulated pedestrians with its
   confidence on real people (coco128).
4. **Tracker comparison** (beyond the course) - BoT-SORT vs ByteTrack, two
   confidence gates, two input sizes; also renders a side-by-side video.
5. **Vector geometry and pan-tilt loop** - pinhole check of the movement
   vector and a discrete-time model of the incremental pan-tilt control law,
   with the stability limit checked three independent ways.

Outputs: ``assets/*.png``, ``assets/hero_banner.svg``, ``assets/media/*.gif``,
``docs/media/*.mp4``, ``docs/data/simulation_results.{json,js}``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import platform
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import ultralytics  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "visao"))
from person_tracker import PersonTracker  # noqa: E402  (reuse the real geometry code)

ASSETS = ROOT / "assets"
GIFS = ASSETS / "media"
DOCS = ROOT / "docs"
DOCS_DATA = DOCS / "data"
DOCS_MEDIA = DOCS / "media"
CACHE = ROOT / "runs" / "showcase_cache"
DATASETS = ROOT / "datasets"
PERSON_MODEL = ROOT / "visao" / "yolov8n.pt"
FACE_MODEL = ROOT / "visao" / "yolov8n-face.pt"

COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
SIM_CLIP = DOCS_MEDIA / "diana_simulation_loft.mp4"
FACE_CLIP = DOCS_MEDIA / "gabriel_face_recognition.mp4"

# --- Settings that mirror visao/main.py + PersonTracker -----------------------
MAIN_CONF = 0.5                      # main.py: PersonTracker(conf_threshold=0.5)
ACCEPT_CONF = MAIN_CONF              # accept_threshold defaults to conf_threshold
TRACK_CONF = ACCEPT_CONF / 2.0       # PersonTracker.track_conf
FACE_INTERVAL = 5                    # PersonTracker(face_detect_interval=5)
GT_PEDESTRIANS = 6                   # Pedestrian nodes in simulation/webots/worlds/SimulationWorld.wbt

# --- Webots camera + Diana's simulated pan-tilt bridge -------------------------
# simulation/webots/worlds/SimulationWorld.wbt: Camera { fieldOfView 0.9 width 640 height 480 }
# simulation/webots/controllers/send_images/send_images.py: K_SERVO = 0.05 (rad per unit error)
CAM_W, CAM_H, CAM_HFOV = 640, 480, 0.9
G_DIANA = 0.05
PAN_LIMIT = 1.5

# Okabe-Ito colour-blind-safe palette
OI = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}
OI_CYCLE = [OI["blue"], OI["orange"], OI["green"], OI["vermillion"], OI["purple"], OI["sky"], OI["yellow"], OI["black"]]

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.labelsize": 9.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.6, "axes.prop_cycle": matplotlib.cycler(color=OI_CYCLE),
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
})

SANITY: list[dict] = []


def check(name: str, value: float, expected: float, tol: float, unit: str = "") -> None:
    ok = bool(abs(value - expected) <= tol)
    SANITY.append({"name": name, "value": round(float(value), 6), "expected": round(float(expected), 6),
                   "tolerance": tol, "unit": unit, "pass": ok})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value:.6g} vs {expected:.6g} (tol {tol}) {unit}")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def best_device() -> str:
    return PersonTracker._get_device()


def cached(name: str, fn, reuse: bool):
    path = CACHE / f"{name}.json"
    if reuse and path.exists():
        log(f"reusing cached {name}")
        return json.loads(path.read_text())
    out = fn()
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def savefig(fig, name: str) -> str:
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log(f"wrote {path.relative_to(ROOT)}")
    return f"assets/{name}"


def run_ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


# =============================================================================
# 0. Media: re-encode the raw team videos (optional, needs the original files)
# =============================================================================
# (source file, output name, credit, caption, GIF segment (start, dur, crop) or None)
MEDIA = [
    ("gabi_ai_detection_with_face_kf.mp4", "gabriel_face_recognition", "Gabriel Ribeiro",
     "Live webcam run: person tracking, face detection and SFace recognition label, movement vector to the aim point.",
     (0.5, 6.0, None, "face_recognition")),
    ("gabi_ai_detection_with_rita_k1.mp4", "gabriel_detection_demo", "Gabriel Ribeiro",
     "Person tracking with a persistent track ID and the movement vector on a second subject.", None),
    ("diana_simulation_keynote1.mp4", "diana_simulation_apartment", "Diana Baldaia",
     "First Webots world (apartment): pedestrians walking between rooms.", None),
    ("diana_simulation_view_keynote2.mp4", "diana_simulation_loft", "Diana Baldaia",
     "Second Webots world (loft): six pedestrians with stairs, a glass partition, a mirror and a carried box as detection obstacles.", None),
    ("diana_simulation_with_detection_keynote2.mp4", "diana_simulation_with_detection", "Diana Baldaia",
     "The vision pipeline receiving the simulated camera over MQTT and tracking pedestrians.",
     (5.0, 6.0, "crop=810:645:0:0", "simulation_detection")),
    ("rita_work_camera_moving1.mp4", "rita_pan_tilt_tracking_1", "Rita Matias",
     "Physical pan-tilt unit following a person from the movement vector.",
     (2.0, 6.0, None, "pan_tilt_tracking")),
    ("rita_work_camera_moving2.mp4", "rita_pan_tilt_tracking_2", "Rita Matias",
     "Waveshare pan-tilt rig with the webcam tracking a person in the lab.", None),
]


# The loft clip is also the input of the tracking analysis, so it is kept at a
# higher quality (lower CRF) to avoid compression artefacts on small pedestrians.
CRF = {"diana_simulation_loft": 20}


def encode_media(src: Path) -> None:
    DOCS_MEDIA.mkdir(parents=True, exist_ok=True)
    GIFS.mkdir(parents=True, exist_ok=True)
    for src_name, out, _credit, _cap, gif in MEDIA:
        inp = src / src_name
        if not inp.exists():
            raise FileNotFoundError(inp)
        log(f"encoding {src_name} -> docs/media/{out}.mp4")
        run_ffmpeg(["-i", str(inp), "-an", "-vf", "scale=960:-2:flags=lanczos,fps=30",
                    "-c:v", "libx264", "-preset", "slow", "-crf", str(CRF.get(out, 30)), "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(DOCS_MEDIA / f"{out}.mp4")])
        run_ffmpeg(["-ss", "1", "-i", str(DOCS_MEDIA / f"{out}.mp4"), "-frames:v", "1",
                    "-q:v", "4", str(DOCS_MEDIA / f"{out}.jpg")])
        if gif:
            start, dur, crop, gif_name = gif
            make_gif(inp, GIFS / f"{gif_name}.gif", start, dur, crop)


def make_gif(inp: Path, out: Path, start: float, dur: float, crop: str | None, width: int = 480) -> None:
    chain = (f"{crop}," if crop else "") + f"fps=8,scale={width}:-2:flags=lanczos"
    run_ffmpeg(["-ss", str(start), "-t", str(dur), "-i", str(inp), "-vf",
                f"{chain},split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
                f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", str(out)])
    log(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.2f} MB)")


# =============================================================================
# 1. Detection validation on coco128 (person class)
# =============================================================================
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


def ensure_coco128() -> Path:
    root = DATASETS / "coco128"
    if not (root / "images" / "train2017").exists():
        DATASETS.mkdir(parents=True, exist_ok=True)
        zpath = DATASETS / "coco128.zip"
        log(f"downloading coco128 from {COCO128_URL}")
        req = urllib.request.Request(COCO128_URL, headers={"User-Agent": "psa-showcase-figures"})
        try:  # python.org builds on macOS ship without a CA bundle; certifi provides one
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        with urllib.request.urlopen(req, timeout=120, context=ctx) as r, open(zpath, "wb") as f:
            shutil.copyfileobj(r, f)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(DATASETS)
        zpath.unlink()
    yaml_path = DATASETS / "coco128_local.yaml"
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(COCO_NAMES))
    yaml_path.write_text(f"path: {root}\ntrain: images/train2017\nval: images/train2017\nnames:\n{names}\n")
    return yaml_path


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO-style 101-point interpolated AP over the precision envelope."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def compute_validation() -> dict:
    yaml_path = ensure_coco128()
    img_dir = DATASETS / "coco128" / "images" / "train2017"
    lbl_dir = DATASETS / "coco128" / "labels" / "train2017"
    device = "cpu"  # deterministic accuracy numbers; latency is benchmarked separately
    model = YOLO(str(PERSON_MODEL))

    log("ultralytics val on coco128 (person class)")
    metrics = model.val(data=str(yaml_path), imgsz=640, batch=16, conf=0.001, iou=0.7, device=device,
                        classes=[0], plots=False, verbose=False, project=str(CACHE / "val"), name="coco128",
                        exist_ok=True)
    idx = list(metrics.box.ap_class_index).index(0)
    p_u, r_u, ap50_u, ap5095_u = metrics.box.class_result(idx)

    log("independent AP50 from raw predictions")
    images = sorted(img_dir.glob("*.jpg"))
    dets, n_gt, n_img_with_person = [], 0, 0
    for img_path in images:
        im = cv2.imread(str(img_path))
        h, w = im.shape[:2]
        gt = np.zeros((0, 4))
        lbl = lbl_dir / f"{img_path.stem}.txt"
        if lbl.exists() and lbl.stat().st_size:
            arr = np.loadtxt(lbl, ndmin=2)
            arr = arr[arr[:, 0] == 0]
            if len(arr):
                cx, cy, bw, bh = arr[:, 1] * w, arr[:, 2] * h, arr[:, 3] * w, arr[:, 4] * h
                gt = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        n_gt += len(gt)
        n_img_with_person += int(len(gt) > 0)
        res = model.predict(im, imgsz=640, conf=0.001, iou=0.7, classes=[0], max_det=300,
                            device=device, verbose=False)[0]
        pb = res.boxes.xyxy.cpu().numpy()
        pc = res.boxes.conf.cpu().numpy()
        order = np.argsort(-pc)
        pb, pc = pb[order], pc[order]
        matched = np.zeros(len(gt), bool)
        ious = box_iou(pb, gt) if len(gt) and len(pb) else np.zeros((len(pb), 0))
        for i in range(len(pb)):
            tp = 0
            if ious.shape[1]:
                cand = np.where(~matched & (ious[i] >= 0.5))[0]
                if len(cand):
                    j = cand[np.argmax(ious[i, cand])]
                    matched[j] = True
                    tp = 1
            dets.append((pc[i], tp))
    dets.sort(key=lambda d: -d[0])
    conf = np.array([d[0] for d in dets])
    tp = np.array([d[1] for d in dets], float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    ap50_ind = ap_101(recall, precision)
    check("AP50 person: independent recomputation vs Ultralytics", ap50_ind, float(ap50_u), 0.02)

    # Precision / recall / F1 as a function of the confidence threshold
    thr = np.linspace(0.0, 0.95, 96)
    P, R, F = [], [], []
    for t in thr:
        k = int(np.searchsorted(-conf, -t, side="right"))  # detections with conf >= t
        tpk = ctp[k - 1] if k else 0.0
        p = tpk / k if k else 1.0
        r = tpk / max(n_gt, 1)
        P.append(p), R.append(r), F.append(2 * p * r / (p + r + 1e-9))
    F = np.array(F)
    best = int(np.argmax(F))

    def op(name, t):
        k = int(np.searchsorted(-conf, -t, side="right"))
        tpk = ctp[k - 1] if k else 0.0
        p, r = (tpk / k if k else 1.0), tpk / n_gt
        return {"name": name, "conf": t, "precision": round(float(p), 4), "recall": round(float(r), 4),
                "f1": round(float(2 * p * r / (p + r + 1e-9)), 4)}

    # Down-sample the PR curve for the web page
    sel = np.unique(np.linspace(0, len(recall) - 1, 240).astype(int))
    env = np.flip(np.maximum.accumulate(np.flip(precision)))
    return {
        "dataset": "coco128 (Ultralytics public sample of COCO train2017)",
        "n_images": len(images), "n_images_with_person": n_img_with_person, "n_person_labels": int(n_gt),
        "device": device, "imgsz": 640,
        "ap50_ultralytics": round(float(ap50_u), 4), "ap50_95_ultralytics": round(float(ap5095_u), 4),
        "ap50_independent": round(ap50_ind, 4),
        "precision_ultralytics": round(float(p_u), 4), "recall_ultralytics": round(float(r_u), 4),
        "pr": {"recall": [round(float(x), 4) for x in recall[sel]],
               "precision": [round(float(x), 4) for x in precision[sel]],
               "envelope": [round(float(x), 4) for x in env[sel]]},
        "conf_sweep": {"conf": [round(float(x), 3) for x in thr], "precision": [round(float(x), 4) for x in P],
                       "recall": [round(float(x), 4) for x in R], "f1": [round(float(x), 4) for x in F]},
        "operating_points": [op("track gate (conf/2)", TRACK_CONF), op("accept threshold", ACCEPT_CONF),
                             op("best F1", float(thr[best]))],
    }


def plot_validation(v: dict) -> str:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.0), constrained_layout=True)
    r, p, env = np.array(v["pr"]["recall"]), np.array(v["pr"]["precision"]), np.array(v["pr"]["envelope"])
    a.fill_between(r, 0, env, color=OI["sky"], alpha=0.25, step="post", label=f"area = AP50 {v['ap50_ultralytics']:.3f}")
    a.plot(r, p, color=OI["blue"], lw=1.6, label="precision (raw)")
    markers = {"track gate (conf/2)": ("o", OI["orange"]), "accept threshold": ("s", OI["vermillion"]),
               "best F1": ("D", OI["green"])}
    for o in v["operating_points"]:
        m, c = markers[o["name"]]
        a.plot(o["recall"], o["precision"], m, color=c, ms=7, mec="black", mew=0.6,
               label=f"{o['name']} @ {o['conf']:.2f}")
    a.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
          title=f"Person detection, YOLOv8n on coco128 ({v['n_person_labels']} people)")
    a.legend(loc="lower left", frameon=True)

    cs = v["conf_sweep"]
    b.plot(cs["conf"], cs["precision"], color=OI["blue"], lw=1.6, label="precision")
    b.plot(cs["conf"], cs["recall"], color=OI["orange"], lw=1.6, label="recall")
    b.plot(cs["conf"], cs["f1"], color=OI["green"], lw=2.2, label="F1")
    for o in v["operating_points"]:
        _, c = markers[o["name"]]
        b.axvline(o["conf"], color=c, ls="--", lw=1.1)
    b.text(TRACK_CONF + 0.01, 0.06, "track gate", color=OI["orange"], fontsize=8, rotation=90, va="bottom")
    b.text(ACCEPT_CONF + 0.01, 0.06, "accept", color=OI["vermillion"], fontsize=8, rotation=90, va="bottom")
    best = next(o for o in v["operating_points"] if o["name"] == "best F1")
    b.text(best["conf"] - 0.012, 0.06, "best F1", color=OI["green"], fontsize=8, rotation=90, va="bottom", ha="right")
    b.set(xlim=(0, 0.95), ylim=(0, 1.02), xlabel="Confidence threshold", ylabel="Score",
          title="Precision, recall and F1 vs confidence threshold")
    b.legend(loc="center right", bbox_to_anchor=(1.0, 0.66))
    return savefig(fig, "fig_detection_validation.png")


# =============================================================================
# 2. Latency benchmark
# =============================================================================
def read_frames(path: Path, n: int, step: int = 1, start: int = 0) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames, i = [], 0
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
        i += 1
    cap.release()
    return frames


def time_calls(fn, items, warmup: int = 8) -> list[float]:
    for it in items[:warmup]:
        fn(it)
    out = []
    for it in items:
        t0 = time.perf_counter()
        fn(it)
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def compute_latency(quick: bool) -> dict:
    n = 30 if quick else 90
    sim = read_frames(SIM_CLIP, n, start=120)
    # Person crops with faces, cut by the person model from the face-recognition clip
    face_frames = read_frames(FACE_CLIP, 40, step=8)
    pm = YOLO(str(PERSON_MODEL))
    crops = []
    for f in face_frames:
        b = pm.predict(f, conf=0.5, classes=[0], verbose=False, device="cpu")[0].boxes
        for x1, y1, x2, y2 in b.xyxy.cpu().numpy().astype(int):
            if x2 > x1 and y2 > y1:
                crops.append(f[y1:y2, x1:x2])
    crops = crops[:40]

    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + \
              (["cuda"] if torch.cuda.is_available() else [])
    rows = []
    for dev in devices:
        variants = [(s, False) for s in (320, 480, 640)]
        if dev != "cpu":
            variants += [(640, True), (320, True)]
        for imgsz, half in variants:
            log(f"latency: person track {dev} imgsz={imgsz} half={half}")
            model = YOLO(str(PERSON_MODEL))
            try:
                ms = time_calls(lambda f: model.track(f, persist=True, conf=TRACK_CONF, classes=[0], imgsz=imgsz,
                                                      half=half, device=dev, verbose=False), sim)
            except Exception as e:  # fp16 not supported on this backend
                log(f"  skipped: {e}")
                continue
            rows.append({"stage": "person_track", "device": dev, "imgsz": imgsz, "half": half,
                         "median_ms": round(float(np.median(ms)), 2), "p90_ms": round(float(np.percentile(ms, 90)), 2)})
        log(f"latency: face detector on person crops ({dev})")
        fm = YOLO(str(FACE_MODEL))
        ms = time_calls(lambda c: fm(c, conf=MAIN_CONF, device=dev, verbose=False), crops)
        rows.append({"stage": "face_detect_per_crop", "device": dev, "imgsz": 640, "half": False,
                     "median_ms": round(float(np.median(ms)), 2), "p90_ms": round(float(np.percentile(ms, 90)), 2)})

    def get(stage, dev, imgsz=640, half=False):
        for r in rows:
            if r["stage"] == stage and r["device"] == dev and r["imgsz"] == imgsz and r["half"] == half:
                return r["median_ms"]
        return None

    amort = []
    for dev in devices:
        t_track, t_face = get("person_track", dev), get("face_detect_per_crop", dev)
        for people in (1, 3):
            for interval in range(1, 11):
                t = t_track + people * t_face / interval
                amort.append({"device": dev, "people": people, "interval": interval,
                              "ms": round(t, 2), "fps": round(1000.0 / t, 1)})
    return {"rows": rows, "amortized": amort, "n_frames": len(sim), "n_crops": len(crops),
            "frame_size": list(sim[0].shape[1::-1]), "devices": devices}


def plot_latency(lat: dict) -> str:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.0), constrained_layout=True,
                               gridspec_kw={"width_ratios": [1.25, 1]})
    track = [r for r in lat["rows"] if r["stage"] == "person_track"]
    labels = [f"{r['device'].upper()}\n{r['imgsz']}{' fp16' if r['half'] else ''}" for r in track]
    x = np.arange(len(track))
    colors = [OI["orange"] if r["device"] == "cpu" else (OI["green"] if r["half"] else OI["blue"]) for r in track]
    a.bar(x, [r["median_ms"] for r in track], color=colors, edgecolor="black", linewidth=0.5)
    a.errorbar(x, [r["median_ms"] for r in track],
               yerr=[[0] * len(track), [r["p90_ms"] - r["median_ms"] for r in track]],
               fmt="none", ecolor="black", capsize=3, lw=0.8)
    for xi, r in zip(x, track):
        a.text(xi, r["p90_ms"] + 1.5, f"{1000 / r['median_ms']:.0f}\nFPS", ha="center", va="bottom", fontsize=7.5)
    a.axhline(1000 / 30, color=OI["vermillion"], ls="--", lw=1.2)
    a.text(-0.45, 1000 / 30 + 0.6, "30 FPS camera budget (33.3 ms)", color=OI["vermillion"],
           ha="left", va="bottom", fontsize=8)
    a.set_xticks(x, labels, fontsize=8)
    a.set_ylabel("Person tracking time per frame (ms)")
    a.set_ylim(0, max(1000 / 30, max(r["p90_ms"] for r in track)) * 1.32)
    a.set_title("Person tracking latency (median, whisker = p90)")
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=OI["orange"], label="CPU fp32"), Patch(color=OI["blue"], label="GPU fp32"),
                      Patch(color=OI["green"], label="GPU fp16")], loc="upper right", ncol=3)

    for dev, ls in zip(lat["devices"], ["-", "--", ":"]):
        for people, c in ((1, OI["blue"]), (3, OI["orange"])):
            pts = [r for r in lat["amortized"] if r["device"] == dev and r["people"] == people]
            b.plot([p["interval"] for p in pts], [p["fps"] for p in pts], ls=ls, color=c, marker="o", ms=3.5,
                   label=f"{dev.upper()}, {people} {'person' if people == 1 else 'people'}")
    b.axhline(30, color=OI["vermillion"], ls="--", lw=1.2)
    b.axvline(FACE_INTERVAL, color="grey", lw=1, ls=":")
    b.text(FACE_INTERVAL + 0.15, 2, "default N = 5", color="grey", fontsize=8,
           rotation=90, va="bottom")
    b.set(xlabel="Face-detector interval N (frames)", ylabel="Model-limited FPS",
          title="Pipeline FPS at 640 px vs face-detection interval")
    b.set_xticks(range(1, 11))
    b.set_ylim(0, None)
    b.legend(loc="lower right", fontsize=7.5, ncol=1)
    return savefig(fig, "fig_latency_benchmark.png")


# =============================================================================
# 3. Tracking dashboard (the pipeline's full state over time)
# =============================================================================
def run_tracker(clip: Path, tracker: str, conf: float, imgsz: int, device: str,
                max_frames: int | None = None, render: Path | None = None, label: str = "") -> dict:
    """Run ``model.track`` frame by frame with PersonTracker's settings."""
    model = YOLO(str(PERSON_MODEL))
    cap = cv2.VideoCapture(str(clip))
    fps_clip = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = None
    frames = {"n_det": [], "n_accept": [], "mag": [], "ang": [], "target": [], "ms": [], "ids": []}
    tracks: dict[int, dict] = {}
    target_id = None
    seen: set[int] = set()
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and k >= max_frames):
            break
        t0 = time.perf_counter()
        res = model.track(frame, persist=True, conf=conf, classes=[0], imgsz=imgsz, device=device,
                          tracker=f"{tracker}.yaml", verbose=False)[0]
        boxes = res.boxes
        ms = (time.perf_counter() - t0) * 1000.0
        ids = [int(i) for i in boxes.id] if boxes is not None and boxes.id is not None else []
        confs = [float(c) for c in boxes.conf] if boxes is not None else []
        vec, tid = None, None
        if boxes is not None and len(boxes):
            index, target_id = PersonTracker._pick_target(ids if ids else [None] * len(boxes), confs, target_id)
            vec = PersonTracker._get_movement_vector(frame, boxes, index)
            tid = target_id
        for i, c in zip(ids, confs):
            t = tracks.setdefault(i, {"id": i, "start": k, "end": k, "n": 0, "conf_sum": 0.0})
            t["end"], t["n"], t["conf_sum"] = k, t["n"] + 1, t["conf_sum"] + c
            seen.add(i)
        frames["n_det"].append(len(confs))
        frames["n_accept"].append(sum(c >= ACCEPT_CONF for c in confs))
        frames["mag"].append(None if vec is None else vec[0])
        frames["ang"].append(None if vec is None else vec[1])
        frames["target"].append(tid)
        frames["ms"].append(round(ms, 2))
        frames["ids"].append(ids)
        if render is not None:
            small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            sx, sy = 640 / frame.shape[1], 360 / frame.shape[0]
            if boxes is not None and len(boxes):
                for (x1, y1, x2, y2), i in zip(boxes.xyxy.cpu().numpy(), ids or [None] * len(boxes)):
                    col = OI_CYCLE[(i or 0) % len(OI_CYCLE)]
                    bgr = tuple(int(col[j:j + 2], 16) for j in (5, 3, 1))
                    p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
                    cv2.rectangle(small, p1, p2, bgr, 2)
                    cv2.putText(small, f"id {i}", (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.42, bgr, 1, cv2.LINE_AA)
            cv2.rectangle(small, (0, 0), (640, 30), (30, 23, 15), -1)
            cv2.putText(small, f"{label}   people tracked now: {len(ids)}   track IDs so far: {len(seen)}",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA)
            if writer is None:
                writer = cv2.VideoWriter(str(render), cv2.VideoWriter_fourcc(*"mp4v"), fps_clip, (640, 360))
            writer.write(small)
        k += 1
    cap.release()
    if writer is not None:
        writer.release()
    tr = sorted(tracks.values(), key=lambda t: t["start"])
    for t in tr:
        t["mean_conf"] = round(t.pop("conf_sum") / t["n"], 3)
    lengths = np.array([t["n"] for t in tr]) if tr else np.array([0])
    ms_arr = np.array(frames["ms"][5:]) if len(frames["ms"]) > 5 else np.array(frames["ms"])
    return {
        "tracker": tracker, "conf": conf, "imgsz": imgsz, "device": device, "clip_fps": fps_clip,
        "n_frames": k, "unique_ids": len(tr), "tracks": tr,
        "mean_track_len_frames": round(float(lengths.mean()), 1),
        "median_track_len_frames": float(np.median(lengths)),
        "mean_detections_per_frame": round(float(np.mean(frames["n_det"])), 3),
        "median_ms": round(float(np.median(ms_arr)), 2), "fps": round(1000.0 / float(np.median(ms_arr)), 1),
        "frames": frames,
    }


def compute_tracking(quick: bool) -> dict:
    dev = best_device()
    log(f"tracking dashboard on {SIM_CLIP.name} ({dev})")
    out = run_tracker(SIM_CLIP, "botsort", TRACK_CONF, 640, dev, max_frames=200 if quick else None)
    out["gt_pedestrians"] = GT_PEDESTRIANS
    det = np.array(out["frames"]["n_det"])
    out["frames_over_gt"] = int((det > GT_PEDESTRIANS).sum())
    out["max_detections"] = int(det.max())
    # Sanity: the vector magnitude can never leave [0, 1] (it is normalised by the half-diagonal)
    mags = [m for m in out["frames"]["mag"] if m is not None]
    check("movement-vector magnitude stays within [0, 1] on every frame",
          float(max(mags) <= 1.0 and min(mags) >= 0.0), 1.0, 0.0)
    return out


def tracking_coverage(tr: dict) -> dict:
    """How continuously the tracker holds people, derived from the per-frame state.

    A person keeps their track ID while they stay visible; leaving the view or
    being hidden and coming back starts a new ID (no appearance re-identification).
    So the useful questions are: is there someone to follow in each frame, and how
    much of the tracked time belongs to long, stable IDs?
    """
    fps = tr["clip_fps"]
    span = np.array([(t["end"] - t["start"] + 1) / fps for t in tr["tracks"]])
    seen = np.array([t["n"] for t in tr["tracks"]], float)    # person-frames tracked under each ID
    target = [x for x in tr["frames"]["target"] if x is not None]
    return {
        "target_frames_pct": round(100.0 * len(target) / max(tr["n_frames"], 1), 1),
        "tracked_time_in_ids_over_2s_pct": round(100.0 * seen[span > 2].sum() / seen.sum(), 1),
        "tracked_time_in_ids_over_5s_pct": round(100.0 * seen[span > 5].sum() / seen.sum(), 1),
        "longest_id_s": round(float(span.max()), 1),
        "ids_over_5s": int((span > 5).sum()),
        "target_switches": int(sum(1 for a, b in zip(target, target[1:]) if a != b)),
    }


def compute_confidence() -> dict:
    """Detector confidence on real people (coco128) vs the simulated pedestrians.

    Webots' stock pedestrians are low-poly figures; YOLOv8n was trained on real
    photographs. Both sides use the tracker's gate (conf >= TRACK_CONF). On coco128
    only detections that match a labelled person (IoU >= 0.5) count; the simulation
    has no box labels, so every detection on the clip counts.
    """
    ensure_coco128()
    img_dir = DATASETS / "coco128" / "images" / "train2017"
    lbl_dir = DATASETS / "coco128" / "labels" / "train2017"
    model = YOLO(str(PERSON_MODEL))
    real = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl = lbl_dir / f"{img_path.stem}.txt"
        if not (lbl.exists() and lbl.stat().st_size):
            continue
        arr = np.loadtxt(lbl, ndmin=2)
        arr = arr[arr[:, 0] == 0]
        if not len(arr):
            continue
        im = cv2.imread(str(img_path))
        h, w = im.shape[:2]
        cx, cy, bw, bh = arr[:, 1] * w, arr[:, 2] * h, arr[:, 3] * w, arr[:, 4] * h
        gt = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        res = model.predict(im, imgsz=640, conf=TRACK_CONF, classes=[0], device="cpu", verbose=False)[0]
        pb, pc = res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
        order = np.argsort(-pc)
        pb, pc = pb[order], pc[order]
        if not len(pb):
            continue
        ious, matched = box_iou(pb, gt), np.zeros(len(gt), bool)
        for i in range(len(pb)):
            cand = np.where(~matched & (ious[i] >= 0.5))[0]
            if len(cand):
                matched[cand[np.argmax(ious[i, cand])]] = True
                real.append(float(pc[i]))
    dev = best_device()
    sim = []
    cap = cv2.VideoCapture(str(SIM_CLIP))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.predict(frame, imgsz=640, conf=TRACK_CONF, classes=[0], device=dev, verbose=False)[0]
        sim += [float(c) for c in res.boxes.conf.cpu().numpy()]
    cap.release()
    real_a, sim_a = np.array(real), np.array(sim)
    bins = np.round(np.arange(TRACK_CONF, 1.0001, 0.05), 2)

    def summary(a: np.ndarray) -> dict:
        hist, _ = np.histogram(a, bins=bins)
        return {"n": int(len(a)), "median": round(float(np.median(a)), 3), "mean": round(float(a.mean()), 3),
                "share_over_accept": round(float((a >= ACCEPT_CONF).mean()), 3),
                "hist_frac": [round(float(x), 4) for x in hist / max(len(a), 1)]}

    log(f"confidence: real median {np.median(real_a):.3f} (n={len(real_a)}), "
        f"simulation median {np.median(sim_a):.3f} (n={len(sim_a)})")
    return {"gate": TRACK_CONF, "bins": [float(b) for b in bins],
            "real_coco128": summary(real_a), "simulation": summary(sim_a)}


def plot_tracking(tr: dict) -> str:
    fr = tr["frames"]
    n = tr["n_frames"]
    t = np.arange(n) / tr["clip_fps"]
    fig, axs = plt.subplots(4, 1, figsize=(10.4, 9.2), sharex=True, constrained_layout=True,
                            gridspec_kw={"height_ratios": [1, 1.6, 1.1, 0.9]})
    a = axs[0]
    a.step(t, fr["n_det"], where="post", color=OI["blue"], lw=1.1, label=f"detections (conf ≥ {TRACK_CONF:.2f})")
    a.step(t, fr["n_accept"], where="post", color=OI["orange"], lw=1.1, label=f"accepted (conf ≥ {ACCEPT_CONF:.2f})")
    a.axhline(tr["gt_pedestrians"], color=OI["vermillion"], ls="--", lw=1.2, label="pedestrians in the world (6)")
    a.set_ylabel("People per frame")
    a.set_ylim(0, max(max(fr["n_det"]), tr["gt_pedestrians"]) + 1.5)
    a.legend(loc="upper right", ncol=3)
    a.set_title(f"Tracking state over time - Webots loft clip, BoT-SORT, imgsz 640, {tr['device'].upper()}")

    b = axs[1]
    tracks = tr["tracks"]
    for row, trk in enumerate(tracks):
        b.plot([trk["start"] / tr["clip_fps"], trk["end"] / tr["clip_fps"]], [row, row],
               color=OI_CYCLE[trk["id"] % len(OI_CYCLE)], lw=2.4, solid_capstyle="butt")
    b.set_ylabel("Track (by first appearance)")
    b.set_ylim(-1, len(tracks))
    cov = tracking_coverage(tr)
    b.text(0.995, 0.04, f"{cov['tracked_time_in_ids_over_2s_pct']:.0f} % of tracked time in IDs lasting > 2 s · "
           f"longest {cov['longest_id_s']:.0f} s", transform=b.transAxes, ha="right", va="bottom", fontsize=9,
           bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=OI["green"]))
    b.set_title("Track-ID lifetimes: an ID lasts while the person is visible; re-entering the view starts a new one")

    c = axs[2]
    mag = np.array([np.nan if m is None else m for m in fr["mag"]])
    ang = np.array([np.nan if x is None else x for x in fr["ang"]])
    c.plot(t, mag, color=OI["green"], lw=1.2, label="magnitude m (0 = centred)")
    c.set_ylabel("m (normalised)")
    c.set_ylim(0, 1.05)
    c2 = c.twinx()
    c2.plot(t, ang, ".", color=OI["purple"], ms=1.6, label="angle θ (deg)")
    c2.set_ylabel("θ (deg)")
    c2.set_ylim(-190, 190)
    c2.set_yticks([-180, -90, 0, 90, 180])
    c2.grid(False)
    c2.spines["right"].set_visible(True)
    h1, l1 = c.get_legend_handles_labels()
    h2, l2 = c2.get_legend_handles_labels()
    c.legend(h1 + h2, l1 + l2, loc="upper left", ncol=1, markerscale=4, framealpha=1)
    c.set_title("Movement vector sent to the pan-tilt unit (sticky target)")

    d = axs[3]
    d.plot(t, fr["ms"], color=OI["sky"], lw=0.9, label="processing time")
    d.axhline(tr["median_ms"], color=OI["blue"], ls="-", lw=1, label=f"median {tr['median_ms']:.1f} ms ({tr['fps']:.0f} FPS)")
    d.axhline(1000 / 30, color=OI["vermillion"], ls="--", lw=1, label="30 FPS budget")
    d.set_ylabel("ms / frame")
    d.set_xlabel("Clip time (s)")
    d.set_ylim(0, max(1000 / 30, np.percentile(fr["ms"], 99)) * 1.25)
    d.legend(loc="upper right", ncol=3)
    return savefig(fig, "fig_tracking_dashboard.png")


# =============================================================================
# 4. Tracker comparison (beyond the course)
# =============================================================================
def compute_tracker_grid(quick: bool) -> dict:
    dev = best_device()
    rows, renders = [], {}
    tmp = CACHE / "render"
    tmp.mkdir(parents=True, exist_ok=True)
    for tracker in ("botsort", "bytetrack"):
        for conf in (0.1, TRACK_CONF):
            for imgsz in (640, 960):
                log(f"grid: {tracker} conf={conf} imgsz={imgsz}")
                render = None
                if conf == TRACK_CONF and imgsz == 640:
                    render = tmp / f"{tracker}.mp4"
                    renders[tracker] = str(render)
                r = run_tracker(SIM_CLIP, tracker, conf, imgsz, dev, max_frames=200 if quick else None,
                                render=render, label="BoT-SORT" if tracker == "botsort" else "ByteTrack")
                rows.append({k: r[k] for k in ("tracker", "conf", "imgsz", "unique_ids", "mean_track_len_frames",
                                               "median_track_len_frames", "mean_detections_per_frame",
                                               "median_ms", "fps", "n_frames", "clip_fps")})
                new_ids, seen = [], set()
                for ids in r["frames"]["ids"]:
                    new_ids.append(len(set(ids) - seen))
                    seen.update(ids)
                rows[-1]["new_ids_per_frame"] = new_ids if render is not None else None
                rows[-1]["n_det_per_frame"] = r["frames"]["n_det"] if render is not None else None
    return {"rows": rows, "renders": renders, "device": dev}


def render_comparison(grid: dict) -> dict:
    DOCS_MEDIA.mkdir(parents=True, exist_ok=True)
    out = DOCS_MEDIA / "tracker_comparison.mp4"
    a, b = grid["renders"]["botsort"], grid["renders"]["bytetrack"]
    run_ffmpeg(["-i", a, "-i", b, "-filter_complex", "[0:v][1:v]hstack=inputs=2,format=yuv420p",
                "-c:v", "libx264", "-preset", "slow", "-crf", "28", "-movflags", "+faststart", "-an", str(out)])
    run_ffmpeg(["-ss", "1", "-i", str(out), "-frames:v", "1", "-q:v", "4", str(DOCS_MEDIA / "tracker_comparison.jpg")])
    log(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.2f} MB)")
    # GIF: the busiest 6-s window (most people tracked at once by BoT-SORT)
    row = next(r for r in grid["rows"] if r["tracker"] == "botsort" and r.get("n_det_per_frame"))
    n_det = np.array(row["n_det_per_frame"], float)
    fps = row["clip_fps"]
    win = int(6 * fps)
    if len(n_det) > win:
        counts = np.convolve(n_det, np.ones(win), "valid")
        start = int(np.argmax(counts)) / fps
    else:
        start = 0.0
    make_gif(out, GIFS / "tracker_comparison.gif", start, 6.0, None, width=720)
    return {"video": "media/tracker_comparison.mp4", "gif": "assets/media/tracker_comparison.gif",
            "gif_start_s": round(start, 2)}


def plot_tracker_grid(grid: dict) -> str:
    rows = grid["rows"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.0), constrained_layout=True)
    configs = [(c, s) for c in (0.1, TRACK_CONF) for s in (640, 960)]
    x = np.arange(len(configs))
    wbar = 0.38
    for k, (tracker, col, name) in enumerate((("botsort", OI["blue"], "BoT-SORT"),
                                               ("bytetrack", OI["orange"], "ByteTrack"))):
        ys = [next(r for r in rows if r["tracker"] == tracker and r["conf"] == c and r["imgsz"] == s)
              for c, s in configs]
        a.bar(x + (k - 0.5) * wbar, [r["unique_ids"] for r in ys], wbar, color=col, edgecolor="black",
              linewidth=0.5, label=name)
        b.bar(x + (k - 0.5) * wbar, [r["mean_track_len_frames"] / r["clip_fps"] for r in ys], wbar, color=col,
              edgecolor="black", linewidth=0.5, label=name)
        for xi, r in zip(x + (k - 0.5) * wbar, ys):
            a.text(xi, r["unique_ids"] + 0.6, str(r["unique_ids"]), ha="center", va="bottom", fontsize=7.5)
            b.text(xi, r["mean_track_len_frames"] / r["clip_fps"] + 0.05, f"{r['fps']:.0f}\nFPS",
                   ha="center", va="bottom", fontsize=7)
    labels = [f"conf {c:g}\n{s} px" for c, s in configs]
    lo, hi = min(r["unique_ids"] for r in rows), max(r["unique_ids"] for r in rows)
    a.set_xticks(x, labels)
    a.set(ylabel="Unique track IDs over the 44-s clip", title=f"Track IDs: every setting lands at {lo}-{hi}")
    a.set_ylim(0, hi * 1.32)
    a.legend(loc="upper center", ncol=2)
    b.set_xticks(x, labels)
    b.set(ylabel="Mean track lifetime (s, higher is better)", title="Track persistence (labels: tracking FPS)")
    b.set_ylim(0, max(r["mean_track_len_frames"] / r["clip_fps"] for r in rows) * 1.38)
    b.legend(loc="upper center", ncol=2)
    return savefig(fig, "fig_tracker_comparison.png")


# =============================================================================
# 5. Vector geometry and the pan-tilt control loop
# =============================================================================
def cam_constants(w=CAM_W, h=CAM_H, hfov=CAM_HFOV):
    f = (w / 2) / math.tan(hfov / 2)       # focal length in pixels (pinhole)
    R = math.hypot(w / 2, h / 2)           # half-diagonal used to normalise the vector
    return f, R


def critical_gain_formula(d: int) -> float:
    """Smallest K > 0 that puts a root of z^(d+1) - z^d + K on the unit circle."""
    return 2.0 * math.sin(math.pi / (2 * (2 * d + 1)))


def critical_gain_roots(d: int) -> float:
    lo, hi = 1e-6, 2.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        coeffs = np.zeros(d + 2)
        coeffs[0], coeffs[1], coeffs[-1] = 1.0, -1.0, mid
        if d == 0:
            coeffs = np.array([1.0, mid - 1.0])
        stable = np.max(np.abs(np.roots(coeffs))) < 1.0
        lo, hi = (mid, hi) if stable else (lo, mid)
    return 0.5 * (lo + hi)


def critical_gain_sim(d: int, steps: int = 4000) -> float:
    """Bisection on the simulated linear loop e_{k+1} = e_k - K e_{k-d}."""
    def diverges(K):
        e = [1.0] * (d + 1)
        for _ in range(steps):
            e.append(e[-1] - K * e[-1 - d])
            if abs(e[-1]) > 1e6:          # stop before overflowing to inf / NaN
                return True
        return max(abs(v) for v in e[-200:]) > 0.999
    lo, hi = 1e-4, 2.5
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if diverges(mid) else (mid, hi)
    return 0.5 * (lo + hi)


def simulate_step(G: float, delay: int, target_deg: float = 20.0, n: int = 120, deadzone: float = 0.0):
    """Nonlinear pan loop: pinhole measurement, FOV loss, deadzone, saturation."""
    f, R = cam_constants()
    phi = math.radians(target_deg)
    psi = [0.0] * (delay + 1)
    for _ in range(n):
        seen = psi[-1 - delay]
        off = phi - seen
        e = f * math.tan(off) / R if abs(off) < CAM_HFOV / 2 else 0.0   # target lost outside the FOV
        if abs(e) < deadzone:
            e = 0.0
        psi.append(max(-PAN_LIMIT, min(PAN_LIMIT, psi[-1] + G * e)))
    return [round(math.degrees(p), 3) for p in psi[delay:]]


def compute_control() -> dict:
    f, R = cam_constants()
    K_per_G = f / R
    K_diana = G_DIANA * K_per_G
    stab = []
    for d in range(0, 7):
        kf, kr, ks = critical_gain_formula(d), critical_gain_roots(d), critical_gain_sim(d)
        stab.append({"delay": d, "K_formula": round(kf, 6), "K_roots": round(kr, 6), "K_sim": round(ks, 6),
                     "G_crit_rad": round(kf / K_per_G, 4)})
    check("critical loop gain, d=0 (analytic K=2)", stab[0]["K_roots"], 2.0, 1e-4)
    check("critical gain: closed form vs polynomial roots (max over d=0..6)",
          max(abs(s["K_formula"] - s["K_roots"]) for s in stab), 0.0, 1e-4)
    check("critical gain: closed form vs simulated loop (max over d=0..6)",
          max(abs(s["K_formula"] - s["K_sim"]) for s in stab), 0.0, 5e-3)
    # Linearisation error of the pinhole model at the image edge
    u = np.linspace(0, CAM_W / 2, 161)
    true_deg = np.degrees(np.arctan(u / f))
    lin_deg = np.degrees(u / f)
    check("pinhole: bearing of the image edge equals HFOV/2",
          float(true_deg[-1]), math.degrees(CAM_HFOV / 2), 1e-6, "deg")
    delay = 1
    gains = [("Diana's bridge, G = 0.05", G_DIANA)] + \
            [(lab, k / K_per_G) for lab, k in (("fastest monotone", 0.25), ("oscillatory", 0.6),
                                                ("past the limit", 1.1))]
    steps = [{"label": lab, "G": round(G, 4), "K": round(G * K_per_G, 4),
              "psi_deg": simulate_step(G, delay)} for lab, G in gains]
    settle = math.log(0.02) / math.log(1 - K_diana)
    # Local gain of the pinhole loop: d/dphi [f tan(phi) / R] = (f / R) sec^2(phi)
    sec2 = {f"{deg}": round(1 / math.cos(math.radians(deg)) ** 2, 4) for deg in (10, 20, 25.78)}
    return {
        "camera": {"width": CAM_W, "height": CAM_H, "hfov_rad": CAM_HFOV, "f_px": round(f, 2), "R_px": round(R, 2)},
        "K_per_G": round(K_per_G, 4), "G_diana": G_DIANA, "K_diana": round(K_diana, 4),
        "settling_frames_2pct_d0": round(settle, 1),
        "stability": stab, "step": {"delay": delay, "target_deg": 20.0, "series": steps},
        "pinhole": {"u_px": [round(float(x), 2) for x in u], "true_deg": [round(float(x), 4) for x in true_deg],
                    "linear_deg": [round(float(x), 4) for x in lin_deg],
                    "edge_error_deg": round(float(lin_deg[-1] - true_deg[-1]), 3),
                    "edge_error_pct": round(float((lin_deg[-1] - true_deg[-1]) / true_deg[-1] * 100), 2)},
        "margin_d1": round(stab[1]["K_formula"] / K_diana, 1),
        "sec2_gain_factor": sec2,
    }


def plot_geometry(ctrl: dict) -> str:
    W, H = CAM_W, CAM_H
    R = ctrl["camera"]["R_px"]
    xs, ys = np.meshgrid(np.linspace(0, W, 321), np.linspace(0, H, 241))
    mag = np.hypot(xs - W / 2, ys - H / 2) / R
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.9), constrained_layout=True,
                               gridspec_kw={"width_ratios": [1.15, 1]})
    cmap = LinearSegmentedColormap.from_list("oi", ["#ffffff", OI["sky"], OI["blue"], "#002b4d"])
    im = a.imshow(mag, extent=(0, W, H, 0), cmap=cmap, vmin=0, vmax=1)
    levels = [0.25, 0.5, 0.75]
    cs = a.contour(xs, ys, mag, levels=levels, colors="black", linewidths=0.6)
    # Contour labels at -157.5 deg, between the 180 deg and -135 deg compass rays
    lab_pos = [(W / 2 + lv * R * math.cos(math.radians(-157.5)), H / 2 + lv * R * math.sin(math.radians(-157.5)))
               for lv in levels]
    a.clabel(cs, fmt="m=%.2f", fontsize=7, manual=lab_pos, inline_spacing=3)
    for deg in range(-135, 181, 45):     # compass rays, image convention (90 deg = down)
        r = 0.5 * R
        dx, dy = r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))
        a.annotate("", xy=(W / 2 + dx, H / 2 + dy), xytext=(W / 2, H / 2),
                   arrowprops=dict(arrowstyle="-|>", color=OI["orange"], lw=1.4))
    a.plot(W / 2, H / 2, "+", color=OI["vermillion"], ms=12, mew=2)
    rr = 0.5 * R
    for deg, (tx, ty, ha) in {0: (W / 2 + rr - 4, H / 2 - 14, "left"), 90: (W / 2 + 10, H / 2 + rr + 4, "left"),
                              -90: (W / 2 + 10, H / 2 - rr + 10, "left"),
                              180: (W / 2 - rr + 4, H / 2 - 14, "right")}.items():
        a.text(tx, ty, f"θ = {deg}°", ha=ha, fontsize=8, color="black",
               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    a.set(xlim=(0, W), ylim=(H, 0), xlabel="u (px)", ylabel="v (px, image y points down)",
          title="Movement vector over the 640×480 Webots image")
    a.grid(False)
    cb = fig.colorbar(im, ax=a, shrink=0.9, pad=0.02)
    cb.set_label("magnitude m = ‖Δ‖ / half-diagonal")

    ph = ctrl["pinhole"]
    b.plot(ph["u_px"], ph["true_deg"], color=OI["blue"], lw=2, label="true bearing atan(u / f)")
    b.plot(ph["u_px"], ph["linear_deg"], color=OI["orange"], lw=2, ls="--", label="small-angle model u / f")
    b.fill_between(ph["u_px"], ph["true_deg"], ph["linear_deg"], color=OI["orange"], alpha=0.15)
    b.annotate(f"+{ph['edge_error_deg']:.2f}° ({ph['edge_error_pct']:.1f} %)\nat the image edge",
               xy=(ph["u_px"][-1], ph["linear_deg"][-1]), xytext=(95, 24),
               arrowprops=dict(arrowstyle="->", color="black", lw=0.8), fontsize=8)
    b.set(xlabel="Horizontal pixel offset u from centre (px)", ylabel="Bearing to target (deg)",
          title=f"Pinhole check (HFOV 0.9 rad, f = {ctrl['camera']['f_px']:.0f} px)")
    b.set_xlim(0, CAM_W / 2)
    b.set_ylim(0, None)
    b.legend(loc="lower right")
    return savefig(fig, "fig_vector_geometry.png")


def plot_control(ctrl: dict) -> str:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.0), constrained_layout=True)
    st = ctrl["step"]
    cols = [OI["blue"], OI["green"], OI["orange"], OI["vermillion"]]
    half_fov = math.degrees(CAM_HFOV / 2)
    a.axhspan(st["target_deg"] - half_fov, st["target_deg"] + half_fov, color=OI["sky"], alpha=0.12,
              label="target inside the camera FOV")
    for s, c in zip(st["series"], cols):
        y = np.array(s["psi_deg"])
        lw = 2.6 if s["G"] == G_DIANA else 1.5
        a.plot(np.arange(len(y)), y, color=c, lw=lw, label=f"{s['label']}, K = {s['K']:.2f}")
    a.axhline(st["target_deg"], color="black", ls=":", lw=1, label="target bearing 20°")
    a.set(xlabel="Vision frames processed", ylabel="Camera pan angle ψ (deg)", xlim=(0, 80),
          title=f"Pan response to a 20° target jump, {st['delay']}-frame delay")
    a.set_ylim(-30, 95)
    a.annotate("K = 1.10 throws the target out of the FOV:\nno detection, no error, the loop freezes",
               xy=(12, -6.2), xytext=(16, -24), fontsize=7.5, color=OI["vermillion"],
               arrowprops=dict(arrowstyle="->", color=OI["vermillion"], lw=0.8))
    a.legend(loc="upper right", fontsize=7.5)

    stab = ctrl["stability"]
    d = np.array([s["delay"] for s in stab])
    b.fill_between(d, 0, [s["K_formula"] for s in stab], color=OI["green"], alpha=0.15, label="stable region")
    b.plot(d, [s["K_formula"] for s in stab], color=OI["green"], lw=2, label="closed form 2 sin(π / (4d + 2))")
    b.plot(d, [s["K_roots"] for s in stab], "o", color=OI["blue"], ms=7, mfc="none", mew=1.5,
           label="polynomial roots")
    b.plot(d, [s["K_sim"] for s in stab], "x", color=OI["vermillion"], ms=7, mew=1.5, label="simulated loop")
    b.axhline(ctrl["K_diana"], color=OI["black"], ls="--", lw=1.2)
    b.text(6, ctrl["K_diana"] + 0.04, f"Diana's bridge K = {ctrl['K_diana']:.3f}", ha="right", fontsize=8)
    b.set(xlabel="Loop delay d (frames)", ylabel="Loop gain K = G · f / R", ylim=(0, 2.15),
          title="Stability limit of the incremental pan-tilt law")
    b.set_xticks(d)
    b.legend(loc="upper right")
    return savefig(fig, "fig_pan_tilt_loop.png")


# =============================================================================
# Hero banner + data export
# =============================================================================
def hero_svg(data: dict) -> None:
    v, lat, tr, ctrl = data["validation"], data["latency"], data["tracking"], data["control"]
    gpu = next((r for r in lat["rows"] if r["stage"] == "person_track" and r["device"] != "cpu"
                and r["imgsz"] == 640 and not r["half"]), None)
    fps_txt = f"{1000 / gpu['median_ms']:.0f}" if gpu else "n/a"
    kpis = [
        (f"{v['ap50_ultralytics']:.3f}", "person AP50", "YOLOv8n · coco128"),
        (fps_txt, "tracking FPS", f"{data['meta']['chip']} · MPS · 640 px"),
        (f"{tr['coverage']['target_frames_pct']:.1f} %", "frames with a target", "Webots loft clip, 44 s"),
        (f"×{ctrl['margin_d1']:.0f}", "pan-tilt gain margin", "vs. stability limit"),
    ]
    tiles = []
    for i, (val, lab, sub) in enumerate(kpis):
        x = 60 + i * 275
        tiles.append(f"""
  <g transform="translate({x},238)">
    <rect width="255" height="112" rx="14" fill="#1e293b" stroke="#334155"/>
    <text x="20" y="52" class="kpi">{val}</text>
    <text x="20" y="79" class="lab">{lab}</text>
    <text x="20" y="98" class="sub">{sub}</text>
  </g>""")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 400" width="1200" height="400" role="img"
     aria-label="PSA AI surveillance camera, top-ranked project of the class: person AP50 {v['ap50_ultralytics']:.3f}, {fps_txt} FPS tracking, a target in {tr['coverage']['target_frames_pct']:.1f} % of frames">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#0f172a"/><stop offset="1" stop-color="#111827"/>
    </linearGradient>
    <style>
      .t {{ font: 700 40px 'Inter','Segoe UI',Helvetica,Arial,sans-serif; fill:#f8fafc; }}
      .s {{ font: 400 18px 'Inter','Segoe UI',Helvetica,Arial,sans-serif; fill:#94a3b8; }}
      .tag {{ font: 600 13px 'Inter','Segoe UI',Helvetica,Arial,sans-serif; fill:#56B4E9; letter-spacing:2px; }}
      .kpi {{ font: 700 34px 'Inter','Segoe UI',Helvetica,Arial,sans-serif; fill:#f8fafc; }}
      .lab {{ font: 600 15px 'Inter','Segoe UI',Helvetica,Arial,sans-serif; fill:#E69F00; }}
      .sub {{ font: 400 12.5px 'Inter','Segoe UI',Helvetica,Arial,sans-serif; fill:#94a3b8; }}
    </style>
  </defs>
  <rect width="1200" height="400" fill="url(#bg)"/>
  <g opacity="0.16" stroke="#56B4E9" fill="none">
    <rect x="905" y="40" width="120" height="170" rx="4"/><rect x="1045" y="70" width="95" height="140" rx="4"/>
    <line x1="1000" y1="110" x2="1092" y2="125"/><circle cx="1000" cy="110" r="5" fill="#56B4E9"/>
  </g>
  <text x="60" y="72" class="tag">UNIVERSITY OF AVEIRO · PROJECT IN AUTOMATION SYSTEMS · 2026 · <tspan fill="#E69F00">TOP-RANKED PROJECT OF THE CLASS</tspan></text>
  <text x="60" y="128" class="t">AI-Powered Surveillance Camera</text>
  <text x="60" y="166" class="s">YOLOv8 person tracking · face recognition · MQTT · Webots simulation · pan-tilt actuation</text>
  <text x="60" y="198" class="s">Gabriel Ribeiro (vision) · Diana Baldaia (simulation) · Rita Matias (pan-tilt hardware)</text>
  {''.join(tiles)}
</svg>
"""
    (ASSETS / "hero_banner.svg").write_text(svg)
    log("wrote assets/hero_banner.svg")


def export(data: dict) -> None:
    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(data, indent=1, ensure_ascii=False)
    (DOCS_DATA / "simulation_results.json").write_text(txt)
    (DOCS_DATA / "simulation_results.js").write_text(
        "// Generated by scripts/generate_figures.py - do not edit by hand.\n"
        f"window.PSA_DATA = {json.dumps(data, ensure_ascii=False, separators=(',', ':'))};\n")
    log(f"wrote docs/data/simulation_results.json ({len(txt) / 1e3:.0f} kB) and .js")
    # Version the data URL in the page so browsers and the Pages CDN never pair new HTML with stale data
    page = ROOT / "docs" / "index.html"
    if page.exists():
        stamp = re.sub(r"\D", "", data["meta"]["generated"])
        html = re.sub(r'src="data/simulation_results\.js(\?v=\d*)?"', f'src="data/simulation_results.js?v={stamp}"',
                      page.read_text())
        page.write_text(html)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--media-src", type=Path, help="folder with the raw team videos and June results")
    ap.add_argument("--reuse", action="store_true", help="reuse cached model runs (re-plot only)")
    ap.add_argument("--quick", action="store_true", help="short runs for development")
    args = ap.parse_args()

    if args.media_src:
        encode_media(args.media_src)
    if not SIM_CLIP.exists():
        sys.exit(f"{SIM_CLIP} is missing: run once with --media-src pointing at the raw videos.")

    chip = platform.processor() or platform.machine()
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True, check=True).stdout.strip() or chip
    except Exception:
        pass
    data = {"meta": {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(), "ultralytics": ultralytics.__version__, "torch": torch.__version__,
        "opencv": cv2.__version__, "chip": chip, "device": best_device(), "quick": args.quick,
        "settings": {"main_conf": MAIN_CONF, "accept_conf": ACCEPT_CONF, "track_conf": TRACK_CONF,
                     "face_detect_interval": FACE_INTERVAL, "gt_pedestrians": GT_PEDESTRIANS},
    }}
    log("== detection validation")
    data["validation"] = cached("validation", compute_validation, args.reuse)
    log("== latency")
    data["latency"] = cached("latency", lambda: compute_latency(args.quick), args.reuse)
    log("== tracking dashboard")
    data["tracking"] = cached("tracking", lambda: compute_tracking(args.quick), args.reuse)
    data["tracking"].pop("id_inflation", None)   # older caches; a count of IDs vs pedestrians is not a quality measure
    data["tracking"]["coverage"] = tracking_coverage(data["tracking"])
    log("== detector confidence: real vs simulated people")
    data["confidence"] = cached("confidence", compute_confidence, args.reuse)
    log("== tracker comparison")
    grid = cached("tracker_grid", lambda: compute_tracker_grid(args.quick), args.reuse)
    log("== control + geometry")
    data["control"] = compute_control()

    # Re-run the sanity checks that live inside cached sections
    if args.reuse:
        v = data["validation"]
        check("AP50 person: independent recomputation vs Ultralytics", v["ap50_independent"], v["ap50_ultralytics"], 0.02)
        mags = [m for m in data["tracking"]["frames"]["mag"] if m is not None]
        check("movement-vector magnitude stays within [0, 1] on every frame",
              float(max(mags) <= 1.0 and min(mags) >= 0.0), 1.0, 0.0)

    figures = {
        "validation": plot_validation(data["validation"]),
        "latency": plot_latency(data["latency"]),
        "tracking": plot_tracking(data["tracking"]),
        "tracker_comparison": plot_tracker_grid(grid),
        "geometry": plot_geometry(data["control"]),
        "control": plot_control(data["control"]),
    }
    data["tracker_grid"] = {"rows": [{k: v for k, v in r.items() if k not in ("new_ids_per_frame", "n_det_per_frame")}
                                     for r in grid["rows"]],
                            "device": grid["device"]}
    if Path(grid["renders"].get("botsort", "")).exists():
        data["tracker_grid"]["media"] = render_comparison(grid)
    data["media"] = [{"file": f"media/{out}.mp4", "poster": f"media/{out}.jpg", "credit": credit, "caption": cap}
                     for _s, out, credit, cap, _g in MEDIA if (DOCS_MEDIA / f"{out}.mp4").exists()]
    data["figures"] = figures
    data["sanity_checks"] = SANITY
    hero_svg(data)
    export(data)
    failed = [s for s in SANITY if not s["pass"]]
    log(f"sanity checks: {len(SANITY) - len(failed)}/{len(SANITY)} passed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
