"""
FaceMaskVideo — hides identity (face + hair) in a reference video so a R2V /
character-replacement model takes identity from the reference image, while an
optional "mouth window" stays visible so lip movement / expression can still
come through from the video.

Pipeline per clip:
  1. detect faces on every frame (YOLO face model if available, else OpenCV YuNet)
  2. find mouth landmarks with YuNet (mouth corners), matched to each face box
  3. pick the main face (largest / tracked), hold over missed frames, smooth jitter
  4. build the mask: head ellipse (+ upwards for hair) + hair-down region
     MINUS a feathered ellipse around the mouth
  5. blur / pixelate / fill the masked region
Outputs processed frames, the mask, and an info string.
"""

import os
import numpy as np
import cv2
import torch

try:
    import folder_paths  # ComfyUI
except Exception:  # running outside ComfyUI (tests)
    folder_paths = None

_YOLO_CACHE = {}
FACE_MODEL_CHOICES = ["face_yolov8m.pt", "face_yolov8n.pt", "face_yolov8s.pt"]
HF_REPO = "Bingsu/adetailer"

YUNET_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")

# mouth position relative to the face box when landmarks are missing (frontal face)
DEFAULT_MOUTH = np.array([0.5, 0.80, 0.36, 0.0], np.float32)  # cx, cy, width (/ box), yaw (-1..1)


# ---------------------------------------------------------------- models
def _model_dir():
    if folder_paths is not None:
        base = os.path.join(folder_paths.models_dir, "ultralytics", "bbox")
    else:
        base = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(base, exist_ok=True)
    return base


def _load_yolo(name):
    if name in _YOLO_CACHE:
        return _YOLO_CACHE[name]
    try:
        from ultralytics import YOLO
    except Exception as e:
        print(f"[FaceMaskVideo] ultralytics not available ({e}); using YuNet")
        _YOLO_CACHE[name] = None
        return None
    path = os.path.join(_model_dir(), name)
    if not os.path.exists(path):
        try:
            from huggingface_hub import hf_hub_download
            print(f"[FaceMaskVideo] downloading {name} from {HF_REPO} ...")
            path = hf_hub_download(HF_REPO, name, local_dir=_model_dir())
        except Exception as e:
            print(f"[FaceMaskVideo] could not get {name} ({e}); using YuNet")
            _YOLO_CACHE[name] = None
            return None
    _YOLO_CACHE[name] = YOLO(path)
    return _YOLO_CACHE[name]


def _yunet_path():
    path = os.path.join(_model_dir(), YUNET_NAME)
    if not os.path.exists(path) or os.path.getsize(path) < 100_000:
        import urllib.request
        print(f"[FaceMaskVideo] downloading YuNet -> {path}")
        urllib.request.urlretrieve(YUNET_URL, path)
    return path


# ---------------------------------------------------------------- detection
def _detect_yolo(model, frames_u8, conf, batch=16):
    """Returns list of (N,5) arrays: x1,y1,x2,y2,score."""
    out = []
    device = 0 if torch.cuda.is_available() else "cpu"
    for i in range(0, len(frames_u8), batch):
        chunk = [f[:, :, ::-1] for f in frames_u8[i:i + batch]]  # ultralytics: BGR ndarray
        for r in model.predict(chunk, conf=conf, verbose=False, device=device):
            if r.boxes is None or len(r.boxes) == 0:
                out.append(np.zeros((0, 5), np.float32))
            else:
                xyxy = r.boxes.xyxy.cpu().numpy()
                sc = r.boxes.conf.cpu().numpy()[:, None]
                out.append(np.concatenate([xyxy, sc], 1).astype(np.float32))
    return out


def _detect_yunet(frames_u8, conf):
    """Returns (boxes, mouths) per frame.
    boxes: (N,5) x1,y1,x2,y2,score ; lms: (N,10) reye, leye, nose, rmouth, lmouth (x,y)."""
    H, W = frames_u8[0].shape[:2]
    scale = min(1.0, 640.0 / max(H, W))
    w, h = max(1, int(W * scale)), max(1, int(H * scale))
    det = cv2.FaceDetectorYN.create(_yunet_path(), "", (w, h), score_threshold=conf,
                                    nms_threshold=0.3, top_k=50)
    boxes_all, mouths_all = [], []
    for f in frames_u8:
        img = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
        _, faces = det.detect(img)
        if faces is None or len(faces) == 0:
            boxes_all.append(np.zeros((0, 5), np.float32))
            mouths_all.append(np.zeros((0, 10), np.float32))
            continue
        b = faces[:, :4] / scale
        boxes_all.append(np.stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3],
                                   faces[:, 14]], 1).astype(np.float32))
        mouths_all.append((faces[:, 4:14] / scale).astype(np.float32))
    return boxes_all, mouths_all


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _mouth_for_box(box, yn_boxes, yn_lms):
    """(cx, cy, width, yaw) normalised to the box, or None if no matching landmarks.
    yaw: where the face points horizontally, from nose offset vs. eye midpoint
    (-1 = facing image-left, +1 = facing image-right, 0 = frontal)."""
    best, bi = 0.3, -1
    for j, yb in enumerate(yn_boxes):
        v = _iou(box, yb)
        if v > best:
            best, bi = v, j
    if bi < 0:
        return None
    rex, rey, lex, ley, nx, ny, rx, ry, lx, ly = yn_lms[bi]
    bw, bh = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
    eye_d = max(1.0, np.hypot(lex - rex, ley - rey))
    yaw = float(np.clip((nx - (rex + lex) / 2) / eye_d * 2.0, -1, 1))
    return np.array([((rx + lx) / 2 - box[0]) / bw,
                     ((ry + ly) / 2 - box[1]) / bh,
                     np.hypot(lx - rx, ly - ry) / bw, yaw], np.float32)


# ---------------------------------------------------------------- tracking
def _pick_main(dets):
    """Index of the main face per frame (largest, preferring continuity) or -1."""
    idx, prev = [], None
    for d in dets:
        if len(d) == 0:
            idx.append(-1)
            continue
        areas = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
        if prev is not None:
            cx, cy = (d[:, 0] + d[:, 2]) / 2, (d[:, 1] + d[:, 3]) / 2
            pcx, pcy = (prev[0] + prev[2]) / 2, (prev[1] + prev[3]) / 2
            score = areas / (np.hypot(cx - pcx, cy - pcy) + 1.0)
        else:
            score = areas
        i = int(np.argmax(score))
        prev = d[i]
        idx.append(i)
    return idx


def _hold(seq, hold):
    """Fill None gaps by holding nearest value for up to `hold` frames (fwd then bwd)."""
    n, out = len(seq), list(seq)
    last, age = None, 0
    for i in range(n):
        if seq[i] is not None:
            last, age = seq[i], 0
        elif last is not None and age < hold:
            out[i] = last
            age += 1
    nxt, age = None, 0
    for i in range(n - 1, -1, -1):
        if seq[i] is not None:
            nxt, age = seq[i], 0
        elif out[i] is None and nxt is not None and age < hold:
            out[i] = nxt
            age += 1
    return out


def _smooth(seq, smooth):
    if smooth <= 0:
        return seq
    a = 1.0 - smooth

    def ema(s_in):
        res, s = [], None
        for v in s_in:
            if v is None:
                s = None
                res.append(None)
                continue
            s = v if s is None else a * v + (1 - a) * s
            res.append(s)
        return res

    f, r = ema(seq), ema(seq[::-1])[::-1]
    return [None if x is None else (x + y) / 2 for x, y in zip(f, r)]


# ---------------------------------------------------------------- mask
def _face_mask(H, W, box, mouth, expand, top_extra, hair_down, keep_mouth, mouth_size, feather=0,
               mouth_front=0.0, front_tilt=20.0, mouth_dir="all_sides", fan_up=10.0):
    """Float mask (1 = hide) for one face. mouth = normalised (cx, cy, w)."""
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    m = np.zeros((H, W), np.float32)

    # head + hair on top: ellipse grown sideways by `expand`, upwards by `top_extra`
    hw = bw * (1 + expand) / 2
    top = y1 - bh * (expand / 2 + top_extra)
    bot = y2 + bh * expand / 2
    cv2.ellipse(m, (int(cx), int((top + bot) / 2)), (int(hw), int((bot - top) / 2)),
                0, 0, 360, 1.0, -1)

    # long hair falling down the sides/back: rounded column from eye level downwards
    if hair_down > 0:
        col_top = y1 + bh * 0.3
        col_bot = y2 + bh * hair_down
        cv2.ellipse(m, (int(cx), int((col_top + col_bot) / 2)),
                    (int(hw * 1.05), int((col_bot - col_top) / 2)), 0, 0, 360, 1.0, -1)

    if keep_mouth and mouth is not None:
        mcx = x1 + mouth[0] * bw
        mcy = y1 + mouth[1] * bh
        mw = max(mouth[2] * bw, bw * 0.2) * mouth_size
        pad = feather * 0.8  # feathering shrinks the hole; compensate
        c = (int(mcx), int(mcy + mw * 0.12))
        cv2.ellipse(m, c, (int(mw / 2 + pad), int(mw * 0.42 + pad)), 0, 0, 360, 0.0, -1)
        if mouth_front > 0:
            raw = float(mouth[2]) * bw  # mouth corner distance in px
            if mouth_dir == "all_sides":
                # fan: left, right, down and diagonals (not up -> nose/eyes stay hidden)
                R = mw / 2 + pad * 1.5 + raw * mouth_front * 1.0
                cv2.ellipse(m, c, (int(R), int(R * 0.85)), 0, -fan_up, 180 + fan_up, 0.0, -1)
            else:
                # "facing": capsule towards where the face points
                yaw = float(mouth[3]) if len(mouth) > 3 else 0.0
                side = yaw if abs(yaw) > 0.08 else 0.0
                length = mw * mouth_front * (0.45 + 1.1 * abs(side))
                ang = np.deg2rad(front_tilt)
                dx = np.sign(side) * np.cos(ang) if side else 0.0
                dy = np.sin(ang) if side else 1.0
                end = (int(c[0] + dx * length), int(c[1] + dy * length * (1.0 if side else 0.6)))
                thick = max(2, int(mw * 0.7 + pad))
                cv2.line(m, c, end, 0.0, thick)
                cv2.circle(m, end, thick // 2, 0.0, -1)
    return m


def _apply(frame, mask, mode, strength):
    """frame float32 HxWx3 0..1, mask float32 HxW 0..1"""
    if mask.max() <= 0:
        return frame
    ys, xs = np.where(mask > 0.001)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    region = frame[y1:y2, x1:x2]
    h, w = region.shape[:2]
    if mode == "blur":
        # blur a small copy and upscale: same look, ~100x less work than a huge kernel
        sc = min(1.0, 96.0 / max(h, w))
        sw, sh = max(4, int(w * sc)), max(4, int(h * sc))
        small = cv2.resize(region, (sw, sh), interpolation=cv2.INTER_AREA)
        k = max(3, int(max(sw, sh) * strength / 100.0) | 1)
        small = cv2.GaussianBlur(cv2.GaussianBlur(small, (k, k), 0), (k, k), 0)
        proc = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif mode == "pixelate":
        cells = max(3, int(round(24 - strength * 0.21)))
        small = cv2.resize(region, (cells, max(2, int(cells * h / max(w, 1)))),
                           interpolation=cv2.INTER_AREA)
        proc = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    elif mode == "fill_gray":
        proc = np.full_like(region, 0.5)
    elif mode == "fill_black":
        proc = np.zeros_like(region)
    else:  # fill_mean
        sel = mask[y1:y2, x1:x2] > 0.5
        mean = region[sel].mean(0) if sel.any() else region.reshape(-1, 3).mean(0)
        proc = np.broadcast_to(mean, region.shape).copy()
    m = mask[y1:y2, x1:x2, None]
    frame[y1:y2, x1:x2] = region * (1 - m) + proc * m  # in place
    return frame


# ---------------------------------------------------------------- node
class FaceMaskVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enabled": ("BOOLEAN", {"default": True}),
                "mode": (["blur", "pixelate", "fill_mean", "fill_gray", "fill_black"], {"default": "blur"}),
                "strength": ("INT", {"default": 60, "min": 1, "max": 100,
                                     "tooltip": "blur/pixelate strength. Ignored by fill modes."}),
                "keep_mouth": ("BOOLEAN", {"default": True,
                                           "tooltip": "Leave the mouth area visible so lip movement/expression passes through."}),
                "mouth_size": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 3.5, "step": 0.1,
                                         "tooltip": "Mouth window size relative to mouth width. 1.5 = lips only, 2.5 = lips + chin/cheeks."}),
                "mouth_front": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 5.0, "step": 0.1,
                                          "tooltip": "How far the mouth window opens outwards (in mouth widths) so objects at the mouth (cigarette, straw, mic) stay visible. 0 = off."}),
                "mouth_dir": (["all_sides", "facing"], {"default": "all_sides",
                              "tooltip": "all_sides: open left/right/down around the mouth (objects in any direction). facing: only towards where the face looks (less identity leak)."}),
                "fan_up": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 45.0, "step": 5.0,
                                     "tooltip": "all_sides: how far above the mouth line the fan opens (degrees). Keep low to hide the nose."}),
                "front_tilt": ("FLOAT", {"default": 20.0, "min": -45.0, "max": 80.0, "step": 5.0,
                                         "tooltip": "facing mode only: downward angle of the extension in degrees."}),
                "hair_down": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 3.0, "step": 0.1,
                                        "tooltip": "How far below the chin to cover long hair (in face heights). 0 = short hair."}),
                "expand": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05,
                                     "tooltip": "Grow the head area sideways (covers ears/side hair)."}),
                "top_extra": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.5, "step": 0.05,
                                        "tooltip": "Grow upwards to cover top hair / ponytail base."}),
                "feather": ("INT", {"default": 12, "min": 0, "max": 100, "tooltip": "Soft edge in pixels."}),
                "detector": (["yolo", "yunet"], {"default": "yolo"}),
                "yolo_model": (FACE_MODEL_CHOICES, {"default": "face_yolov8m.pt"}),
                "confidence": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 0.95, "step": 0.05}),
                "main_face_only": ("BOOLEAN", {"default": True,
                                               "tooltip": "Only the largest/tracked face (ignores background people)."}),
                "hold_frames": ("INT", {"default": 12, "min": 0, "max": 120,
                                        "tooltip": "Keep the last box for this many frames when detection misses."}),
                "smooth": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 0.95, "step": 0.05,
                                     "tooltip": "Jitter smoothing (main_face_only)."}),
            },
            "optional": {"images": ("IMAGE",)},
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("images", "mask", "info")
    FUNCTION = "run"
    CATEGORY = "video/face"

    def run(self, enabled, mode, strength, keep_mouth, mouth_size, mouth_front, mouth_dir, fan_up, front_tilt, hair_down, expand, top_extra,
            feather, detector, yolo_model, confidence, main_face_only, hold_frames, smooth,
            images=None):
        if images is None:
            return (None, None, "no video connected — passthrough")
        B, H, W, _ = images.shape
        if not enabled:
            return (images, torch.zeros((B, H, W)), "disabled — passthrough")

        import time
        t0 = time.time()
        out_t = images.detach().cpu().float().clone()  # single output buffer, edited in place
        frames = out_t.numpy()
        frames_u8 = [(np.clip(f, 0, 1) * 255).astype(np.uint8) for f in frames]

        # YuNet always runs: it gives the mouth landmarks (and is the fallback detector)
        yn_boxes, yn_mouths = _detect_yunet(frames_u8, min(confidence, 0.5))
        dets, used = None, "yunet"
        if detector == "yolo":
            model = _load_yolo(yolo_model)
            if model is not None:
                dets, used = _detect_yolo(model, frames_u8, confidence), f"yolo:{yolo_model}"
        if dets is None:
            dets = yn_boxes

        raw_hits = sum(1 for d in dets if len(d))
        mouth_hits = 0

        # per frame list of (box, mouth)
        per_frame = []
        if main_face_only:
            idx = _pick_main(dets)
            boxes = [dets[i][k][:4] if k >= 0 else None for i, k in enumerate(idx)]
            mouths = []
            for i, b in enumerate(boxes):
                mth = None if b is None else _mouth_for_box(b, yn_boxes[i], yn_mouths[i])
                mouth_hits += mth is not None
                mouths.append(mth)
            # mouth: fill gaps from neighbours, otherwise geometric default
            mouths = _hold(mouths, max(hold_frames, 24))
            mouths = [m if m is not None else (DEFAULT_MOUTH if boxes[i] is not None else None)
                      for i, m in enumerate(mouths)]
            boxes = _smooth(_hold(boxes, hold_frames), smooth)
            mouths = [DEFAULT_MOUTH if (b is not None and m is None) else m
                      for b, m in zip(boxes, mouths)]
            mouths = _smooth(mouths, smooth)
            per_frame = [[(b, m)] if b is not None else [] for b, m in zip(boxes, mouths)]
        else:
            for i, d in enumerate(dets):
                items = []
                for b in d:
                    mth = _mouth_for_box(b[:4], yn_boxes[i], yn_mouths[i])
                    mouth_hits += mth is not None
                    items.append((b[:4], mth if mth is not None else DEFAULT_MOUTH))
                per_frame.append(items)

        masks = np.zeros((B, H, W), np.float32)
        covered = 0
        for i in range(B):
            m = masks[i]
            for b, mth in per_frame[i]:
                np.maximum(m, _face_mask(H, W, b, mth, expand, top_extra, hair_down,
                                         keep_mouth, mouth_size, feather,
                                         mouth_front, front_tilt, mouth_dir, fan_up), out=m)
            if feather > 0 and m.max() > 0:
                k = feather * 2 + 1
                ys, xs = np.where(m > 0)
                y1, y2 = max(0, ys.min() - k), min(H, ys.max() + k + 1)
                x1, x2 = max(0, xs.min() - k), min(W, xs.max() + k + 1)
                m[y1:y2, x1:x2] = np.clip(cv2.GaussianBlur(m[y1:y2, x1:x2], (k, k), 0) * 1.3, 0, 1)
            covered += m.max() > 0
            _apply(frames[i], m, mode, strength)

        info = (f"detector={used} | frames={B} | faces found on {raw_hits} | "
                f"mouth landmarks on {mouth_hits} | masked {covered}/{B}"
                f"{' | mouth kept' if keep_mouth else ''} | {W}x{H} | {time.time() - t0:.1f}s")
        print(f"[FaceMaskVideo] {info}")
        return (out_t.to(images.dtype), torch.from_numpy(masks), info)


NODE_CLASS_MAPPINGS = {"FaceMaskVideo": FaceMaskVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"FaceMaskVideo": "Face Mask Video (hide face+hair, keep mouth)"}
