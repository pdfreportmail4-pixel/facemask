"""
FaceMaskVideo — hides the face(s) in a reference video so a R2V / character
replacement model takes identity from the reference image, not from the video.

Pipeline per clip:
  1. detect faces on every frame (YOLO face model if available, OpenCV fallback)
  2. pick the main face per frame (largest) or all faces
  3. fill detection gaps (hold last box) and smooth jitter
  4. expand the box (more upward, to also cover hair/forehead)
  5. blur / pixelate / fill the region with a feathered mask
Outputs the processed frames and the mask (for preview/debug).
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
        print(f"[FaceMaskVideo] ultralytics not available ({e}); using OpenCV fallback")
        _YOLO_CACHE[name] = None
        return None
    path = os.path.join(_model_dir(), name)
    if not os.path.exists(path):
        try:
            from huggingface_hub import hf_hub_download
            print(f"[FaceMaskVideo] downloading {name} from {HF_REPO} ...")
            path = hf_hub_download(HF_REPO, name, local_dir=_model_dir())
        except Exception as e:
            print(f"[FaceMaskVideo] could not get {name} ({e}); using OpenCV fallback")
            _YOLO_CACHE[name] = None
            return None
    model = YOLO(path)
    _YOLO_CACHE[name] = model
    return model


def _detect_yolo(model, frames_u8, conf, batch=16):
    """frames_u8: list of HxWx3 RGB uint8. Returns list of (N,5) arrays x1,y1,x2,y2,score."""
    out = []
    device = 0 if torch.cuda.is_available() else "cpu"
    for i in range(0, len(frames_u8), batch):
        chunk = [f[:, :, ::-1] for f in frames_u8[i:i + batch]]  # ultralytics expects BGR ndarray
        results = model.predict(chunk, conf=conf, verbose=False, device=device)
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                out.append(np.zeros((0, 5), np.float32))
            else:
                xyxy = r.boxes.xyxy.cpu().numpy()
                sc = r.boxes.conf.cpu().numpy()[:, None]
                out.append(np.concatenate([xyxy, sc], 1).astype(np.float32))
    return out


YUNET_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")


def _yunet_path():
    path = os.path.join(_model_dir(), YUNET_NAME)
    if not os.path.exists(path) or os.path.getsize(path) < 100_000:
        import urllib.request
        print(f"[FaceMaskVideo] downloading YuNet -> {path}")
        urllib.request.urlretrieve(YUNET_URL, path)
    return path


def _detect_opencv(frames_u8, conf):
    """OpenCV YuNet detector (no torch/ultralytics needed). Runs on a downscaled copy."""
    H, W = frames_u8[0].shape[:2]
    scale = min(1.0, 640.0 / max(H, W))
    w, h = max(1, int(W * scale)), max(1, int(H * scale))
    det = cv2.FaceDetectorYN.create(_yunet_path(), "", (w, h), score_threshold=conf,
                                    nms_threshold=0.3, top_k=50)
    out = []
    for f in frames_u8:
        img = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()  # BGR
        _, faces = det.detect(img)
        if faces is None or len(faces) == 0:
            out.append(np.zeros((0, 5), np.float32))
            continue
        b = faces[:, :4] / scale
        boxes = np.stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3], faces[:, 14]], 1)
        out.append(boxes.astype(np.float32))
    return out


def _pick_main(dets, largest_only):
    """Reduce detections to tracks. Returns list (per frame) of list of boxes."""
    picked = []
    prev = None
    for d in dets:
        if len(d) == 0:
            picked.append([])
            continue
        if not largest_only:
            picked.append([b[:4] for b in d])
            continue
        areas = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
        if prev is not None:
            # prefer the box closest to the previous main face, weighted by size
            cx = (d[:, 0] + d[:, 2]) / 2
            cy = (d[:, 1] + d[:, 3]) / 2
            pcx, pcy = (prev[0] + prev[2]) / 2, (prev[1] + prev[3]) / 2
            dist = np.hypot(cx - pcx, cy - pcy) + 1.0
            score = areas / dist
        else:
            score = areas
        b = d[int(np.argmax(score))][:4]
        prev = b
        picked.append([b])
    return picked


def _fill_and_smooth(picked, hold, smooth):
    """Only for single-track mode: hold boxes over gaps, then EMA smooth."""
    n = len(picked)
    boxes = [p[0] if p else None for p in picked]
    # forward hold
    last, age = None, 0
    filled = list(boxes)
    for i in range(n):
        if boxes[i] is not None:
            last, age = boxes[i], 0
        elif last is not None and age < hold:
            filled[i] = last
            age += 1
    # backward hold (covers frames before the first detection)
    nxt, age = None, 0
    for i in range(n - 1, -1, -1):
        if boxes[i] is not None:
            nxt, age = boxes[i], 0
        elif filled[i] is None and nxt is not None and age < hold:
            filled[i] = nxt
            age += 1
    # EMA smoothing, both directions to avoid lag
    if smooth > 0:
        a = 1.0 - smooth

        def ema(seq):
            res, s = [], None
            for b in seq:
                if b is None:
                    s = None
                    res.append(None)
                    continue
                s = b if s is None else a * b + (1 - a) * s
                res.append(s)
            return res

        f = ema(filled)
        r = ema(filled[::-1])[::-1]
        filled = [None if x is None else (x + y) / 2 for x, y in zip(f, r)]
    return [[b] if b is not None else [] for b in filled]


def _expand(b, W, H, expand, top_extra):
    x1, y1, x2, y2 = [float(v) for v in b]
    w, h = x2 - x1, y2 - y1
    x1 -= w * expand / 2
    x2 += w * expand / 2
    y1 -= h * (expand / 2 + top_extra)
    y2 += h * expand / 2
    return (int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2)))


def _apply(frame, mask, mode, strength):
    """frame float32 HxWx3 0..1, mask float32 HxW 0..1"""
    if mask.max() <= 0:
        return frame
    ys, xs = np.where(mask > 0.001)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    region = frame[y1:y2, x1:x2]
    h, w = region.shape[:2]
    if mode == "blur":
        k = max(3, int(max(h, w) * strength / 100.0) | 1)
        proc = cv2.GaussianBlur(region, (k, k), 0)
        proc = cv2.GaussianBlur(proc, (k, k), 0)
    elif mode == "pixelate":
        cells = max(3, int(round(24 - strength * 0.21)))  # 60 -> ~11 cells, 100 -> 3
        small = cv2.resize(region, (cells, max(2, int(cells * h / max(w, 1)))), interpolation=cv2.INTER_AREA)
        proc = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    elif mode == "fill_gray":
        proc = np.full_like(region, 0.5)
    elif mode == "fill_black":
        proc = np.zeros_like(region)
    else:  # fill_mean: average color of the region -> keeps skin tone hint only
        proc = np.broadcast_to(region.reshape(-1, 3).mean(0), region.shape).copy()
    m = mask[y1:y2, x1:x2, None]
    out = frame.copy()
    out[y1:y2, x1:x2] = region * (1 - m) + proc * m
    return out


class FaceMaskVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enabled": ("BOOLEAN", {"default": True}),
                "mode": (["blur", "pixelate", "fill_mean", "fill_gray", "fill_black"], {"default": "blur"}),
                "strength": ("INT", {"default": 60, "min": 1, "max": 100,
                                     "tooltip": "blur/pixelate strength. Ignored by fill modes."}),
                "detector": (["yolo", "opencv"], {"default": "yolo"}),
                "yolo_model": (FACE_MODEL_CHOICES, {"default": "face_yolov8m.pt"}),
                "confidence": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 0.95, "step": 0.05}),
                "main_face_only": ("BOOLEAN", {"default": True,
                                               "tooltip": "Only the largest/tracked face (ignores background people)."}),
                "expand": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05,
                                     "tooltip": "Grow the face box by this fraction."}),
                "top_extra": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.5, "step": 0.05,
                                        "tooltip": "Extra growth upwards to also cover hairline/hair."}),
                "feather": ("INT", {"default": 15, "min": 0, "max": 100,
                                    "tooltip": "Soft edge in pixels."}),
                "hold_frames": ("INT", {"default": 12, "min": 0, "max": 120,
                                        "tooltip": "Keep the last box for this many frames when detection misses."}),
                "smooth": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 0.95, "step": 0.05,
                                     "tooltip": "Box jitter smoothing (main_face_only)."}),
            },
            "optional": {
                "images": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("images", "mask", "info")
    FUNCTION = "run"
    CATEGORY = "video/face"

    def run(self, enabled, mode, strength, detector, yolo_model, confidence, main_face_only,
            expand, top_extra, feather, hold_frames, smooth, images=None):
        if images is None:
            return (None, None, "no video connected — passthrough")
        B, H, W, _ = images.shape
        if not enabled:
            return (images, torch.zeros((B, H, W)), "disabled — passthrough")

        frames = images.detach().cpu().float().numpy()
        frames_u8 = [(np.clip(f, 0, 1) * 255).astype(np.uint8) for f in frames]

        used = "opencv-yunet"
        dets = None
        if detector == "yolo":
            model = _load_yolo(yolo_model)
            if model is not None:
                dets = _detect_yolo(model, frames_u8, confidence)
                used = f"yolo:{yolo_model}"
        if dets is None:
            dets = _detect_opencv(frames_u8, confidence)
            used = "opencv-yunet"

        raw_hits = sum(1 for d in dets if len(d))
        picked = _pick_main(dets, main_face_only)
        if main_face_only:
            picked = _fill_and_smooth(picked, hold_frames, smooth)

        masks = np.zeros((B, H, W), np.float32)
        out = np.empty_like(frames)
        covered = 0
        for i in range(B):
            m = masks[i]
            for b in picked[i]:
                x1, y1, x2, y2 = _expand(b, W, H, expand, top_extra)
                if x2 > x1 and y2 > y1:
                    # ellipse looks more natural than a box and covers hair shape better
                    cv2.ellipse(m, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, (y2 - y1) // 2),
                                0, 0, 360, 1.0, -1)
            if feather > 0 and m.max() > 0:
                k = feather * 2 + 1
                m[:] = cv2.GaussianBlur(m, (k, k), 0)
                m[:] = np.clip(m * 1.5, 0, 1)  # keep the core fully covered
            if m.max() > 0:
                covered += 1
            out[i] = _apply(frames[i], m, mode, strength)

        info = (f"detector={used} | frames={B} | raw detections on {raw_hits} frames | "
                f"masked {covered}/{B} frames")
        print(f"[FaceMaskVideo] {info}")
        return (torch.from_numpy(out).to(images.dtype), torch.from_numpy(masks), info)


NODE_CLASS_MAPPINGS = {"FaceMaskVideo": FaceMaskVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"FaceMaskVideo": "Face Mask Video (hide ref face)"}
