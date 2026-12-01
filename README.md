# ComfyUI-FaceMaskVideo

Hides the face in a reference video so R2V / character-replacement models (MiniMax H3 R2V etc.)
take identity from the reference image instead of the video.

Node: **Face Mask Video (hide face+hair, keep mouth)** — hides face + hair in the reference video, keeps a window around the mouth (YuNet mouth landmarks) so lip movement / expression pass through. Outputs masked frames + MASK + info.

- detector `yolo`: ultralytics + `face_yolov8m.pt` (Bingsu/adetailer), auto-downloaded to `models/ultralytics/bbox/`
- falls back to OpenCV YuNet automatically if ultralytics or the model is missing
- tracks the main face, holds the box over missed frames, smooths jitter
- modes: blur / pixelate / fill_mean / fill_gray / fill_black

Install: copy folder to `ComfyUI/custom_nodes/`, then `pip install -r requirements.txt`.
