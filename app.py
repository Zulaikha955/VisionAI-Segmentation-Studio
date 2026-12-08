"""
VisionAI Segmentation Studio
-----------------------------
Combines YOLOv8 (object detection) with Meta's Segment Anything Model (SAM)
(zero-shot segmentation) inside a Streamlit dashboard.

Modes:
  1. Segmentation Overlay - colored masks + bounding boxes + labels
  2. Blur Background       - Gaussian blur outside detected objects
  3. Remove Background     - transparent PNG outside detected objects

Run with:
    streamlit run app.py
"""

import io
import os
import time

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from ultralytics import YOLO
from segment_anything import SamPredictor, sam_model_registry

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="VisionAI Segmentation Studio",
    page_icon="🎯",
    layout="wide",
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

YOLO_WEIGHTS = "yolov8n.pt"          # auto-downloads on first run
SAM_CHECKPOINT = "sam_vit_b_01ec64.pth"  # download separately, see README
SAM_MODEL_TYPE = "vit_b"


def show_image(img):
    """st.image that works on both older and newer Streamlit versions."""
    try:
        st.image(img, width="stretch")
    except TypeError:
        st.image(img, use_container_width=True)


# --------------------------------------------------------------------------
# Cached model loaders (loaded once per session, not per image)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLOv8...")
def load_yolo():
    return YOLO(YOLO_WEIGHTS)


@st.cache_resource(show_spinner="Loading SAM (this can take a minute)...")
def load_sam():
    if not os.path.exists(SAM_CHECKPOINT):
        st.error(
            f"SAM checkpoint `{SAM_CHECKPOINT}` not found. Download it (about 375 MB) from "
            "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth "
            "and put it next to app.py."
        )
        st.stop()
    sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(device=DEVICE)
    return SamPredictor(sam)


# --------------------------------------------------------------------------
# Core pipeline
# --------------------------------------------------------------------------
def run_detection(yolo_model, image_bgr, conf_threshold):
    """Run YOLOv8 and return a list of dicts: class, conf, box."""
    results = yolo_model.predict(image_bgr, conf=conf_threshold, verbose=False)[0]
    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = results.names[cls_id]
        detections.append(
            {"label": cls_name, "conf": conf, "box": (x1, y1, x2, y2)}
        )
    return detections


def run_segmentation(sam_predictor, image_rgb, detections):
    """For each detection's bounding box, get a SAM mask. Returns list of bool masks."""
    sam_predictor.set_image(image_rgb)
    masks = []
    for det in detections:
        box = np.array(det["box"])
        mask, scores, _ = sam_predictor.predict(box=box, multimask_output=False)
        masks.append(mask[0])  # single best mask, shape (H, W) bool
    return masks


def combined_mask(masks, shape):
    """Union of all per-object masks into one boolean mask."""
    combined = np.zeros(shape[:2], dtype=bool)
    for m in masks:
        combined |= m
    return combined


@st.cache_data(show_spinner=False, max_entries=10)
def analyze(image_bytes, conf_threshold):
    """Detection + segmentation, cached per image and confidence.

    Switching modes or moving the blur slider re-uses this result instantly
    instead of running YOLO and SAM again.
    """
    image_rgb = np.array(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    start = time.time()
    detections = run_detection(load_yolo(), image_bgr, conf_threshold)
    masks = run_segmentation(load_sam(), image_rgb, detections) if detections else []
    return detections, masks, time.time() - start


# --------------------------------------------------------------------------
# Rendering modes
# --------------------------------------------------------------------------
def render_overlay(image_bgr, detections, masks):
    out = image_bgr.copy()
    rng = np.random.default_rng(42)
    for det, mask in zip(detections, masks):
        color = rng.integers(0, 255, size=3).tolist()
        colored = np.zeros_like(out)
        colored[mask] = color
        out = np.where(mask[..., None], (0.5 * out + 0.5 * colored).astype(np.uint8), out)

        x1, y1, x2, y2 = det["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f'{det["label"]} {det["conf"]:.2f}'
        cv2.putText(out, label, (x1, max(y1 - 8, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


def render_blur(image_bgr, mask, kernel_size):
    if kernel_size % 2 == 0:
        kernel_size += 1  # must be odd
    blurred = cv2.GaussianBlur(image_bgr, (kernel_size, kernel_size), 0)
    out = image_bgr.copy()
    out[~mask] = blurred[~mask]
    return out


def render_remove_background(image_bgr, mask):
    rgba = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGBA)
    rgba[~mask, 3] = 0
    return rgba


# --------------------------------------------------------------------------
# Streamlit UI
# --------------------------------------------------------------------------
def main():
    st.title("🎯 VisionAI Segmentation Studio")
    st.caption("YOLOv8 object detection + Meta SAM zero-shot segmentation")

    with st.sidebar:
        st.header("Settings")
        mode = st.selectbox(
            "Processing Mode",
            ["Segmentation Overlay", "Blur Background", "Remove Background"],
        )
        conf_threshold = st.slider("Detection confidence", 0.1, 0.9, 0.4, 0.05)
        kernel_size = st.slider("Blur kernel size (odd)", 5, 99, 35, 2)
        uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is None:
        st.info("Upload an image from the sidebar to get started.")
        return

    image_bytes = uploaded_file.getvalue()
    image_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_rgb = np.array(image_pil)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        show_image(image_pil)

    with st.spinner("Running detection + segmentation..."):
        detections, masks, elapsed = analyze(image_bytes, conf_threshold)

    if not detections:
        st.warning("No objects detected. Try lowering the confidence threshold.")
        return
    full_mask = combined_mask(masks, image_bgr.shape)

    if mode == "Segmentation Overlay":
        result_bgr = render_overlay(image_bgr, detections, masks)
        result_img = Image.fromarray(cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB))
        download_ext, mime = "png", "image/png"
    elif mode == "Blur Background":
        result_bgr = render_blur(image_bgr, full_mask, kernel_size)
        result_img = Image.fromarray(cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB))
        download_ext, mime = "png", "image/png"
    else:  # Remove Background
        result_rgba = render_remove_background(image_bgr, full_mask)
        result_img = Image.fromarray(result_rgba)  # already RGBA
        download_ext, mime = "png", "image/png"

    with col2:
        st.subheader("Processed")
        show_image(result_img)

    # --- metrics ---
    st.subheader("📊 Real-Time AI Analytics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Objects Detected", len(detections))
    m2.metric("Processing Time", f"{elapsed:.2f} s")
    avg_conf = np.mean([d["conf"] for d in detections])
    m3.metric("Average Confidence", f"{avg_conf:.2%}")

    with st.expander("Per-object breakdown"):
        for d in detections:
            st.write(f'- **{d["label"]}** — confidence {d["conf"]:.2f}, box {d["box"]}')

    # --- download ---
    buf = io.BytesIO()
    result_img.save(buf, format="PNG")
    st.download_button(
        "⬇️ Download processed image",
        data=buf.getvalue(),
        file_name=f"visionai_output.{download_ext}",
        mime=mime,
    )


if __name__ == "__main__":
    main()
