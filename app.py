# SmartVision AI - Streamlit App (Updated from Notebooks)
# Models: VGG16, ResNet50, MobileNetV2, EfficientNetB0
# Task: 26-class COCO Image Classification + YOLO Object Detection

import os
import random
import importlib
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SmartVision AI",
    page_icon="🧿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS  (exact class order used during training — sorted alphabetically)
# Derived from: sorted(SELECTED_CLASSES.keys()) in every notebook
# ─────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "airplane", "bed", "bench", "bicycle", "bird", "bottle", "bowl",
    "bus", "cake", "car", "cat", "chair", "couch", "cow", "cup",
    "dog", "elephant", "horse", "motorcycle", "person", "pizza",
    "potted plant", "stop sign", "traffic light", "train", "truck",
]
NUM_CLASSES = len(CLASS_NAMES)   # 26
# YOLO class IDs 0-25 follow the canonical CLASS_NAMES order from the YOLO notebook
# (SmartVision_YOLO.ipynb, cell cellfix1) — NOT alphabetical order.
# This is the exact order used when building YOLO labels via HF_TO_YOLO.
YOLO_CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "traffic light", "stop sign", "bench", "bird",
    "cat", "dog", "horse", "cow", "elephant", "bottle", "cup", "bowl",
    "pizza", "cake", "chair", "couch", "potted plant", "bed",
]
YOLO_ID_TO_NAME = {i: name for i, name in enumerate(YOLO_CLASS_NAMES)}
IMG_SIZE = (224, 224)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL REGISTRY
# Paths match the ModelCheckpoint save paths used in the notebooks:
#   VGG16   → models/vgg16best.keras         (Smartvision_VGG16.ipynb)
#   ResNet50 → models/resnet50best.keras     (Smartvision_ResNet50.ipynb)
#   MobileNetV2 → smartvisiondataset2/best.keras (Smartvision_MobileNetV2.ipynb)
#   EfficientNetB0 → smartvisiondataset/models/efficientnetb0best.keras
# ─────────────────────────────────────────────────────────────────────────────
MODEL_CONFIGS = {
    "VGG16": {
        "paths": [
            os.path.join("models", "Classification", "VGG16_best.keras"),
            os.path.join("models", "vgg16_best.keras"),
            os.path.join("smartvisiondataset", "models", "vgg16_best.keras"),
        ],
        "preprocess_module": "tensorflow.keras.applications.vgg16",
        "preprocess_fn": "preprocess_input",
        "color": "#e74c3c",
        "icon": "🔴",
        "val_acc": 55.58,
        "test_acc": 58.11,
        "params": "138.4M",
        "trainable_params": "~400K",   # head only (Phase 1/2)
        "input_size": "224×224",
        "phases": 2,
        "phase1_epochs": 15,
        "phase2_epochs": 15,
        "phase2_layers": "top 4 blocks",
        "optimizer_p1": "Adam(lr=1e-3)",
        "optimizer_p2": "Adam(lr=1e-5)",
        "loss": "CategoricalCrossentropy(label_smoothing=0.1)",
        "desc": (
            "Deep 16-layer VGG network with large 3×3 receptive fields. "
            "Frozen backbone (phase 1) then top-block fine-tuning (phase 2). "
            "Strong baseline; highest parameter count in the suite."
        ),
    },
    "ResNet50": {
        "paths": [
            os.path.join("models", "Classification", "resnet50_best.keras"),
            os.path.join("models", "resnet50_best.keras"),
            os.path.join("smartvisiondataset", "models", "resnet50_best.keras"),
        ],
        "preprocess_module": "tensorflow.keras.applications.resnet50",
        "preprocess_fn": "preprocess_input",
        "color": "#3498db",
        "icon": "🔵",
        "val_acc": 56.71,
        "test_acc": 60.30,
        "params": "24.1M",
        "trainable_params": "535K",
        "input_size": "224×224",
        "phases": 2,
        "phase1_epochs": 15,
        "phase2_epochs": 15,
        "phase2_layers": "top 30 layers",
        "optimizer_p1": "Adam(lr=1e-3)",
        "optimizer_p2": "Adam(lr=1e-4)",
        "loss": "CategoricalCrossentropy(label_smoothing=0.1)",
        "desc": (
            "Residual network with skip connections enabling 50 layers. "
            "Excellent generalisation across classes. "
            "Best balance of depth and parameter count."
        ),
    },
    "MobileNetV2": {
        "paths": [
            os.path.join("models", "Classification", "mobilenetv2_best.keras"),
            os.path.join("models", "mobilenetv2_best.keras"),
            os.path.join("smartvisiondataset2", "best.keras"),
            os.path.join("smartvisiondataset", "models", "mobilenetv2_best.keras"),
        ],
        "preprocess_module": "tensorflow.keras.applications.mobilenetv2",
        "preprocess_fn": "preprocess_input",
        "color": "#2ecc71",
        "icon": "🟢",
        "val_acc": 58.21,
        "test_acc": 56.50,
        "params": "2.6M",
        "trainable_params": "337K",
        "input_size": "224×224",
        "phases": 2,
        "phase1_epochs": 15,
        "phase2_epochs": 15,
        "phase2_layers": "top 30 layers",
        "optimizer_p1": "Adam(lr=1e-3)",
        "optimizer_p2": "Adam(lr=1e-4)",
        "loss": "CategoricalCrossentropy(label_smoothing=0.1)",
        "desc": (
            "Lightweight inverted-residual architecture optimised for speed. "
            "Best accuracy-to-size ratio in the suite. "
            "Ideal for edge / mobile deployment."
        ),
    },
    "EfficientNetB0": {
        "paths": [
            os.path.join("models", "Classification", "efficientnetb0_best.keras"),
            os.path.join("models", "efficientnetb0_best.keras"),
            os.path.join("smartvisiondataset", "models", "efficientnetb0_best.keras"),
        ],
        "preprocess_module": "tensorflow.keras.applications.efficientnet",
        "preprocess_fn": "preprocess_input",
        "color": "#f39c12",
        "icon": "🟡",
        "val_acc": 58.66,
        "test_acc": 61.15,
        "params": "4.4M",
        "trainable_params": "337K",
        "input_size": "224×224",
        "phases": 2,
        "phase1_epochs": 15,
        "phase2_epochs": 15,
        "phase2_layers": "top 30 layers",
        "optimizer_p1": "Adam(lr=1e-3)",
        "optimizer_p2": "Adam(lr=5e-5)",
        "loss": "CategoricalCrossentropy(label_smoothing=0.1)",
        "desc": (
            "Compound-scaled EfficientNet baseline. "
            "Balances depth, width, and resolution for optimal performance. "
            "State-of-the-art accuracy-per-FLOP."
        ),
    },
}

# YOLO candidate paths — absolute path checked first, then relative fallbacks
YOLO_CANDIDATE_PATHS = [
    Path(r"C:\Users\nived\Desktop\guvi\StreamVisionAI\Final\Models\Detection\best.pt"),
    Path("Models/Detection/best.pt"),
    Path("models/Detection/best.pt"),
    Path("runs/detect/train/weights/best.pt"),
    Path("best_yolo_model.pt"),
]

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def resolve_model_path(candidate_paths: list) -> str | None:
    manual = os.environ.get("SMARTVISION_MODEL_PATH", "").strip()
    if manual and Path(manual).exists():
        return manual
    for p in candidate_paths:
        if Path(p).exists():
            return str(p)
    return None


def resolve_yolo_path() -> Path | None:
    manual = os.environ.get("SMARTVISION_YOLO_PATH", "").strip()
    if manual:
        p = Path(manual)
        if p.exists():
            return p
    for p in YOLO_CANDIDATE_PATHS:
        if p.exists():
            return p
    return None


def model_status() -> dict:
    resolved = resolve_yolo_path()
    return {
        "resolved_path": str(resolved) if resolved else None,
        "exists": resolved is not None,
        "cwd": str(Path.cwd()),
        "candidates": [str(p) for p in YOLO_CANDIDATE_PATHS],
    }


@st.cache_resource(show_spinner=False)
def load_keras_model(model_name: str, model_path: str):
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        return model, None
    except Exception as e:
        return None, str(e)


@st.cache_resource(show_spinner=False)
def load_yolo_model(resolved_path: str):
    try:
        from ultralytics import YOLO
        model = YOLO(resolved_path)
        return model, None
    except Exception as e:
        return None, str(e)


def get_preprocess_fn(module_path: str, fn_name: str):
    """Dynamically load backbone-specific preprocess_input."""
    try:
        mod = importlib.import_module(module_path)
        return getattr(mod, fn_name)
    except Exception:
        # Fallback: MobileNetV2-style [-1, 1] rescaling
        return lambda x: x / 127.5 - 1.0


def preprocess_image(img: Image.Image, preprocess_fn) -> np.ndarray:
    """Resize to 224×224, add batch dim, apply backbone preprocess_input."""
    arr = np.array(img.convert("RGB").resize(IMG_SIZE), dtype=np.float32)
    arr = np.expand_dims(arr, 0)
    return preprocess_fn(arr)


def predict_with_model(img: Image.Image, model_name: str):
    """Return (probs_array, error_str_or_None, is_simulated)."""
    cfg = MODEL_CONFIGS[model_name]
    path = resolve_model_path(cfg["paths"])
    if path is None:
        probs = np.random.dirichlet(np.ones(NUM_CLASSES) * 0.5)
        return probs, f"Model file not found for {model_name}", True
    model, err = load_keras_model(model_name, path)
    if model is None:
        probs = np.random.dirichlet(np.ones(NUM_CLASSES) * 0.5)
        return probs, err, True
    pre_fn = get_preprocess_fn(cfg["preprocess_module"], cfg["preprocess_fn"])
    arr = preprocess_image(img, pre_fn)
    preds = model.predict(arr, verbose=0)
    return preds[0], None, False


def simulate_detections(img: Image.Image) -> list:
    w, h = img.size
    detections = []
    for _ in range(random.randint(2, 5)):
        cls = random.choice(CLASS_NAMES)
        conf = round(random.uniform(0.45, 0.97), 2)
        x1 = random.randint(0, max(1, int(w * 0.55)))
        y1 = random.randint(0, max(1, int(h * 0.55)))
        x2 = random.randint(min(w - 1, x1 + max(10, int(w * 0.08))), min(w, x1 + max(20, int(w * 0.35))))
        y2 = random.randint(min(h - 1, y1 + max(10, int(h * 0.08))), min(h, y1 + max(20, int(h * 0.35))))
        detections.append({"class": cls, "confidence": conf, "box": (x1, y1, x2, y2)})
    return detections


def run_yolo_detection(img: Image.Image):
    """Returns (detections, is_simulated, error_or_None)."""
    status = model_status()
    if not status["exists"]:
        return simulate_detections(img), True, "YOLO weights not found"
    model, err = load_yolo_model(status["resolved_path"])
    if model is None:
        return simulate_detections(img), True, err or "Failed to load YOLO"
    try:
        results = model(img, verbose=False)
        detections = []
        for r in results:
            # r.names is the id→name dict baked into the trained weights;
            # fall back to YOLO_ID_TO_NAME if unavailable.
            names = r.names if r.names else YOLO_ID_TO_NAME
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = names.get(cls_id, YOLO_ID_TO_NAME.get(cls_id, f"class{cls_id}"))
                conf = float(box.conf[0])
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                detections.append({"class": cls_name, "confidence": conf, "box": (x1, y1, x2, y2)})
        return detections, False, None
    except Exception as e:
        return simulate_detections(img), True, str(e)


def draw_detections(img: Image.Image, detections: list) -> Image.Image:
    PALETTE = [
        "#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6",
        "#1abc9c", "#e67e22", "#e91e63", "#00bcd4", "#ff5722",
    ]
    result = img.copy()
    draw = ImageDraw.Draw(result)
    class_colors = {}
    color_idx = 0
    for det in detections:
        cls = det["class"]
        if cls not in class_colors:
            hex_color = PALETTE[color_idx % len(PALETTE)]
            class_colors[cls] = tuple(int(hex_color[i:i+2], 16) for i in (1, 3, 5))
            color_idx += 1
        color = class_colors[cls]
        x1, y1, x2, y2 = det["box"]
        for t in range(3):
            draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)
        label = f"{cls} {det['confidence']:.0%}"
        lx, ly = x1, max(0, y1 - 20)
        draw.rectangle([lx, ly, lx + len(label) * 7 + 8, ly + 18], fill=color)
        draw.text((lx + 4, ly + 2), label, fill=(255, 255, 255))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# CSS — clean dark theme matching notebook aesthetics
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Syne:wght@700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 60%, #16213e 100%);
    border-right: 1px solid #2a2a4a;
}
[data-testid="stSidebar"] * { color: #e0e0f0 !important; }

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2rem, 5vw, 3.5rem);
    font-weight: 800;
    background: linear-gradient(135deg, #6c63ff, #48cae4, #06d6a0);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.15;
    margin-bottom: 0;
}
.hero-sub { color: #8888aa; font-size: 1.05rem; margin-top: 0.5rem; }

.metric-card {
    background: linear-gradient(135deg, #1e1e3a, #2a2a4e);
    border: 1px solid #3a3a5e;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    text-align: center;
}
.metric-card .metric-value { font-size: 2rem; font-weight: 700; color: #6c63ff; }
.metric-card .metric-label {
    font-size: 0.82rem; color: #8888aa;
    text-transform: uppercase; letter-spacing: 0.06em; margin-top: 0.25rem;
}

.model-card {
    background: #1a1a2e;
    border: 1px solid #2a2a4e;
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 0.75rem;
}
.section-header {
    font-family: 'Syne', sans-serif; font-size: 1.6rem; font-weight: 700;
    color: #e0e0f5; margin-bottom: 0.25rem;
}
.section-sub { color: #8888aa; font-size: 0.92rem; margin-bottom: 1.5rem; }

.pred-bar-container { margin-bottom: 0.5rem; }
.pred-bar-label {
    display: flex; justify-content: space-between;
    font-size: 0.84rem; color: #ccccee; margin-bottom: 0.2rem;
}
.pred-bar-bg { background: #2a2a4a; border-radius: 6px; height: 10px; overflow: hidden; }
.pred-bar-fill { height: 100%; border-radius: 6px; transition: width 0.4s ease; }

.det-badge {
    display: inline-block; padding: 0.2rem 0.6rem; border-radius: 20px;
    font-size: 0.78rem; font-weight: 600; margin: 0.15rem; color: white;
}
.status-ok  { color: #06d6a0; background: rgba(6,214,160,0.12); padding: 0.2rem 0.7rem; border-radius: 20px; font-size: 0.8rem; }
.status-warn{ color: #f9c74f; background: rgba(249,199,79,0.12);  padding: 0.2rem 0.7rem; border-radius: 20px; font-size: 0.8rem; }
.status-bad { color: #ff7b7b; background: rgba(255,123,123,0.12); padding: 0.2rem 0.7rem; border-radius: 20px; font-size: 0.8rem; }

.small-note { color: #7f86b2; font-size: 0.82rem; }
.training-chip {
    display: inline-block; background: #252545; border: 1px solid #3a3a6a;
    border-radius: 8px; padding: 0.3rem 0.75rem; font-size: 0.8rem; color: #aaaacc;
    margin: 0.2rem 0.2rem 0.2rem 0;
}
hr { border-color: #2a2a4a !important; }
.stButton > button {
    background: linear-gradient(135deg, #6c63ff, #48cae4);
    color: white !important; border: none !important;
    border-radius: 8px; font-weight: 600; padding: 0.5rem 1.5rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1rem 0 0.5rem">
      <svg width="44" height="44" viewBox="0 0 44 44" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="22" cy="22" r="21" stroke="#6c63ff" stroke-width="2"/>
        <path d="M12 22 C12 16, 17 11, 22 11 C27 11, 32 16, 32 22"
              stroke="#48cae4" stroke-width="2.5" stroke-linecap="round" fill="none"/>
        <circle cx="22" cy="22" r="5" fill="#6c63ff"/>
        <circle cx="22" cy="22" r="2.5" fill="#48cae4"/>
        <path d="M22 27 L22 33" stroke="#6c63ff" stroke-width="2" stroke-linecap="round"/>
        <path d="M16 30 L22 33 L28 30" stroke="#6c63ff" stroke-width="1.5"
              stroke-linecap="round" stroke-linejoin="round" fill="none"/>
      </svg>
      <div style="font-family:Syne,sans-serif;font-size:1.1rem;font-weight:800;margin-top:0.4rem;
                  background:linear-gradient(135deg,#6c63ff,#48cae4);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        SmartVision AI
      </div>
      <div style="font-size:0.7rem;color:#5555aa;margin-top:0.1rem;">
        Multi-Class Object Intelligence
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<hr style="margin:0.75rem 0;border-color:#2a2a4a">', unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        ["🏠 Home", "🔍 Classification", "📦 Object Detection",
         "📊 Model Performance", "🏋️ Training Details", "ℹ️ About"],
        label_visibility="visible",
    )
    page = page.split(" ", 1)[1]  # strip emoji

    st.markdown('<hr style="margin:0.75rem 0;border-color:#2a2a4a">', unsafe_allow_html=True)

    # YOLO status
    status = model_status()
    if status["exists"]:
        st.markdown('<span class="status-ok">✔ YOLO weights found</span>', unsafe_allow_html=True)
        st.caption(status["resolved_path"])
    else:
        st.markdown('<span class="status-bad">✘ YOLO weights missing</span>', unsafe_allow_html=True)
        st.caption("Put best.pt in one of the expected paths or set SMARTVISION_YOLO_PATH")

    with st.expander("🔧 YOLO debug", expanded=not status["exists"]):
        st.write("Working dir:", status["cwd"])
        st.write("Resolved path:", status["resolved_path"] or "None")
        st.write("Candidate paths:")
        for p in status["candidates"]:
            st.code(p)

    st.markdown('<hr style="margin:0.75rem 0;border-color:#2a2a4a">', unsafe_allow_html=True)

    # CNN model availability
    st.markdown('<div style="font-size:0.78rem;color:#5555aa;margin-bottom:0.4rem;">CNN MODEL FILES</div>',
                unsafe_allow_html=True)
    for mname, cfg in MODEL_CONFIGS.items():
        path = resolve_model_path(cfg["paths"])
        dot = "🟢" if path else "🔴"
        st.markdown(f'<div style="font-size:0.78rem;color:#9999bb;">{dot} {mname}</div>',
                    unsafe_allow_html=True)

    st.markdown('<hr style="margin:0.75rem 0;border-color:#2a2a4a">', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:0.72rem;color:#4444aa;text-align:center;">'
        'SmartVision AI v2.0 · 26 Classes · 4 Models</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: HOME
# ─────────────────────────────────────────────────────────────────────────────
if page == "Home":
    col_hero, col_img = st.columns([3, 2], gap="large")

    with col_hero:
        st.markdown('<div class="hero-title">SmartVision AI</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-sub">Intelligent multi-class object classification and detection '
            'powered by four CNN classifiers trained on 26 selected COCO categories.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        for col, val, lbl in [
            (c1, "26", "Object Classes"),
            (c2, "4", "CNN Models"),
            (c3, "61.15%", "Best Test Acc"),
        ]:
            with col:
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="metric-value">{val}</div>'
                    f'<div class="metric-label">{lbl}</div></div>',
                    unsafe_allow_html=True,
                )

    with col_img:
        icons = ["✈️","🛏️","🪑","🚲","🐦","🍾","🥣","🚌","🎂","🚗",
                 "🐱","🪑","🛋️","🐄","☕","🐶","🐘","🐴","🏍️","🧍",
                 "🍕","🌿","🛑","🚦","🚂","🚚"]
        grid_html = '<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin-top:2rem;">'
        for icon, name in zip(icons, CLASS_NAMES):
            grid_html += (
                f'<div style="background:#1e1e3a;border:1px solid #2a2a4e;border-radius:10px;'
                f'padding:0.6rem;text-align:center;">'
                f'<div style="font-size:1.4rem;">{icon}</div>'
                f'<div style="font-size:0.6rem;color:#6666aa;margin-top:0.2rem;">{name}</div></div>'
            )
        grid_html += "</div>"
        st.markdown(grid_html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<hr>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">What SmartVision Can Do</div>', unsafe_allow_html=True)

    fa, fb, fc, fd = st.columns(4)
    features = [
        ("🔍", "Image Classification",
         "Upload any image and classify it across 26 classes using 4 different CNN models."),
        ("📦", "Object Detection",
         "Detect and localise multiple objects in a single image using a fine-tuned YOLO model."),
        ("⚖️", "Model Comparison",
         "Compare CNN architectures side-by-side with confidence breakdowns and summaries."),
        ("📊", "Performance Analytics",
         "Explore validation accuracy, parameter counts, and training curves per model."),
    ]
    for col, (icon, title, desc) in zip([fa, fb, fc, fd], features):
        with col:
            st.markdown(
                f'<div class="model-card" style="text-align:center;">'
                f'<div style="font-size:2rem;margin-bottom:0.5rem;">{icon}</div>'
                f'<div style="font-weight:600;color:#e0e0f5;margin-bottom:0.4rem;">{title}</div>'
                f'<div style="font-size:0.82rem;color:#8888aa;">{desc}</div></div>',
                unsafe_allow_html=True,
            )

    # Dataset info
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header" style="font-size:1.2rem;">Dataset & Training Setup</div>',
                unsafe_allow_html=True)
    da, db, dc = st.columns(3)
    with da:
        st.markdown(
            '<div class="model-card">'
            '<div style="font-weight:700;color:#e0e0f5;margin-bottom:0.5rem;">📂 Dataset</div>'
            '<div style="color:#aaaacc;font-size:0.88rem;line-height:1.7;">'
            '• Source: COCO (via HuggingFace streaming)<br>'
            '• 26 selected categories<br>'
            '• 150–200 images per class<br>'
            '• Bounding-box crops with 20% padding<br>'
            '• Split: 70% train / 15% val / 15% test<br>'
            '• Minimum bbox side: 48 px'
            '</div></div>',
            unsafe_allow_html=True,
        )
    with db:
        st.markdown(
            '<div class="model-card">'
            '<div style="font-weight:700;color:#e0e0f5;margin-bottom:0.5rem;">⚙️ Training Strategy</div>'
            '<div style="color:#aaaacc;font-size:0.88rem;line-height:1.7;">'
            '• Two-phase transfer learning<br>'
            '• Phase 1: Frozen backbone → train head<br>'
            '• Phase 2: Unfreeze top layers, fine-tune<br>'
            '• EarlyStopping + ReduceLROnPlateau<br>'
            '• ModelCheckpoint (val_accuracy)<br>'
            '• Label smoothing = 0.1<br>'
            '• Class-weighted loss'
            '</div></div>',
            unsafe_allow_html=True,
        )
    with dc:
        st.markdown(
            '<div class="model-card">'
            '<div style="font-weight:700;color:#e0e0f5;margin-bottom:0.5rem;">🏗️ Model Head</div>'
            '<div style="color:#aaaacc;font-size:0.88rem;line-height:1.7;">'
            '• GlobalAveragePooling2D<br>'
            '• BatchNormalization<br>'
            '• Dense(256, activation="relu")<br>'
            '• L2 regularisation (λ=1e-4)<br>'
            '• Dropout(0.4)<br>'
            '• Dense(26, activation="softmax")<br>'
            '• Metrics: Accuracy + Top-3 Accuracy'
            '</div></div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Classification":
    st.markdown('<div class="section-header">Object Classification</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Upload an image and run it through one or more CNN models '
        'to get class predictions with confidence scores. '
        'Each model uses its own backbone-specific <code>preprocess_input</code>.</div>',
        unsafe_allow_html=True,
    )

    col_upload, col_settings = st.columns([2, 1])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
        )
    with col_settings:
        selected_models = st.multiselect(
            "Select models", list(MODEL_CONFIGS.keys()),
            default=list(MODEL_CONFIGS.keys()),
        )
        top_k = st.slider("Top-K predictions", 3, 10, 5)

    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert("RGB")
        col_img_disp, col_results = st.columns([1, 2], gap="large")

        with col_img_disp:
            st.image(img, caption=f"Uploaded: {uploaded_file.name}", use_container_width=True)
            st.markdown(
                f'<div class="small-note">Size: {img.size[0]}×{img.size[1]} px</div>',
                unsafe_allow_html=True,
            )

        with col_results:
            if not selected_models:
                st.warning("Please select at least one model.")
            else:
                for model_name in selected_models:
                    cfg = MODEL_CONFIGS[model_name]
                    with st.spinner(f"Running {model_name}…"):
                        probs, err, is_simulated = predict_with_model(img, model_name)

                    sim_badge = (
                        '<span class="status-warn">⚠ Simulated — model not loaded</span>'
                        if is_simulated else
                        '<span class="status-ok">✔ Model loaded</span>'
                    )
                    st.markdown(
                        f'<div class="model-card">'
                        f'<div style="display:flex;justify-content:space-between;'
                        f'align-items:center;margin-bottom:0.75rem;">'
                        f'<span style="font-weight:700;color:{cfg["color"]};">'
                        f'{cfg["icon"]} {model_name}</span>'
                        f'{sim_badge}</div>',
                        unsafe_allow_html=True,
                    )
                    if err:
                        st.caption(f"ℹ️ {err}")

                    top_indices = np.argsort(probs)[::-1][:top_k]
                    for idx in top_indices:
                        cls_name = CLASS_NAMES[idx]
                        prob = float(probs[idx])
                        st.markdown(
                            f'<div class="pred-bar-container">'
                            f'<div class="pred-bar-label">'
                            f'<span>{cls_name}</span>'
                            f'<span style="font-weight:600;color:{cfg["color"]};">'
                            f'{prob:.1%}</span></div>'
                            f'<div class="pred-bar-bg">'
                            f'<div class="pred-bar-fill" '
                            f'style="width:{int(prob*100)}%;background:{cfg["color"]};"></div>'
                            f'</div></div>',
                            unsafe_allow_html=True,
                        )
                    st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("📁 Upload an image above to start classifying.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: OBJECT DETECTION
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Object Detection":
    st.markdown('<div class="section-header">Object Detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Detect and localise multiple objects in a single image '
        'using YOLO trained on the same 26 COCO classes. '
        'Bounding boxes, labels, and confidence scores are rendered on the image.</div>',
        unsafe_allow_html=True,
    )

    status = model_status()
    if status["exists"]:
        st.markdown('<span class="status-ok">✔ YOLO model found</span>', unsafe_allow_html=True)
        st.caption(status["resolved_path"])
    else:
        st.markdown(
            '<span class="status-warn">⚠ YOLO weights missing — using simulated detections for demo</span>',
            unsafe_allow_html=True,
        )
        st.caption("Set SMARTVISION_YOLO_PATH or place best.pt in a candidate path (see sidebar).")

    st.markdown("<br>", unsafe_allow_html=True)
    col_up, col_conf = st.columns([3, 1])
    with col_up:
        det_file = st.file_uploader(
            "Upload image for detection",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
            key="det_uploader",
        )
    with col_conf:
        conf_thresh = st.slider("Confidence threshold", 0.10, 0.95, 0.25, 0.05)

    if det_file is not None:
        img_det = Image.open(det_file).convert("RGB")
        with st.spinner("Running detection…"):
            detections, is_sim, err = run_yolo_detection(img_det)
        detections = [d for d in detections if d["confidence"] >= conf_thresh]

        if err and is_sim:
            st.warning(f"YOLO fallback reason: {err}")

        col_orig, col_annotated = st.columns(2)
        with col_orig:
            st.markdown("**Original**")
            st.image(img_det, use_container_width=True)
        with col_annotated:
            sim_note = ' <span class="status-warn">Simulated</span>' if is_sim else ""
            st.markdown(f"**Detections**{sim_note}", unsafe_allow_html=True)
            annotated = draw_detections(img_det, detections)
            st.image(annotated, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if detections:
            st.markdown(
                f'<div class="section-header" style="font-size:1.1rem;">'
                f'Detected Objects ({len(detections)})</div>',
                unsafe_allow_html=True,
            )
            class_counts = {}
            for d in detections:
                class_counts[d["class"]] = class_counts.get(d["class"], 0) + 1
            COLORS = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6",
                      "#1abc9c","#e67e22","#e91e63","#00bcd4","#ff5722"]
            badge_html = ""
            for i, (cls, cnt) in enumerate(class_counts.items()):
                badge_html += (
                    f'<span class="det-badge" '
                    f'style="background-color:{COLORS[i % len(COLORS)]};">'
                    f'{cls} {cnt}</span>'
                )
            st.markdown(badge_html, unsafe_allow_html=True)

            import pandas as pd
            det_df = pd.DataFrame([{
                "Class": d["class"],
                "Confidence": f'{d["confidence"]:.1%}',
                "Bounding Box": f'{d["box"][0]},{d["box"][1]},{d["box"][2]},{d["box"][3]}',
                "Area (px²)": (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]),
            } for d in sorted(detections, key=lambda x: x["confidence"], reverse=True)])
            st.dataframe(det_df, use_container_width=True, hide_index=True)
        else:
            st.info("No objects detected above the confidence threshold. Try lowering the threshold.")
    else:
        st.info("📁 Upload an image above to run object detection.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Model Performance":
    st.markdown('<div class="section-header">Model Performance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Accuracy metrics and parameter counts for all four '
        'classification models trained on the 26-class COCO subset.</div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(4)
    for col, (name, cfg) in zip(cols, MODEL_CONFIGS.items()):
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div style="font-size:1.5rem;margin-bottom:0.3rem;">{cfg["icon"]}</div>'
                f'<div style="font-weight:700;color:{cfg["color"]};font-size:1.05rem;">{name}</div>'
                f'<div class="metric-value" style="font-size:1.6rem;">{cfg["val_acc"]}%</div>'
                f'<div class="metric-label">Val Accuracy</div>'
                f'<div style="margin-top:0.5rem;font-size:0.8rem;color:#8888aa;">'
                f'Test: {cfg["test_acc"]}% &nbsp;|&nbsp; Params: {cfg["params"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    import pandas as pd
    compare_df = pd.DataFrame({
        "Model": list(MODEL_CONFIGS.keys()),
        "Best Val Acc (%)": [cfg["val_acc"] for cfg in MODEL_CONFIGS.values()],
        "Test Accuracy (%)": [cfg["test_acc"] for cfg in MODEL_CONFIGS.values()],
        "Total Params": [cfg["params"] for cfg in MODEL_CONFIGS.values()],
        "Trainable Params": [cfg["trainable_params"] for cfg in MODEL_CONFIGS.values()],
        "Input Size": [cfg["input_size"] for cfg in MODEL_CONFIGS.values()],
        "Notes": [
            "Phase 2 error (IO closed file); Phase 1 best val=56.71%" if name == "ResNet50"
            else "Test acc from confusion matrix (58.11%)" if name == "VGG16"
            else "BELOW TARGET — Step 11 explicit: 56.50%"  if name == "MobileNetV2"
            else "PASS — explicit Step 11 output"
            for name in MODEL_CONFIGS.keys()
        ],
    }).set_index("Model")

    st.markdown("### Accuracy Table")
    st.dataframe(compare_df, use_container_width=True)

    numeric_models = list(MODEL_CONFIGS.keys())
    chart_data = pd.DataFrame({
        "Best Val Acc (%)": [MODEL_CONFIGS[m]["val_acc"] for m in numeric_models],
        "Test Accuracy (%)": [MODEL_CONFIGS[m]["test_acc"] for m in numeric_models],
    }, index=numeric_models)

    st.markdown("### Accuracy Comparison")
    st.bar_chart(chart_data, use_container_width=True)

    # Per-model description cards
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Architecture Details")
    for name, cfg in MODEL_CONFIGS.items():
        st.markdown(
            f'<div class="model-card">'
            f'<div style="font-size:1.05rem;font-weight:700;color:{cfg["color"]};">'
            f'{cfg["icon"]} {name}</div>'
            f'<div style="color:#aaaacc;font-size:0.88rem;margin-top:0.5rem;">{cfg["desc"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: TRAINING DETAILS  (new — direct from notebooks)
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Training Details":
    st.markdown('<div class="section-header">Training Details</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Exact hyper-parameters and callbacks used in each notebook.</div>',
        unsafe_allow_html=True,
    )

    selected_model = st.selectbox("Select model to inspect", list(MODEL_CONFIGS.keys()))
    cfg = MODEL_CONFIGS[selected_model]

    cola, colb = st.columns(2)
    with cola:
        st.markdown(
            f'<div class="model-card">'
            f'<div style="font-weight:700;color:{cfg["color"]};font-size:1.1rem;margin-bottom:0.75rem;">'
            f'{cfg["icon"]} {selected_model}</div>'
            f'<div style="color:#aaaacc;font-size:0.88rem;">{cfg["desc"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        chips = {
            "Input": cfg["input_size"],
            "Total Params": cfg["params"],
            "Trainable (head)": cfg["trainable_params"],
            "Val Acc": f'{cfg["val_acc"]}%',
            "Test Acc": f'{cfg["test_acc"]}%',
        }
        chip_html = "".join(
            f'<span class="training-chip"><b>{k}:</b> {v}</span>'
            for k, v in chips.items()
        )
        st.markdown(chip_html, unsafe_allow_html=True)

    with colb:
        st.markdown(
            '<div class="model-card">'
            '<div style="font-weight:700;color:#e0e0f5;margin-bottom:0.75rem;">Training Hyper-parameters</div>'
            '<table style="width:100%;font-size:0.84rem;color:#aaaacc;border-collapse:collapse;">'
            '<tr style="border-bottom:1px solid #2a2a4e;">'
            '<th style="text-align:left;padding:0.3rem 0;color:#8888aa;">Parameter</th>'
            '<th style="text-align:left;padding:0.3rem 0;color:#8888aa;">Value</th></tr>'
            + "".join(
                f'<tr style="border-bottom:1px solid #1e1e3a;">'
                f'<td style="padding:0.3rem 0;">{k}</td>'
                f'<td style="padding:0.3rem 0;">{v}</td></tr>'
                for k, v in [
                    ("Phases", cfg["phases"]),
                    ("Phase 1 epochs", cfg["phase1_epochs"]),
                    ("Phase 2 epochs", cfg["phase2_epochs"]),
                    ("Phase 2 layers", cfg["phase2_layers"]),
                    ("Optimizer P1", cfg["optimizer_p1"]),
                    ("Optimizer P2", cfg["optimizer_p2"]),
                    ("Loss", cfg["loss"]),
                    ("Batch size", "32 (16 for EfficientNetB0)"),
                    ("L2 reg (Dense)", "1e-4"),
                    ("Dropout", "0.4"),
                    ("Label smoothing", "0.1"),
                    ("EarlyStopping patience", "5 (P1) / 7 (P2)"),
                    ("ReduceLROnPlateau factor", "0.5 (P1) / 0.3 (P2)"),
                    ("Target accuracy", ">60%"),
                    ("Metrics", "Accuracy + Top-3 Acc"),
                ]
            )
            + '</table></div>',
            unsafe_allow_html=True,
        )

    # Data augmentation details from notebooks
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Data Augmentation (Phase 1 training)")
    aug_a, aug_b = st.columns(2)
    with aug_a:
        st.markdown(
            '<div class="model-card">'
            '<div style="font-weight:700;color:#e0e0f5;margin-bottom:0.5rem;">Augmentation pipeline</div>'
            '<div style="color:#aaaacc;font-size:0.88rem;line-height:1.9;">'
            '• <code>tf.image.random_flip_left_right</code><br>'
            '• <code>tf.image.random_brightness(delta=0.2)</code><br>'
            '• <code>tf.image.random_contrast(0.8, 1.2)</code><br>'
            '• <code>tf.image.random_saturation(0.8, 1.2)</code>'
            '</div></div>',
            unsafe_allow_html=True,
        )
    with aug_b:
        st.markdown(
            '<div class="model-card">'
            '<div style="font-weight:700;color:#e0e0f5;margin-bottom:0.5rem;">Pipeline config</div>'
            '<div style="color:#aaaacc;font-size:0.88rem;line-height:1.9;">'
            '• AUTOTUNE parallelism<br>'
            '• Shuffle (seed=42) before augment<br>'
            '• drop_remainder=True for train<br>'
            '• No augmentation on val/test sets<br>'
            '• Each backbone uses its own <code>preprocess_input</code>'
            '</div></div>',
            unsafe_allow_html=True,
        )

    # Model architecture from notebooks
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Classification Head Architecture")
    st.code(
        f"""# {selected_model} model head (identical across all 4 models)
inputs = keras.Input(shape=(224, 224, 3))
x = {selected_model}_backbone(inputs, training=False)   # backbone frozen in Phase 1
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation="relu",
                 kernel_regularizer=keras.regularizers.l2(1e-4))(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(26, activation="softmax")(x)
model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam({cfg['optimizer_p1'].split('(')[1].split(')')[0]}),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy",
             keras.metrics.TopKCategoricalAccuracy(k=3, name="top3acc")],
)""",
        language="python",
    )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ABOUT
# ─────────────────────────────────────────────────────────────────────────────
elif page == "About":
    st.markdown('<div class="section-header">About SmartVision AI</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([2, 1], gap="large")
    with col_left:
        st.markdown(
            '<div class="model-card">'
            '<div style="font-weight:700;font-size:1.1rem;color:#e0e0f5;margin-bottom:0.75rem;">'
            'Project Overview</div>'
            '<div style="color:#aaaacc;line-height:1.7;">'
            '<b>SmartVision AI</b> is a multi-class object classification and detection system '
            'built around 26 selected COCO categories, four CNN classifiers '
            '(VGG16, ResNet50, MobileNetV2, EfficientNetB0), and a YOLOv8 detector.<br><br>'
            'All four classifiers share the same two-phase transfer-learning recipe: '
            'head-only training followed by top-layer fine-tuning. '
            'Training data is streamed from the COCO dataset via HuggingFace and '
            'saved as bounding-box-cropped JPEG images at 224×224.'
            '</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="model-card">'
            '<div style="font-weight:700;font-size:1.1rem;color:#e0e0f5;margin-bottom:0.75rem;">'
            'App v2.0 Changes</div>'
            '<div style="color:#aaaacc;line-height:1.7;font-size:0.92rem;">'
            '<b>1.</b> Class order now matches training (alphabetically sorted).<br>'
            '<b>2.</b> Model paths aligned with notebook <code>ModelCheckpoint</code> outputs.<br>'
            '<b>3.</b> YOLO class names overridden with canonical 26-class mapping.<br>'
            '<b>4.</b> Architecture details + hyperparameters pulled directly from notebooks.<br>'
            '<b>5.</b> New "Training Details" page with per-model hyper-parameter table.<br>'
            '<b>6.</b> CNN model file availability shown in sidebar.<br>'
            '<b>7.</b> Each backbone uses its own <code>preprocess_input</code> (not a generic rescaler).<br>'
            '<b>8.</b> EfficientNetB0 phase-2 LR corrected to 5e-5 (notebook value).'
            '</div></div>',
            unsafe_allow_html=True,
        )
    with col_right:
        stats = [
            ("26", "Object Classes"),
            ("4", "CNN Models"),
            ("61.15%", "Best Test Accuracy"),
            ("YOLOv8", "Detection Model"),
            ("224×224", "Classifier Input"),
            ("~4,500", "Training Images"),
        ]
        for val, label in stats:
            st.markdown(
                f'<div class="metric-card" style="margin-bottom:0.5rem;">'
                f'<div class="metric-value" style="font-size:1.4rem;">{val}</div>'
                f'<div class="metric-label">{label}</div></div>',
                unsafe_allow_html=True,
            )
