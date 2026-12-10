"""
AI Building Damage Assessment System
====================================
Streamlit dashboard around a ResNet50 (PyTorch) building-damage classifier,
with Grad-CAM explainability on ``model.layer4[-1]``.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import io
import threading
from pathlib import Path
from string import Template

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from torchvision import models

# =============================================================================
# 1. CONFIGURATION  (everything you may want to tweak lives here)
# =============================================================================

APP_TITLE = "AI Building Damage Assessment"
BASE_DIR = Path(__file__).resolve().parent

# The checkpoint is looked up in these places, in order.
CHECKPOINT_CANDIDATES = [
    BASE_DIR / "Transfer learning" / "models" / "resnet50_best.pth",
    BASE_DIR / "models" / "resnet50_best.pth",
    BASE_DIR / "resnet50_best.pth",
]
SAMPLE_DIR = BASE_DIR / "sample_images"

# Palette
NAVY, TEAL, LAVENDER, CORAL, OFFWHITE = "#101827", "#27D7C4", "#A99BFF", "#FF806B", "#F4F6FA"

# ---- Single place to edit class display names -------------------------------
# Keys are the ORIGINAL class names stored in the checkpoint ("classes").
# Model indices are never touched; only what the user SEES is changed here.
CLASS_CONFIG = {
    "MINOR": {
        "label": "Minor / No Damage",
        "color": TEAL,
        "description": "The building shows little or no visible damage.",
    },
    "MAJOR": {
        "label": "Major Flood Damage",
        "color": LAVENDER,
        "description": "The building shows significant damage consistent with flooding.",
    },
    "DESTROYED": {
        "label": "Damaged",
        "color": CORAL,
        "description": "The building shows severe visible damage.",
    },
}
# Order in which classes are listed in the UI (does not affect the model).
DISPLAY_ORDER = ["MINOR", "MAJOR", "DESTROYED"]
FALLBACK_COLOR = "#8FA3BF"
LOW_CONFIDENCE_THRESHOLD = 0.70  # UI hint only, not a model metric

# Preprocessing: exactly what the training notebook used for validation/test
# (``weights.transforms()`` of ResNet50_Weights.DEFAULT).
WEIGHTS = models.ResNet50_Weights.DEFAULT
PREPROCESS = WEIGHTS.transforms()
CROP_SIZE = int(PREPROCESS.crop_size[0])      # 224
RESIZE_SIZE = int(PREPROCESS.resize_size[0])  # 232

MAX_DISPLAY_SIDE = 1024   # display copy only; the model sees the full image
MIN_IMAGE_SIDE = 32
_GRADCAM_LOCK = threading.Lock()


def class_info(name: str) -> dict:
    """Display info for an original class name (safe fallback for unknown names)."""
    return CLASS_CONFIG.get(
        name,
        {"label": name.title(), "color": FALLBACK_COLOR, "description": "Predicted category."},
    )


# =============================================================================
# 2. MODEL LOADING
# =============================================================================

def find_checkpoint() -> Path | None:
    for path in CHECKPOINT_CANDIDATES:
        if path.is_file():
            return path
    return None


def build_model(num_classes: int) -> nn.Module:
    """Same architecture as the notebook: ResNet50 with a new `fc` head."""
    model = models.resnet50(weights=None)  # weights come from the checkpoint
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@st.cache_resource(show_spinner=False)
def load_model(checkpoint_path: str) -> dict:
    """Load the trained checkpoint once and keep it in memory."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    for key in ("model_state_dict", "classes"):
        if key not in checkpoint:
            raise KeyError(f"Checkpoint is missing the '{key}' field.")

    classes = list(checkpoint["classes"])  # index i == model output i
    model = build_model(len(classes))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    for param in model.parameters():  # inference only; Grad-CAM uses the input's graph
        param.requires_grad_(False)

    return {
        "model": model,
        "classes": classes,
        "val_macro_f1": checkpoint.get("val_macro_f1"),
        "device": device,
    }


# =============================================================================
# 3. IMAGE HANDLING, INFERENCE, GRAD-CAM
# =============================================================================

def read_image(data: bytes) -> Image.Image:
    """Decode bytes into an RGB PIL image or raise ValueError with a friendly message."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        raise ValueError("This file could not be read as an image. Please upload a valid JPG or PNG.")
    img = ImageOps.exif_transpose(img).convert("RGB")
    if min(img.size) < MIN_IMAGE_SIDE:
        raise ValueError(f"The image is too small ({img.width}×{img.height}px). Please use a larger photo.")
    return img


@torch.no_grad()
def predict(bundle: dict, image: Image.Image) -> tuple[torch.Tensor, np.ndarray]:
    """Normal inference. Returns (input tensor, probabilities over classes)."""
    tensor = PREPROCESS(image).unsqueeze(0).to(bundle["device"])
    logits = bundle["model"](tensor)
    probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    return tensor, probs


def compute_gradcam(bundle: dict, tensor: torch.Tensor, class_idx: int) -> np.ndarray:
    """
    Grad-CAM for ``class_idx`` on the last convolutional block (model.layer4[-1]).
    Hooks are attached only for this call and always removed afterwards, so
    normal inference is never affected. Returns a (224, 224) map in [0, 1].
    """
    model = bundle["model"]
    layer = model.layer4[-1]
    store: dict[str, torch.Tensor] = {}

    def forward_hook(_module, _inputs, output):
        store["activations"] = output
        output.register_hook(lambda grad: store.__setitem__("gradients", grad))

    with _GRADCAM_LOCK:
        handle = layer.register_forward_hook(forward_hook)
        try:
            with torch.enable_grad():
                x = tensor.clone().requires_grad_(True)
                logits = model(x)
                model.zero_grad(set_to_none=True)
                logits[0, class_idx].backward()
        finally:
            handle.remove()

    activations = store["activations"].detach()            # (1, 2048, 7, 7)
    gradients = store["gradients"].detach()                # (1, 2048, 7, 7)
    channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((channel_weights * activations).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(CROP_SIZE, CROP_SIZE), mode="bilinear", align_corners=False)
    cam = cam[0, 0].cpu().numpy()
    cam -= cam.min()
    peak = cam.max()
    return cam / peak if peak > 0 else np.zeros_like(cam)


def analyze(bundle: dict, image: Image.Image) -> dict:
    tensor, probs = predict(bundle, image)
    pred_idx = int(np.argmax(probs))
    cam = compute_gradcam(bundle, tensor, pred_idx)
    return {"probs": probs, "pred_idx": pred_idx, "cam": cam}


def downscale_for_display(image: Image.Image) -> Image.Image:
    scale = MAX_DISPLAY_SIDE / max(image.size)
    if scale >= 1:
        return image
    return image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)


def build_overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.5) -> Image.Image:
    """
    Overlay the heat-map on the uploaded image.
    The model only sees the centre crop of the resized image (resize 232 -> crop 224),
    so the heat-map is placed on exactly that region and the rest is dimmed.
    """
    w, h = image.size
    crop_px = CROP_SIZE * min(w, h) / RESIZE_SIZE  # crop side in original pixels
    left, top = round((w - crop_px) / 2), round((h - crop_px) / 2)
    right, bottom = min(w, left + round(crop_px)), min(h, top + round(crop_px))
    left, top = max(0, left), max(0, top)

    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
        (right - left, bottom - top), Image.BICUBIC
    )
    heat = colormaps["jet"](np.asarray(cam_img) / 255.0)[..., :3]

    base = np.asarray(image, dtype=np.float32) / 255.0
    out = base * 0.40                                           # dim unseen area
    region = base[top:bottom, left:right]
    out[top:bottom, left:right] = region * (1 - alpha) + heat * alpha

    result = Image.fromarray((out * 255).astype(np.uint8))
    ImageDraw.Draw(result).rectangle(
        [left, top, right - 1, bottom - 1], outline=TEAL, width=max(2, max(w, h) // 300)
    )
    return result


# =============================================================================
# 4. STYLING
# =============================================================================

CSS = Template("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root { --navy:$navy; --teal:$teal; --lav:$lav; --coral:$coral; --off:$off; }

html, body, [class*="stApp"] { font-family:'Inter','Segoe UI',system-ui,-apple-system,sans-serif; }
.stApp {
  background:
    radial-gradient(900px 500px at 8% -5%, rgba(39,215,196,.14), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(169,155,255,.15), transparent 55%),
    var(--navy);
}
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] { display:none !important; visibility:hidden; }
.block-container { max-width:1180px; padding:1.6rem 1.4rem 3rem; }
h1,h2,h3 { font-family:'Space Grotesk','Inter',sans-serif; }

/* ---------- hero ---------- */
.hero {
  display:flex; align-items:center; justify-content:space-between; gap:2rem; flex-wrap:wrap;
  padding:2.2rem 2.4rem; border-radius:28px; margin-bottom:1.6rem;
  background:linear-gradient(135deg, rgba(39,215,196,.10), rgba(169,155,255,.10) 60%, rgba(255,128,107,.06));
  border:1px solid rgba(244,246,250,.10); box-shadow:0 20px 60px rgba(0,0,0,.35);
}
.hero-left { display:flex; align-items:center; gap:1.4rem; min-width:260px; flex:1 1 420px; }
.hero-logo { flex:0 0 auto; width:84px; height:84px; border-radius:24px; display:grid; place-items:center;
  background:linear-gradient(145deg, rgba(39,215,196,.22), rgba(169,155,255,.22)); border:1px solid rgba(244,246,250,.14); }
.hero h1 { margin:0; font-size:2.35rem; line-height:1.1; font-weight:700; letter-spacing:-.02em; color:var(--off);
  padding:0; }
.hero h1 span { background:linear-gradient(90deg,var(--teal),var(--lav)); -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero p { margin:.55rem 0 0; color:rgba(244,246,250,.72); font-size:1.02rem; max-width:560px; line-height:1.55; }
.hero-right { display:flex; flex-direction:column; align-items:flex-end; gap:.6rem; }
.pill { display:inline-flex; align-items:center; gap:.55rem; padding:.5rem .95rem; border-radius:999px; font-size:.86rem; font-weight:600;
  background:rgba(39,215,196,.12); border:1px solid rgba(39,215,196,.40); color:var(--teal); }
.pill.muted { background:rgba(244,246,250,.06); border-color:rgba(244,246,250,.14); color:rgba(244,246,250,.75); font-weight:500; }
.pill .dot { width:9px; height:9px; border-radius:50%; background:var(--teal); box-shadow:0 0 0 0 rgba(39,215,196,.6); animation:pulse 2.4s infinite; }
@keyframes pulse { 70% { box-shadow:0 0 0 9px rgba(39,215,196,0);} 100% { box-shadow:0 0 0 0 rgba(39,215,196,0);} }

/* ---------- section headings ---------- */
.section-title { display:flex; align-items:center; gap:.7rem; margin:2.2rem 0 1rem; color:var(--off);
  font-family:'Space Grotesk',sans-serif; font-size:1.35rem; font-weight:600; }
.section-title .bar { width:5px; height:24px; border-radius:4px; background:linear-gradient(var(--teal),var(--lav)); }
.section-title.in-card { margin-top:0; color:var(--navy); }

/* ---------- upload card (dark glass) ---------- */
.st-key-upload_card { background:rgba(244,246,250,.04); border:1px solid rgba(244,246,250,.10); border-radius:26px;
  padding:1.6rem 1.6rem 1.4rem; box-shadow:0 16px 48px rgba(0,0,0,.30); }
[data-testid="stFileUploaderDropzone"] { border:2px dashed rgba(39,215,196,.55); border-radius:20px;
  background:rgba(39,215,196,.05); padding:1.6rem 1rem; transition:all .2s ease; }
[data-testid="stFileUploaderDropzone"]:hover { background:rgba(39,215,196,.10); border-color:var(--teal); }
[data-testid="stFileUploaderDropzone"] button { border-radius:999px; border:1px solid rgba(39,215,196,.6); color:var(--teal); background:transparent; }
[data-testid="stFileUploaderDropzone"] button:hover { background:rgba(39,215,196,.12); border-color:var(--teal); color:var(--teal); }
.hint { color:rgba(244,246,250,.60); font-size:.88rem; margin:.9rem 0 .4rem; }
.preview-empty { height:100%; min-height:260px; display:grid; place-items:center; text-align:center; padding:1.5rem;
  border-radius:20px; border:1px solid rgba(244,246,250,.08); background:rgba(244,246,250,.03); color:rgba(244,246,250,.55); }
.preview-meta { color:rgba(244,246,250,.60); font-size:.82rem; margin:.5rem 0 .9rem; }

[data-testid="stImage"] img { border-radius:16px; }

/* buttons */
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  width:100%; border:none; border-radius:14px; padding:.8rem 1rem; font-weight:700; font-size:1.02rem; color:var(--navy);
  background:linear-gradient(90deg,var(--teal),var(--lav)); box-shadow:0 10px 26px rgba(39,215,196,.28);
  transition:transform .15s ease, box-shadow .15s ease, filter .15s ease; }
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  transform:translateY(-2px); box-shadow:0 14px 32px rgba(39,215,196,.40); filter:brightness(1.05); color:var(--navy); }
.stButton > button[kind="primary"]:disabled, [data-testid="stBaseButton-primary"]:disabled { opacity:.45; box-shadow:none; transform:none; }
.stButton > button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
  border-radius:12px; border:1px solid rgba(244,246,250,.18); background:rgba(244,246,250,.05); color:var(--off); transition:all .15s ease; }
.stButton > button[kind="secondary"]:hover, [data-testid="stBaseButton-secondary"]:hover {
  border-color:var(--teal); color:var(--teal); background:rgba(39,215,196,.08); transform:translateY(-1px); }

/* ---------- light result cards ---------- */
.card { background:var(--off); color:var(--navy); border-radius:26px; padding:1.8rem; height:100%;
  box-shadow:0 18px 50px rgba(0,0,0,.30); border:1px solid rgba(255,255,255,.6); transition:transform .2s ease, box-shadow .2s ease; }
.card:hover { transform:translateY(-3px); box-shadow:0 24px 60px rgba(0,0,0,.38); }
.eyebrow { text-transform:uppercase; letter-spacing:.12em; font-size:.74rem; font-weight:700; color:#5B6478; }
.result-card { position:relative; overflow:hidden; min-height:330px; }
.result-card::before { content:""; position:absolute; inset:0 0 auto 0; height:8px; background:var(--accent); }
.result-card::after { content:""; position:absolute; right:-70px; top:-70px; width:220px; height:220px; border-radius:50%;
  background:radial-gradient(circle, var(--accent), transparent 68%); opacity:.22; }
.result-title { font-family:'Space Grotesk',sans-serif; font-size:2.45rem; line-height:1.1; font-weight:700; margin:.8rem 0 .5rem; letter-spacing:-.02em; color:var(--navy); }
.result-badge { display:inline-block; padding:.3rem .8rem; border-radius:999px; font-size:.78rem; font-weight:700; color:var(--navy); background:var(--accent); }
.result-desc { color:#46506A; font-size:1rem; line-height:1.55; margin-bottom:1.3rem; max-width:440px; }
.conf { display:flex; align-items:center; gap:1.2rem; }
.ring { --p:0; width:104px; height:104px; border-radius:50%; flex:0 0 auto; display:grid; place-items:center;
  background:conic-gradient(var(--accent) calc(var(--p) * 1%), #DCE1EC 0); }
.ring > div { width:80px; height:80px; border-radius:50%; background:var(--off); display:grid; place-items:center;
  font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.3rem; color:var(--navy); }
.conf-label { font-weight:700; font-size:1.05rem; color:var(--navy); }
.conf-sub { color:#5B6478; font-size:.9rem; margin-top:.15rem; }
.warn { margin-top:1rem; padding:.7rem .9rem; border-radius:12px; font-size:.88rem; color:#7A2E20; background:rgba(255,128,107,.16); border:1px solid rgba(255,128,107,.45); }

.prob-row { margin:1.15rem 0 1.35rem; }
.prob-row.dim { opacity:.62; }
.prob-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:.5rem; font-weight:600; color:var(--navy); }
.prob-name { display:flex; align-items:center; gap:.55rem; }
.prob-dot { width:12px; height:12px; border-radius:50%; }
.tag { font-size:.68rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; padding:.15rem .5rem; border-radius:999px; background:var(--navy); color:var(--off); }
.prob-val { font-family:'Space Grotesk',sans-serif; font-size:1.2rem; font-weight:700; }
.prob-track { height:16px; border-radius:999px; background:#DCE1EC; overflow:hidden; }
.prob-fill { height:100%; border-radius:999px; }
.prob-row.top .prob-fill { box-shadow:0 0 16px var(--c); }

/* ---------- Grad-CAM card ---------- */
.st-key-gradcam_card { background:var(--off); border-radius:26px; padding:1.8rem; box-shadow:0 18px 50px rgba(0,0,0,.30); }
.chip { display:inline-block; margin:.2rem 0 .7rem; padding:.3rem .8rem; border-radius:999px; font-size:.78rem; font-weight:700;
  letter-spacing:.05em; text-transform:uppercase; background:rgba(16,24,39,.08); color:var(--navy); }
.chip.accent { background:linear-gradient(90deg,var(--teal),var(--lav)); }
.legend { margin-top:1.4rem; }
.legend-bar { height:16px; border-radius:999px; box-shadow:inset 0 0 0 1px rgba(16,24,39,.12); }
.legend-scale { display:flex; justify-content:space-between; font-size:.82rem; font-weight:600; margin-top:.4rem; color:#46506A; }
.explain { margin-top:1.1rem; color:#46506A; line-height:1.6; font-size:.96rem; }
.explain b { color:var(--navy); }

/* ---------- info grid ---------- */
.info-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:1.1rem; }
.info-card { background:rgba(244,246,250,.05); border:1px solid rgba(244,246,250,.10); border-radius:22px; padding:1.4rem;
  color:rgba(244,246,250,.80); line-height:1.6; font-size:.94rem; transition:all .2s ease; }
.info-card:hover { border-color:rgba(39,215,196,.45); background:rgba(244,246,250,.07); transform:translateY(-2px); }
.info-card h4 { margin:.2rem 0 .6rem; font-family:'Space Grotesk',sans-serif; color:var(--off); font-size:1.08rem; font-weight:600; }
.info-icon { width:40px; height:40px; border-radius:12px; display:grid; place-items:center; background:linear-gradient(145deg, rgba(39,215,196,.22), rgba(169,155,255,.22)); }
.mini { display:flex; align-items:flex-start; gap:.55rem; margin:.45rem 0; }
.mini i { flex:0 0 auto; width:10px; height:10px; border-radius:50%; margin-top:.45rem; }
.mini.active { color:var(--off); font-weight:600; }
.disclaimer { margin-top:1.3rem; display:flex; gap:.9rem; align-items:flex-start; padding:1.1rem 1.3rem; border-radius:18px;
  background:rgba(255,128,107,.10); border:1px solid rgba(255,128,107,.45); color:rgba(244,246,250,.90); line-height:1.55; font-size:.94rem; }
.footer { text-align:center; margin-top:2.4rem; color:rgba(244,246,250,.45); font-size:.82rem; line-height:1.7; }

/* ---------- responsive ---------- */
@media (max-width: 720px) {
  .block-container { padding:1rem .8rem 2rem; }
  .hero { padding:1.4rem; border-radius:22px; } .hero h1 { font-size:1.65rem; }
  .hero-logo { width:62px; height:62px; border-radius:18px; } .hero-right { align-items:flex-start; }
  .result-title { font-size:1.8rem; } .card { padding:1.3rem; }
  .st-key-upload_card, .st-key-gradcam_card { padding:1.1rem; }
  .conf { flex-wrap:wrap; }
}
</style>
""")


def inject_css() -> None:
    st.markdown(
        CSS.substitute(navy=NAVY, teal=TEAL, lav=LAVENDER, coral=CORAL, off=OFFWHITE),
        unsafe_allow_html=True,
    )


def html(markup: str) -> None:
    """Render HTML without Markdown turning indented lines into code blocks."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def show_image(image: Image.Image) -> None:
    try:
        st.image(image, width="stretch")
    except TypeError:  # older Streamlit versions
        st.image(image, use_container_width=True)


# ---- icons (inline SVG, no external assets) --------------------------------
def _svg(paths: str, size: int = 22, color: str = TEAL) -> str:
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>'
    )


ICON_BUILDING = (
    '<path d="M4 21V6l8-3 8 3v15"/><path d="M9 21v-4h6v4"/><path d="M8 9h2M14 9h2M8 13h2M14 13h2"/>'
)
ICON_TARGET = '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r=".8" fill="currentColor"/>'
ICON_GAUGE = '<path d="M4 17a8 8 0 1 1 16 0"/><path d="M12 17l4-5"/><circle cx="12" cy="17" r="1"/>'
ICON_EYE = '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>'
ICON_SHIELD = '<path d="M12 3l8 3v6c0 4.5-3.2 8-8 9-4.8-1-8-4.5-8-9V6l8-3z"/><path d="M12 8v5M12 16h.01"/>'


# =============================================================================
# 5. UI SECTIONS
# =============================================================================

def fmt_pct(p: float) -> str:
    return "<0.1%" if 0 < p < 0.001 else f"{p * 100:.1f}%"


def render_hero(bundle: dict) -> None:
    device = "GPU" if bundle["device"].type == "cuda" else "CPU"
    html(f"""
    <div class="hero">
      <div class="hero-left">
        <div class="hero-logo">{_svg(ICON_BUILDING, 44)}</div>
        <div>
          <h1>AI Building <span>Damage Assessment</span></h1>
          <p>Upload a photo of a building and get an AI-powered damage category with confidence scores
             and a Grad-CAM view of what the model focused on.</p>
        </div>
      </div>
      <div class="hero-right">
        <span class="pill"><span class="dot"></span>AI Model Ready</span>
        <span class="pill muted">ResNet50 · Running on {device}</span>
      </div>
    </div>
    """)


def section_title(text: str) -> None:
    html(f'<div class="section-title"><span class="bar"></span>{text}</div>')


def list_samples() -> list[Path]:
    if not SAMPLE_DIR.is_dir():
        return []
    return sorted(p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def pick_sample(name: str) -> None:
    st.session_state.sample = name
    st.session_state.uploader_n += 1  # resets the uploader widget


def render_input_section(bundle: dict) -> None:
    """Upload / preview / analyze. Stores the result in st.session_state.result."""
    section_title("1 · Upload a building image")
    with st.container(key="upload_card"):
        left, right = st.columns([1.05, 1], gap="large")

        with left:
            uploaded = st.file_uploader(
                "Upload a building image",
                type=["jpg", "jpeg", "png"],
                key=f"uploader_{st.session_state.uploader_n}",
                label_visibility="collapsed",
            )
            html('<div class="hint">Drag &amp; drop a JPG or PNG above, or try one of the sample images:</div>')
            samples = list_samples()
            if samples:
                cols = st.columns(len(samples))
                for col, path in zip(cols, samples):
                    col.button(
                        path.stem.title(), key=f"sample_{path.stem}", width="stretch",
                        on_click=pick_sample, args=(path.name,),
                    )

        # Resolve the current image source
        data: bytes | None = None
        source_name = ""
        if uploaded is not None:
            st.session_state.sample = None
            data, source_name = uploaded.getvalue(), uploaded.name
        elif st.session_state.sample:
            path = SAMPLE_DIR / st.session_state.sample
            if path.is_file():
                data, source_name = path.read_bytes(), f"Sample · {path.stem.title()}"

        image = None
        error = None
        if data is not None:
            try:
                image = read_image(data)
            except ValueError as exc:
                error = str(exc)

        with right:
            if image is not None:
                show_image(downscale_for_display(image))
                html(f'<div class="preview-meta">{source_name} · {image.width}×{image.height}px</div>')
            elif error:
                st.error(error)
            else:
                html('<div class="preview-empty"><div>No image selected yet.<br>Your preview will appear here.</div></div>')

            clicked = st.button("Analyze Image", type="primary", disabled=image is None, key="analyze_btn")

            if clicked and image is not None:
                key = hashlib.sha1(data).hexdigest()
                try:
                    with st.spinner("Analyzing building image…"):
                        result = analyze(bundle, image)
                except Exception as exc:  # keep the UI alive on unexpected failures
                    st.error(f"Analysis failed: {exc}")
                else:
                    result.update(key=key, image=downscale_for_display(image))
                    st.session_state.result = result

        current_key = hashlib.sha1(data).hexdigest() if image is not None else None

    result = st.session_state.get("result")
    if result and current_key and result["key"] == current_key:
        render_results(bundle, result)


def render_results(bundle: dict, result: dict) -> None:
    classes: list[str] = bundle["classes"]
    probs: np.ndarray = result["probs"]
    pred_idx: int = result["pred_idx"]
    pred_name = classes[pred_idx]
    info = class_info(pred_name)
    confidence = float(probs[pred_idx])

    order = sorted(
        range(len(classes)),
        key=lambda i: DISPLAY_ORDER.index(classes[i]) if classes[i] in DISPLAY_ORDER else len(DISPLAY_ORDER) + i,
    )

    # ---------------- results ----------------
    section_title("2 · Prediction results")
    col_a, col_b = st.columns([1.05, 1], gap="large")

    warn = ""
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        warn = ('<div class="warn"><b>Lower confidence.</b> The model is less certain about this image; '
                'interpret the result with extra caution.</div>')

    with col_a:
        html(f"""
        <div class="card result-card" style="--accent:{info['color']}">
          <div class="eyebrow">Predicted damage category</div>
          <div class="result-title">{info['label']}</div>
          <div class="result-desc">{info['description']}</div>
          <div class="conf">
            <div class="ring" style="--p:{confidence * 100:.2f}"><div>{confidence * 100:.0f}%</div></div>
            <div>
              <div class="conf-label">Confidence {fmt_pct(confidence)}</div>
              <div class="conf-sub">Model probability for this class</div>
            </div>
          </div>
          {warn}
        </div>
        """)

    with col_b:
        rows = ""
        for i in order:
            ci = class_info(classes[i])
            p = float(probs[i])
            top = i == pred_idx
            width = max(p * 100, 0.8)
            rows += f"""
            <div class="prob-row {'top' if top else 'dim'}" style="--c:{ci['color']}">
              <div class="prob-head">
                <span class="prob-name"><i class="prob-dot" style="background:{ci['color']}"></i>{ci['label']}
                  {'<span class="tag">Predicted</span>' if top else ''}</span>
                <span class="prob-val">{fmt_pct(p)}</span>
              </div>
              <div class="prob-track"><div class="prob-fill" style="width:{width:.2f}%;background:{ci['color']}"></div></div>
            </div>"""
        html(f'<div class="card"><div class="eyebrow">Probability breakdown</div>{rows}</div>')

    # ---------------- Grad-CAM ----------------
    section_title("3 · Grad-CAM explainability")
    image: Image.Image = result["image"]
    overlay = build_overlay(image, result["cam"])
    stops = ",".join(
        "rgb({:.0f},{:.0f},{:.0f})".format(*(np.array(colormaps["jet"](t)[:3]) * 255))
        for t in np.linspace(0, 1, 9)
    )

    with st.container(key="gradcam_card"):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            html('<span class="chip">Original image</span>')
            show_image(image)
        with c2:
            html(f'<span class="chip accent">Grad-CAM · {info["label"]}</span>')
            show_image(overlay)
        html(f"""
        <div class="legend">
          <div class="eyebrow">Heat-map legend</div>
          <div class="legend-bar" style="background:linear-gradient(90deg,{stops});margin-top:.5rem"></div>
          <div class="legend-scale"><span>Low influence</span><span>Medium</span><span>High influence</span></div>
        </div>
        <div class="explain">
          <b>How to read it:</b> warm regions (red/yellow) mark the areas that contributed most to the model's
          prediction of <b>{info['label']}</b>; cool regions (blue) had little influence. The model analyses the
          centre crop of the image, shown as the bright area with the teal outline &mdash; dimmed borders were not
          seen by the model.
        </div>
        """)

    render_info(classes, pred_idx)


def render_info(classes: list[str], pred_idx: int) -> None:
    section_title("4 · Understanding the results")
    meanings = ""
    for i in sorted(range(len(classes)),
                    key=lambda i: DISPLAY_ORDER.index(classes[i]) if classes[i] in DISPLAY_ORDER else 99):
        ci = class_info(classes[i])
        active = "active" if i == pred_idx else ""
        meanings += (f'<div class="mini {active}"><i style="background:{ci["color"]}"></i>'
                     f'<span><b>{ci["label"]}</b> &mdash; {ci["description"]}</span></div>')

    html(f"""
    <div class="info-grid">
      <div class="info-card"><div class="info-icon">{_svg(ICON_TARGET)}</div>
        <h4>What the category means</h4>{meanings}</div>
      <div class="info-card"><div class="info-icon">{_svg(ICON_GAUGE)}</div>
        <h4>What confidence means</h4>
        The confidence is the probability the model assigns to its top category. A high value means the model is
        strongly leaning one way &mdash; it does not guarantee the answer is correct, especially for images that
        differ from the data the model was trained on.</div>
      <div class="info-card"><div class="info-icon">{_svg(ICON_EYE)}</div>
        <h4>Why Grad-CAM is useful</h4>
        Grad-CAM shows which parts of the image pushed the model toward its prediction. It helps you check whether
        the model is looking at the building itself or at something irrelevant, making results easier to trust or question.</div>
    </div>
    <div class="disclaimer">
      <div>{_svg(ICON_SHIELD, 26, CORAL)}</div>
      <div><b>Disclaimer.</b> AI predictions are decision-support estimates and must not replace professional
      structural inspections. Always have qualified engineers assess a building before making safety decisions.</div>
    </div>
    """)


def render_footer(bundle: dict) -> None:
    f1 = bundle.get("val_macro_f1")
    f1_txt = f" · Validation macro-F1 stored in checkpoint: {f1:.4f}" if isinstance(f1, (int, float)) else ""
    names = ", ".join(bundle["classes"])
    html(f"""
    <div class="footer">ResNet50 transfer-learning classifier · Classes (checkpoint order): {names}{f1_txt}<br>
    AI Building Damage Assessment System</div>
    """)


# =============================================================================
# 6. ENTRY POINT
# =============================================================================

def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🏢", layout="wide")
    inject_css()

    st.session_state.setdefault("uploader_n", 0)
    st.session_state.setdefault("sample", None)

    checkpoint = find_checkpoint()
    if checkpoint is None:
        searched = "\n".join(f"- `{p}`" for p in CHECKPOINT_CANDIDATES)
        st.error(
            "**Model file not found.** Place `resnet50_best.pth` in the `models/` folder "
            f"next to `app.py`. Looked in:\n\n{searched}"
        )
        st.stop()

    try:
        with st.spinner("Loading AI model…"):
            bundle = load_model(str(checkpoint))
    except Exception as exc:
        st.error(f"**The model could not be loaded.** {exc}")
        st.stop()

    render_hero(bundle)
    render_input_section(bundle)
    render_footer(bundle)


if __name__ == "__main__":
    main()
