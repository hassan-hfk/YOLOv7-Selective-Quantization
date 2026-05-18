"""
utils.py
========
Shared helpers for all pipeline steps.
Handles:
  - Config loading (path resolved relative to phase1/ folder, Windows safe)
  - YOLOv7 model loading with all required class registrations
  - Image loading
  - Quantization math helpers
"""

import os
import sys
import json
import yaml
import warnings
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
import torchvision.transforms as T

warnings.filterwarnings('ignore')

# ── resolve phase1/ root regardless of where script is called from ────────────
# Works on Windows and Linux, works whether you cd into scripts/ or phase1/
SCRIPTS_DIR = Path(__file__).resolve().parent
PHASE1_DIR  = SCRIPTS_DIR.parent

def load_config():
    cfg_path = PHASE1_DIR / 'config.yaml'
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"config.yaml not found at {cfg_path}\n"
            "Make sure you are running from the phase1/ folder or scripts/ folder."
        )
    with open(cfg_path) as f:
        return yaml.safe_load(f)

def resolve(cfg, key):
    """Resolve a config path relative to phase1/ directory"""
    return str(PHASE1_DIR / cfg[key])


# ── YOLOv7 model loading ──────────────────────────────────────────────────────

def add_yolov7_to_path(cfg):
    base = PHASE1_DIR / cfg['yolov7_repo_dir']

    # Try these locations in order — handles both direct and double-nested zips
    candidates = [
        base,                                    # phase1/yolov7-main/
        base / 'yolov7-main',                    # phase1/yolov7-main/yolov7-main/
        base / 'yolov7',                         # phase1/yolov7-main/yolov7/
        PHASE1_DIR / 'yolov7',                   # phase1/yolov7/
        PHASE1_DIR / 'yolov7-main',              # phase1/yolov7-main/ (fallback)
    ]

    yolov7_dir = None
    for candidate in candidates:
        if candidate.is_dir() and (candidate / 'models').is_dir():
            yolov7_dir = str(candidate)
            break

    if yolov7_dir is None:
        contents = sorted(p.name for p in PHASE1_DIR.iterdir()) if PHASE1_DIR.is_dir() else []
        raise FileNotFoundError(
            f"Cannot find yolov7 repo (need a folder containing 'models/').\n"
            f"Searched:\n" + "\n".join(f"  {c}" for c in candidates) +
            f"\n\nContents of phase1/ folder:\n" +
            "\n".join(f"  {n}" for n in contents) +
            f"\n\nFix: make sure yolov7-main/ is inside phase1/ and contains a models/ subfolder."
        )

    # Insert yolov7 at position 0 so its 'utils' package takes priority over ours
    # Also make sure scripts/ dir is NOT at position 0 — it would shadow yolov7's utils
    if yolov7_dir in sys.path:
        sys.path.remove(yolov7_dir)
    sys.path.insert(0, yolov7_dir)

    # Remove scripts dir from sys.path entirely while yolov7 is active
    # (prevents our pipeline_utils from shadowing yolov7's utils package)
    scripts_dir = str(SCRIPTS_DIR)
    if scripts_dir in sys.path:
        sys.path.remove(scripts_dir)

    return yolov7_dir


def load_model(cfg, device=None):
    """
    Load yolov7-tiny.pt correctly on Windows and Linux.
    Registers all YOLOv7 custom classes before loading so torch.load works.
    """
    if device is None:
        device = torch.device(cfg.get('device', 'cpu'))

    weights_path = resolve(cfg, 'weights_path')
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Weights not found: {weights_path}\n"
            "Download yolov7-tiny.pt and place it in the phase1/ folder.\n"
            "Download: https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt"
        )

    yolov7_dir = add_yolov7_to_path(cfg)

    # Import YOLOv7 classes BEFORE torch.load — pickle needs them registered
    # Use try/except per import so missing classes in some versions don't crash
    try:
        from models.yolo import Model, Detect, IDetect  # noqa: F401
    except ImportError as e:
        raise ImportError(
            f"Could not import YOLOv7 models: {e}\n"
            f"yolov7 path used: {yolov7_dir}"
        )

    # Import common layers — some may not exist in all versions, that's fine
    _common_classes = [
        'Conv', 'DWConv', 'Bottleneck', 'SPP', 'SPPF', 'Focus',
        'BottleneckCSP', 'C3', 'C3TR', 'CrossConv', 'C3x',
        'GhostConv', 'GhostBottleneck', 'Contract', 'Expand',
        'RepConv', 'MP', 'SP', 'NMS', 'AutoShape',
    ]
    import importlib
    common_mod = importlib.import_module('models.common')
    for cls in _common_classes:
        try:
            getattr(common_mod, cls)
        except AttributeError:
            pass  # Not all versions have all classes — that's fine

    # Import utils to make sure they're on sys.modules
    try:
        import utils.general   # noqa: F401
        import utils.torch_utils  # noqa: F401
    except ImportError:
        pass  # Optional — won't stop model loading

    ckpt  = torch.load(weights_path, map_location=device, weights_only=False)
    model = ckpt['model'].float()
    model.to(device).eval()
    return model


# ── image loading ─────────────────────────────────────────────────────────────

def load_images_tensor(image_dir, input_size):
    """Load images as stacked torch tensor [N, 3, H, W] normalized 0-1"""
    transform = T.Compose([T.Resize((input_size, input_size)), T.ToTensor()])
    images, names = [], []
    for fname in sorted(os.listdir(image_dir)):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            img = Image.open(os.path.join(image_dir, fname)).convert('RGB')
            images.append(transform(img))
            names.append(fname)
    if not images:
        raise RuntimeError(
            f"No images found in {image_dir}\n"
            "Copy images into the calibration_images/ folder."
        )
    print(f"  Loaded {len(images)} images: {names}")
    return torch.stack(images), names


def load_images_numpy(image_dir, input_size):
    """Load images as list of numpy arrays [H, W, C] float32 0-1 (for TFLite)"""
    images, names = [], []
    for fname in sorted(os.listdir(image_dir)):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            img = Image.open(os.path.join(image_dir, fname)).convert('RGB')
            img = img.resize((input_size, input_size))
            images.append(np.array(img, dtype=np.float32) / 255.0)
            names.append(fname)
    if not images:
        raise RuntimeError(f"No images found in {image_dir}")
    return images, names


# ── quantization helpers ──────────────────────────────────────────────────────

def fake_quantize(tensor, num_bits=8, eps=1e-8):
    """Symmetric fake quantization — simulate INT8 rounding on a tensor"""
    qmax  = (2 ** (num_bits - 1)) - 1
    scale = max(tensor.detach().abs().max().item() / qmax, eps)
    q     = torch.clamp(torch.round(tensor.detach() / scale), -qmax - 1, qmax)
    return (q * scale).to(tensor.dtype), float(scale)


def cosine_sim(a, b, eps=1e-8):
    a, b  = a.float().reshape(-1), b.float().reshape(-1)
    n     = min(a.numel(), b.numel())
    a, b  = a[:n], b[:n]
    denom = (torch.norm(a) * torch.norm(b)).item()
    return float(torch.dot(a, b).item() / denom) if denom > eps else 1.0


def extract_proxy(output, max_elem=4096):
    parts, collected = [], 0
    tensors = output if isinstance(output, (list, tuple)) else [output]
    for t in tensors:
        if isinstance(t, torch.Tensor):
            flat = t.detach().float().reshape(-1).cpu()
            take = min(max_elem - collected, flat.numel())
            parts.append(flat[:take])
            collected += take
            if collected >= max_elem:
                break
    return torch.cat(parts) if parts else torch.zeros(1)


def drift_metrics(ref, cand, eps=1e-8):
    n    = min(ref.numel(), cand.numel())
    r, c = ref[:n].float(), cand[:n].float()
    diff = c - r
    mae  = diff.abs().mean().item()
    return dict(
        mae=mae,
        rmse=float(torch.sqrt((diff**2).mean())),
        max_abs=float(diff.abs().max()),
        relative_mae=mae / max(r.abs().mean().item(), eps),
        cosine=cosine_sim(r, c)
    )


def activation_stats(tensor, eps=1e-8):
    t    = tensor.detach().float()
    amax = float(t.abs().max()) if t.numel() else 0.0
    sat  = float((t.abs() >= 127.0 * max(amax/127.0, eps)).float().mean()) if t.numel() else 0.0
    return dict(
        min=float(t.min()) if t.numel() else 0.0,
        max=float(t.max()) if t.numel() else 0.0,
        mean=float(t.mean()) if t.numel() else 0.0,
        std=float(t.std(unbiased=False)) if t.numel() else 0.0,
        abs_max=amax, saturation_ratio=sat
    )
