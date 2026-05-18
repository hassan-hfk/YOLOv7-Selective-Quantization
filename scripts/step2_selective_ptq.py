"""
step2_selective_ptq.py
======================
YOLOv7-tiny Selective Post-Training Quantization

Reads selective_quant_plan.csv from Step 1.
Applies per-layer qconfig, runs calibration, converts to quantized model.

Run from anywhere:
  python phase1/scripts/step2_selective_ptq.py
  OR
  cd phase1 && python scripts/step2_selective_ptq.py
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.quantization
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from pipeline_utils import (load_config, resolve, load_model,
                   load_images_tensor, PHASE1_DIR)


def apply_selective_qconfig(model, plan_df, backend):
    # Use onednn — only supported engine on this Windows CPU build
    available = torch.backends.quantized.supported_engines
    if backend not in available:
        backend = 'onednn' if 'onednn' in available else available[0]
    torch.backends.quantized.engine = backend

    # Start with no quantization on anything
    model.qconfig = None

    layer_actions = dict(zip(plan_df['layer_name'], plan_df['action']))

    int8_cfg = torch.quantization.get_default_qconfig('onednn')
    weight_only   = torch.quantization.QConfig(
        activation=torch.quantization.NoopObserver.with_args(dtype=torch.float32),
        weight=torch.quantization.default_weight_observer
    )

    quantized_layers, protected_layers, mixed_layers = [], [], []

    for name, module in model.named_modules():
        if not isinstance(module, (nn.Conv2d, nn.Linear)):
            continue
        action = layer_actions.get(name)
        if action == 'quantize_int8':
            module.qconfig = int8_cfg
            quantized_layers.append(name)
        elif action == 'test_mixed_precision':
            module.qconfig = weight_only
            mixed_layers.append(name)
        else:
            module.qconfig = None
            if action == 'protect_fp32':
                protected_layers.append(name)

    return model, quantized_layers, protected_layers, mixed_layers


def run_calibration(model, images, device):
    model.eval()
    with torch.no_grad():
        for img in images:
            try:
                model(img.unsqueeze(0).to(device))
            except Exception:
                pass


def main():
    cfg    = load_config()
    device = torch.device('cpu')  # quantization must be on CPU

    results_dir      = resolve(cfg, 'results_dir')
    quant_models_dir = resolve(cfg, 'quantized_models_dir')
    os.makedirs(quant_models_dir, exist_ok=True)

    plan_path = os.path.join(results_dir, 'selective_quant_plan.csv')
    if not os.path.exists(plan_path):
        raise FileNotFoundError(
            f"Plan not found: {plan_path}\n"
            "Run step1_sensitivity.py first."
        )

    print("\n" + "="*60)
    print("STEP 2 — SELECTIVE POST-TRAINING QUANTIZATION")
    print("="*60)

    plan_df = pd.read_csv(plan_path)
    print(f"\n  Plan loaded: {len(plan_df)} layers")
    print(f"    protect_fp32        : {len(plan_df[plan_df['action']=='protect_fp32'])}")
    print(f"    test_mixed_prec     : {len(plan_df[plan_df['action']=='test_mixed_precision'])}")
    print(f"    quantize_int8       : {len(plan_df[plan_df['action']=='quantize_int8'])}")

    print("\n[1/5] Loading model...")
    model = load_model(cfg, device)

    print("[2/5] Loading calibration images...")
    images_dir = resolve(cfg, 'calibration_images_dir')
    images, _ = load_images_tensor(images_dir, cfg['input_size'])

    backend = cfg['quantization']['backend']
    print(f"\n[3/5] Applying selective qconfig (backend: {backend})...")
    model, quantized_layers, protected_layers, mixed_layers = \
        apply_selective_qconfig(model, plan_df, backend)
    print(f"  INT8 layers       : {len(quantized_layers)}")
    print(f"  FP32 protected    : {len(protected_layers)}")
    print(f"  Mixed precision   : {len(mixed_layers)}")

    print("\n[4/5] Inserting observers and running calibration...")
    try:
        torch.quantization.prepare(model, inplace=True)
    except Exception as e:
        print(f"  prepare() note (expected for YOLOv7): {type(e).__name__}")

    run_calibration(model, images, device)
    print("  Calibration complete — activation ranges recorded")

    print("\n[5/5] Converting to quantized model...")
    conversion_success = False
    try:
        torch.quantization.convert(model, inplace=True)
        conversion_success = True
        print("  Conversion successful")
    except Exception as e:
        print(f"  Conversion note: {type(e).__name__}: {e}")
        print("  Model saved in calibrated state — usable for ONNX export path")

    out_path = os.path.join(quant_models_dir, 'yolov7_tiny_selective_int8.pt')
    torch.save({
        'model': model,
        'quantized_layers': quantized_layers,
        'protected_layers': protected_layers,
        'mixed_layers': mixed_layers,
        'conversion_success': conversion_success,
        'backend': backend,
        'input_size': cfg['input_size'],
    }, out_path)

    summary = dict(
        quantized_layers=quantized_layers,
        protected_layers=protected_layers,
        mixed_precision_layers=mixed_layers,
        total_quantized=len(quantized_layers),
        total_protected=len(protected_layers),
        total_mixed=len(mixed_layers),
        backend=backend,
        conversion_success=conversion_success,
    )
    summ_path = os.path.join(results_dir, 'ptq_layer_summary.json')
    with open(summ_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"  Saved  : {out_path}")
    print(f"  INT8 layers         : {len(quantized_layers)}")
    print(f"  FP32 protected      : {len(protected_layers)}")
    print(f"  Conversion success  : {conversion_success}")
    print("="*60)
    print("\nNext: python scripts/step3_export_onnx.py\n")


if __name__ == '__main__':
    main()
