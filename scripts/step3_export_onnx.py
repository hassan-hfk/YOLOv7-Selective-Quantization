"""
step3_export_onnx.py
====================
Export YOLOv7-tiny to ONNX (FP32)

The TFLite INT8 export path is:
  FP32 PyTorch -> FP32 ONNX -> TFLite converter with representative_dataset (INT8)
PyTorch quantized ops don't survive ONNX export cleanly,
so we export the original FP32 model and let TFLite handle INT8.

Run from anywhere:
  python phase1/scripts/step3_export_onnx.py
  OR
  cd phase1 && python scripts/step3_export_onnx.py
"""

import os
import sys
import torch
import torch.nn as nn
import onnx
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from pipeline_utils import load_config, resolve, load_model, add_yolov7_to_path, PHASE1_DIR


class SiLU_export(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class Hardswish_export(nn.Module):
    def forward(self, x):
        return x * torch.clamp(x + 3, 0, 6) / 6


def patch_activations(model):
    """Replace SiLU/Hardswish with ONNX-safe versions"""
    replacements = []
    for name, module in model.named_modules():
        if isinstance(module, nn.SiLU):
            replacements.append((name, SiLU_export()))
        elif isinstance(module, nn.Hardswish):
            replacements.append((name, Hardswish_export()))

    for name, new_module in replacements:
        parts  = name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], new_module)

    return model


def set_export_mode(model):
    """Tell detect head we are exporting — disables grid decoding"""
    for k, m in model.named_modules():
        # PyTorch version compat
        if not hasattr(m, '_non_persistent_buffers_set'):
            m._non_persistent_buffers_set = set()
        # Set export flag on detect layer
        if hasattr(m, 'export'):
            m.export = True


def main():
    cfg    = load_config()
    device = torch.device('cpu')

    quant_models_dir = resolve(cfg, 'quantized_models_dir')
    os.makedirs(quant_models_dir, exist_ok=True)
    out_path = os.path.join(quant_models_dir, 'yolov7_tiny_fp32.onnx')

    print("\n" + "="*60)
    print("STEP 3 — ONNX EXPORT")
    print("="*60)

    print("\n[1/4] Loading model...")
    model = load_model(cfg, device)

    print("[2/4] Patching activations for ONNX compatibility...")
    model = patch_activations(model)
    set_export_mode(model)

    # Dry run to initialize strides inside detect head
    dummy = torch.zeros(1, 3, cfg['input_size'], cfg['input_size'])
    with torch.no_grad():
        try:
            _ = model(dummy)
        except Exception:
            pass

    print("[3/4] Exporting to ONNX (opset 12)...")
    dummy = torch.zeros(1, 3, cfg['input_size'], cfg['input_size'])

    export_ok = False
    # Try with dynamic batch first
    try:
        torch.onnx.export(
            model, dummy, out_path,
            verbose=False, opset_version=12,
            input_names=['images'], output_names=['output'],
            dynamic_axes={'images': {0: 'batch'}, 'output': {0: 'batch'}},
            do_constant_folding=True,
        )
        export_ok = True
        print("  Exported with dynamic batch axis")
    except Exception as e:
        print(f"  Dynamic export failed ({type(e).__name__}), trying static...")

    if not export_ok:
        try:
            torch.onnx.export(
                model, dummy, out_path,
                verbose=False, opset_version=12,
                input_names=['images'], output_names=['output'],
                do_constant_folding=True,
            )
            export_ok = True
            print("  Exported with static batch size")
        except Exception as e:
            print(f"  Static export failed: {e}")
            raise

    print("[4/4] Validating ONNX...")
    onnx_model = onnx.load(out_path)
    onnx.checker.check_model(onnx_model)

    size_mb = os.path.getsize(out_path) / 1024 / 1024
    print(f"  Validation : PASSED")
    print(f"  Size       : {size_mb:.2f} MB")
    print(f"  Opset      : {onnx_model.opset_import[0].version}")

    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"  ONNX model saved: {out_path}")
    print(f"  Size: {size_mb:.2f} MB")
    print("="*60)
    print("\nNext: python scripts/step4_export_tflite.py\n")


if __name__ == '__main__':
    main()
