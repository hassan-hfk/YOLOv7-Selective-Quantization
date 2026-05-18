"""
run_pipeline.py
===============
Run the full Phase 1 pipeline end to end.

Run from phase1/ folder:
  python run_pipeline.py

Start from a specific step:
  python run_pipeline.py 3    (starts from step 3)
"""

import subprocess
import sys
from pathlib import Path

PHASE1_DIR  = Path(__file__).resolve().parent
SCRIPTS_DIR = PHASE1_DIR / 'scripts'

STEPS = [
    ('step1_sensitivity.py',    'Layer Sensitivity Analysis'),
    ('step2_selective_ptq.py',  'Selective PTQ'),
    ('step3_export_onnx.py',    'ONNX Export'),
    ('step4_export_tflite.py',  'TFLite INT8 Export'),
    ('step5_benchmark.py',      'Benchmark Report'),
]


def run_step(script_name, label, step_num):
    print(f"\n{'='*60}")
    print(f"STEP {step_num}: {label}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable, str(SCRIPTS_DIR / script_name)])
    if result.returncode != 0:
        print(f"\nERROR in step {step_num}: {script_name}")
        print(f"Fix the error above then re-run with:  python run_pipeline.py {step_num}")
        sys.exit(result.returncode)


if __name__ == '__main__':
    start_from = int(sys.argv[1]) if len(sys.argv) > 1 else 1

    print("\n" + "="*60)
    print("YOLOv7-tiny Selective Quantization — Phase 1")
    print("="*60)
    if start_from > 1:
        print(f"Starting from step {start_from}")

    for i, (script, label) in enumerate(STEPS, start=1):
        if i >= start_from:
            run_step(script, label, i)

    print("\n" + "="*60)
    print("ALL STEPS COMPLETE")
    print("="*60)
    print("\nOutputs:")
    print("  results/layer_sensitivity_report.csv")
    print("  results/selective_quant_plan.csv")
    print("  results/quantization_summary.json")
    print("  quantized_models/yolov7_tiny_fp32.onnx")
    print("  quantized_models/yolov7_tiny_fp32.tflite")
    print("  quantized_models/yolov7_tiny_int8.tflite")
    print("  benchmark_reports/benchmark_report.json")
    print("  benchmark_reports/benchmark_report.txt")
    print("="*60)
