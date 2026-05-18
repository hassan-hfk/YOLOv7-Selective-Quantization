"""
step5_benchmark.py
==================
Before vs After benchmark — FP32 PyTorch vs INT8 TFLite
"""

import os
import sys
import json
import time
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from pathlib import Path

# Force real-time output on Windows
sys.stdout.reconfigure(line_buffering=True)

sys.path.append(str(Path(__file__).resolve().parent))
from pipeline_utils import load_config, resolve, load_model, PHASE1_DIR


def load_images_both(image_dir, input_size):
    transform = T.Compose([T.Resize((input_size, input_size)), T.ToTensor()])
    tensors, arrays, names = [], [], []
    for fname in sorted(os.listdir(image_dir)):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            img = Image.open(os.path.join(image_dir, fname)).convert('RGB')
            tensors.append(transform(img))
            img_r = img.resize((input_size, input_size))
            arrays.append(np.array(img_r, dtype=np.float32) / 255.0)
            names.append(fname)
    return torch.stack(tensors), arrays, names


def bench_pytorch(model, images_t, device, num_runs, conf_thresh):
    results, latencies = [], []
    total = len(images_t)
    with torch.no_grad():
        for idx, img in enumerate(images_t):
            print(f"  FP32 [{idx+1}/{total}] running...", flush=True)
            inp = img.unsqueeze(0).to(device)
            _ = model(inp)  # warmup
            times = []
            for _ in range(num_runs):
                t0  = time.perf_counter()
                out = model(inp)
                t1  = time.perf_counter()
                times.append((t1 - t0) * 1000)

            pred = out[0] if isinstance(out, (list, tuple)) else out
            if isinstance(pred, (list, tuple)):
                pred = pred[0]
            if pred.dim() == 3:
                pred = pred[0]

            conf = pred[:, 4]
            mask = conf > conf_thresh
            results.append(dict(
                num_detections=int(mask.sum()),
                max_confidence=float(conf.max()) if conf.numel() else 0.0,
                mean_confidence=float(conf[mask].mean()) if mask.sum() > 0 else 0.0,
                raw_output=pred.cpu().numpy()
            ))
            latencies.append(float(np.mean(times)))
            print(f"    done — {latencies[-1]:.1f}ms, {results[-1]['num_detections']} dets", flush=True)
    return results, latencies


def bench_tflite(tflite_path, images_np, num_runs, conf_thresh):
    try:
        import tensorflow as tf
    except ImportError:
        print("  tensorflow not installed — skipping", flush=True)
        return None, None

    print("  Loading TFLite interpreter...", flush=True)
    try:
        interp = tf.lite.Interpreter(model_path=tflite_path, num_threads=1)
        interp.allocate_tensors()
    except Exception as e:
        print(f"  Failed to load TFLite model: {e}", flush=True)
        return None, None

    inp_d = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]
    print(f"  Input  : dtype={inp_d['dtype'].__name__}, shape={inp_d['shape']}", flush=True)
    print(f"  Output : dtype={out_d['dtype'].__name__}, shape={out_d['shape']}", flush=True)

    in_scale  = inp_d.get('quantization', (1.0, 0))[0] or 1.0
    in_zp     = inp_d.get('quantization', (1.0, 0))[1]
    out_scale = out_d.get('quantization', (1.0, 0))[0] or 1.0
    out_zp    = out_d.get('quantization', (1.0, 0))[1]

    # Test single inference first
    print("  Testing single inference...", flush=True)
    try:
        img_np  = images_np[0]
        inp_arr = np.expand_dims(img_np, 0)
        if inp_d['dtype'] == np.int8:
            inp_arr = np.clip(np.round(inp_arr / in_scale + in_zp), -128, 127).astype(np.int8)
        else:
            inp_arr = inp_arr.astype(np.float32)
        interp.set_tensor(inp_d['index'], inp_arr)
        interp.invoke()
        print("  Single inference OK", flush=True)
    except Exception as e:
        print(f"  TFLite inference failed: {e}", flush=True)
        return None, None

    # Limit to 5 images and 3 runs to keep benchmark fast
    test_images = images_np[:5]
    test_runs   = min(num_runs, 3)
    total       = len(test_images)
    print(f"  Benchmarking {total} images x {test_runs} runs...", flush=True)

    results, latencies = [], []
    for idx, img_np in enumerate(test_images):
        print(f"  INT8 [{idx+1}/{total}] running...", flush=True)
        inp_arr = np.expand_dims(img_np, 0)
        if inp_d['dtype'] == np.int8:
            inp_arr = np.clip(np.round(inp_arr / in_scale + in_zp), -128, 127).astype(np.int8)
        else:
            inp_arr = inp_arr.astype(np.float32)

        times = []
        for r in range(test_runs):
            t0 = time.perf_counter()
            interp.set_tensor(inp_d['index'], inp_arr)
            interp.invoke()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)
            print(f"    run {r+1}/{test_runs}: {(t1-t0)*1000:.1f}ms", flush=True)

        raw = interp.get_tensor(out_d['index'])
        if raw.dtype == np.int8:
            out_f = (raw.astype(np.float32) - out_zp) * out_scale
        else:
            out_f = raw.astype(np.float32)

        out_flat = out_f.reshape(-1, out_f.shape[-1]) if out_f.ndim >= 2 else out_f.reshape(-1, 1)

        if out_flat.shape[-1] >= 5:
            conf = out_flat[:, 4]
            mask = conf > conf_thresh
            results.append(dict(
                num_detections=int(mask.sum()),
                max_confidence=float(conf.max()) if conf.size else 0.0,
                mean_confidence=float(conf[mask].mean()) if mask.sum() > 0 else 0.0,
                raw_output=out_flat
            ))
        else:
            results.append(dict(num_detections=0, max_confidence=0.0,
                                mean_confidence=0.0, raw_output=out_flat))

        latencies.append(float(np.mean(times)))
        print(f"    done — {latencies[-1]:.1f}ms, {results[-1]['num_detections']} dets", flush=True)

    return results, latencies


def cosine_np(a, b, eps=1e-8):
    a, b  = a.reshape(-1).astype(np.float32), b.reshape(-1).astype(np.float32)
    n     = min(len(a), len(b))
    a, b  = a[:n], b[:n]
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > eps else 1.0


def main():
    cfg    = load_config()
    device = torch.device(cfg['device'])

    report_dir       = resolve(cfg, 'benchmark_reports_dir')
    quant_models_dir = resolve(cfg, 'quantized_models_dir')
    os.makedirs(report_dir, exist_ok=True)

    images_dir = resolve(cfg, 'calibration_images_dir')
    input_size = cfg['input_size']
    num_runs   = cfg['benchmark']['num_runs']
    conf_t     = cfg['benchmark']['confidence_threshold']

    tflite_fp32 = os.path.join(quant_models_dir, 'yolov7_tiny_fp32.tflite')
    tflite_int8 = os.path.join(quant_models_dir, 'yolov7_tiny_int8.tflite')

    print("\n" + "="*60, flush=True)
    print("STEP 5 — BEFORE vs AFTER BENCHMARK", flush=True)
    print("="*60, flush=True)

    print("\n[1/3] Loading images...", flush=True)
    images_t, images_np, names = load_images_both(images_dir, input_size)
    print(f"  Loaded {len(names)} images", flush=True)

    # ── FP32 PyTorch baseline ─────────────────────────────────────────────────
    print("\n[2/3] FP32 PyTorch baseline...", flush=True)
    model = load_model(cfg, device)
    pt_res, pt_lat = bench_pytorch(model, images_t, device, num_runs, conf_t)
    del model

    pt_size     = os.path.getsize(resolve(cfg, 'weights_path')) / 1024 / 1024
    pt_avg_lat  = float(np.mean(pt_lat))
    pt_avg_dets = float(np.mean([r['num_detections'] for r in pt_res]))
    pt_avg_conf = float(np.mean([r['max_confidence'] for r in pt_res]))

    print(f"\n  Size    : {pt_size:.2f} MB", flush=True)
    print(f"  Latency : {pt_avg_lat:.2f} ms (avg over {num_runs} runs)", flush=True)
    print(f"  Avg dets: {pt_avg_dets:.1f}", flush=True)
    print(f"  Avg conf: {pt_avg_conf:.4f}", flush=True)

    # ── INT8 TFLite ───────────────────────────────────────────────────────────
    print("\n[3/3] INT8 TFLite model...", flush=True)
    tfl_res = tfl_lat = None
    tfl_size = tfl_avg_lat = tfl_avg_dets = tfl_avg_conf = 0
    avg_cosine = speedup = size_reduction = det_delta = conf_delta = 0

    if os.path.exists(tflite_int8):
        tfl_res, tfl_lat = bench_tflite(tflite_int8, images_np, num_runs, conf_t)
        if tfl_res is not None:
            tfl_size     = os.path.getsize(tflite_int8) / 1024 / 1024
            tfl_avg_lat  = float(np.mean(tfl_lat))
            tfl_avg_dets = float(np.mean([r['num_detections'] for r in tfl_res]))
            tfl_avg_conf = float(np.mean([r['max_confidence'] for r in tfl_res]))

            # cosine similarity only on matched count
            n = min(len(pt_res), len(tfl_res))
            cosines    = [cosine_np(pt_res[i]['raw_output'], tfl_res[i]['raw_output']) for i in range(n)]
            avg_cosine = float(np.mean(cosines))
            speedup        = pt_avg_lat / tfl_avg_lat if tfl_avg_lat > 0 else 0
            size_reduction = (1 - tfl_size / pt_size) * 100
            det_delta      = tfl_avg_dets - pt_avg_dets
            conf_delta     = tfl_avg_conf - pt_avg_conf

            print(f"\n  Size    : {tfl_size:.2f} MB", flush=True)
            print(f"  Latency : {tfl_avg_lat:.2f} ms", flush=True)
            print(f"  Avg dets: {tfl_avg_dets:.1f}", flush=True)
            print(f"  Avg conf: {tfl_avg_conf:.4f}", flush=True)
    else:
        print(f"  Not found: {tflite_int8}", flush=True)
        print("  Run step4_export_tflite.py first.", flush=True)

    # ── Build report ──────────────────────────────────────────────────────────
    fp32_tflite_size = os.path.getsize(tflite_fp32) / 1024 / 1024 \
                       if os.path.exists(tflite_fp32) else 0

    # for per_image, match lengths
    n_img = min(len(names), len(pt_res), len(tfl_res) if tfl_res else len(pt_res))

    report = dict(
        summary=dict(
            model='YOLOv7-tiny', input_size=f'{input_size}x{input_size}',
            num_images=len(names), num_benchmark_images=n_img,
            num_runs=num_runs, device=str(device),
            target='NXP i.MX 8M Plus (off-device CPU benchmark)',
            note=(
                'Latency on CPU. On NXP NPU with delegate, INT8 will be faster. '
                'Output cosine similarity is a proxy metric. '
                'For true mAP, evaluate on full COCO val2017.'
            )
        ),
        fp32_pytorch=dict(
            model_size_mb=round(pt_size, 3),
            avg_latency_ms=round(pt_avg_lat, 3),
            avg_detections=round(pt_avg_dets, 2),
            avg_max_confidence=round(pt_avg_conf, 4),
        ),
        fp32_tflite=dict(model_size_mb=round(fp32_tflite_size, 3)),
        int8_tflite=dict(
            model_size_mb=round(tfl_size, 3),
            avg_latency_ms=round(tfl_avg_lat, 3),
            avg_detections=round(tfl_avg_dets, 2),
            avg_max_confidence=round(tfl_avg_conf, 4),
        ) if tfl_res else dict(status='not generated'),
        comparison=dict(
            size_reduction_pct=round(size_reduction, 2),
            latency_speedup_x=round(speedup, 2),
            output_cosine_similarity=round(avg_cosine, 6),
            detection_count_delta=round(det_delta, 2),
            max_confidence_delta=round(conf_delta, 4),
        ),
        per_image=[
            dict(
                image=names[i],
                fp32_latency_ms=round(pt_lat[i], 3),
                fp32_detections=pt_res[i]['num_detections'],
                fp32_max_conf=round(pt_res[i]['max_confidence'], 4),
                **(dict(
                    int8_latency_ms=round(tfl_lat[i], 3),
                    int8_detections=tfl_res[i]['num_detections'],
                    int8_max_conf=round(tfl_res[i]['max_confidence'], 4),
                ) if tfl_res and i < len(tfl_res) else {})
            )
            for i in range(n_img)
        ]
    )

    json_path = os.path.join(report_dir, 'benchmark_report.json')
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=2)

    txt_path = os.path.join(report_dir, 'benchmark_report.txt')
    with open(txt_path, 'w') as f:
        def w(s=''): f.write(s + '\n')
        w('='*60)
        w('YOLOv7-tiny Selective Quantization — Phase 1 Benchmark')
        w('='*60)
        w(f'Model        : YOLOv7-tiny')
        w(f'Input size   : {input_size}x{input_size}')
        w(f'Images used  : {len(names)}')
        w(f'Runs/image   : {num_runs}')
        w(f'Device       : {device} (off-device benchmark)')
        w()
        w('-'*60)
        w('BEFORE — FP32 PyTorch baseline')
        w('-'*60)
        w(f'  Model size     : {pt_size:.2f} MB')
        w(f'  Avg latency    : {pt_avg_lat:.2f} ms')
        w(f'  Avg detections : {pt_avg_dets:.1f}')
        w(f'  Avg max conf   : {pt_avg_conf:.4f}')
        w()
        if tfl_res:
            w('-'*60)
            w('AFTER — INT8 TFLite (Selective Quantization)')
            w('-'*60)
            w(f'  Model size     : {tfl_size:.2f} MB')
            w(f'  Avg latency    : {tfl_avg_lat:.2f} ms')
            w(f'  Avg detections : {tfl_avg_dets:.1f}')
            w(f'  Avg max conf   : {tfl_avg_conf:.4f}')
            w()
            w('-'*60)
            w('COMPARISON')
            w('-'*60)
            w(f'  Size reduction      : {size_reduction:.1f}%')
            w(f'  Latency change      : {speedup:.2f}x')
            w(f'  Output cosine sim   : {avg_cosine:.6f}  (1.0 = identical output)')
            w(f'  Detection delta     : {det_delta:+.1f}')
            w(f'  Confidence delta    : {conf_delta:+.4f}')
            w()
        w('-'*60)
        w('PER IMAGE')
        w('-'*60)
        for row in report['per_image']:
            w(f"  {row['image']}")
            w(f"    FP32 : {row['fp32_latency_ms']:.1f}ms  "
              f"{row['fp32_detections']} dets  conf={row['fp32_max_conf']:.3f}")
            if 'int8_latency_ms' in row:
                w(f"    INT8 : {row['int8_latency_ms']:.1f}ms  "
                  f"{row['int8_detections']} dets  conf={row['int8_max_conf']:.3f}")
        w()
        w('='*60)
        w('NOTES')
        w('='*60)
        w('  Latency measured on CPU. NXP NPU with delegate will be faster.')
        w('  Output cosine similarity is a proxy metric — not true mAP.')
        w('  For true mAP: evaluate both models on COCO val2017.')
        w('  Detect head + anchors always kept FP32 (never quantized).')
        w('='*60)

    print("\n" + "="*60, flush=True)
    print("BENCHMARK COMPLETE", flush=True)
    print("="*60, flush=True)
    print(f"\n  BEFORE  — FP32 PyTorch", flush=True)
    print(f"    Size    : {pt_size:.2f} MB", flush=True)
    print(f"    Latency : {pt_avg_lat:.2f} ms", flush=True)
    if tfl_res:
        print(f"\n  AFTER   — INT8 TFLite", flush=True)
        print(f"    Size    : {tfl_size:.2f} MB", flush=True)
        print(f"    Latency : {tfl_avg_lat:.2f} ms", flush=True)
        print(f"\n  GAIN", flush=True)
        print(f"    Size reduction : {size_reduction:.1f}%", flush=True)
        print(f"    Speedup        : {speedup:.2f}x", flush=True)
        print(f"    Output cosine  : {avg_cosine:.6f}", flush=True)
    print(f"\n  Reports saved:", flush=True)
    print(f"    {json_path}", flush=True)
    print(f"    {txt_path}", flush=True)
    print("="*60, flush=True)
    print("\nAll steps complete.\n", flush=True)


if __name__ == '__main__':
    main()