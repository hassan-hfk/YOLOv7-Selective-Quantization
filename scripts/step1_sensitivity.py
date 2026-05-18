"""
step1_sensitivity.py
====================
YOLOv7-tiny Layer Sensitivity Analysis

Run from anywhere:
  python phase1/scripts/step1_sensitivity.py
  OR
  cd phase1 && python scripts/step1_sensitivity.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

# Add scripts dir to path so we can import utils.py
sys.path.append(str(Path(__file__).resolve().parent))
from pipeline_utils import (load_config, resolve, load_model, load_images_tensor,
                   fake_quantize, cosine_sim, extract_proxy,
                   drift_metrics, activation_stats, PHASE1_DIR)

SKIP_KEYWORDS = ['detect', 'anchor_grid', 'anchors', 'grid', 'ia', 'im']


def keyword_blocked(name):
    return any(k in name.lower() for k in SKIP_KEYWORDS)


def get_candidates(model):
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, (nn.Conv2d, nn.Linear))
            and not keyword_blocked(n)
            and getattr(m, 'weight', None) is not None]


def collect_baseline_proxies(model, images, device):
    proxies = []
    with torch.no_grad():
        for img in images:
            proxies.append(extract_proxy(model(img.unsqueeze(0).to(device))))
    return proxies


def collect_act_stats(model, layer_name, images, device):
    target, captured = dict(model.named_modules())[layer_name], []
    def hook(_m, _i, o):
        if isinstance(o, torch.Tensor):
            captured.append(o.detach().float().cpu())
    h = target.register_forward_hook(hook)
    with torch.no_grad():
        for img in images:
            model(img.unsqueeze(0).to(device))
    h.remove()
    if not captured:
        return dict(min=0, max=0, mean=0, std=0, abs_max=0, saturation_ratio=0)
    return activation_stats(torch.cat([t.reshape(-1) for t in captured]))


def analyze_layer(model, layer_name, module, images, device, baseline_proxies, cfg):
    S      = cfg['sensitivity']
    act_s  = collect_act_stats(model, layer_name, images, device)
    orig_w = module.weight.detach().clone()
    fq_w, w_scale = fake_quantize(module.weight.data)
    module.weight.data.copy_(fq_w)

    handles = []
    def act_hook(_m, _i, o):
        if isinstance(o, torch.Tensor):
            fq, _ = fake_quantize(o)
            return fq
    handles.append(module.register_forward_hook(act_hook))

    drifts = []
    try:
        with torch.no_grad():
            for i, img in enumerate(images):
                out   = model(img.unsqueeze(0).to(device))
                drifts.append(drift_metrics(baseline_proxies[i], extract_proxy(out)))
    finally:
        module.weight.data.copy_(orig_w)
        for h in handles:
            h.remove()

    avg = {k: float(np.mean([d[k] for d in drifts])) for k in drifts[0]} if drifts \
          else dict(mae=0, rmse=0, max_abs=0, relative_mae=0, cosine=1.0)

    score = (avg['relative_mae'] * 0.65) + (max(0, 1 - avg['cosine']) * 40.0) + \
            (act_s['saturation_ratio'] * 0.10)

    fc = S['fragile_cosine_threshold']
    fm = S['fragile_relative_mae_threshold']
    bc = S['borderline_cosine_threshold']
    bm = S['borderline_relative_mae_threshold']

    if avg['cosine'] < fc or avg['relative_mae'] > fm:
        rec = 'keep_fp32'
        rat = 'Layer shows strong proxy drift under INT8 — keep FP32.'
    elif avg['cosine'] < bc or avg['relative_mae'] > bm:
        rec = 'mixed_precision_candidate'
        rat = 'Borderline — quantize weights only within a mixed-precision plan.'
    else:
        rec = 'quantize_candidate'
        rat = 'Layer stable under INT8 — safe to quantize.'

    w = module.weight.detach()
    return dict(
        layer_name=layer_name,
        layer_type=module.__class__.__name__,
        params=sum(p.numel() for p in module.parameters(recurse=False)),
        weight_shape=str(list(w.shape)),
        weight_abs_max=float(w.abs().max()),
        weight_scale=float(w_scale),
        activation_min=act_s['min'],  activation_max=act_s['max'],
        activation_mean=act_s['mean'], activation_std=act_s['std'],
        activation_abs_max=act_s['abs_max'],
        activation_saturation_ratio=act_s['saturation_ratio'],
        proxy_mae=avg['mae'], proxy_rmse=avg['rmse'],
        proxy_max_abs=avg['max_abs'],
        proxy_relative_mae=avg['relative_mae'],
        proxy_cosine=avg['cosine'],
        sensitivity_score=float(score),
        recommendation=rec, rationale=rat,
    )


def main():
    cfg    = load_config()
    device = torch.device(cfg['device'])

    results_dir = resolve(cfg, 'results_dir')
    os.makedirs(results_dir, exist_ok=True)

    print("\n" + "="*60)
    print("STEP 1 — LAYER SENSITIVITY ANALYSIS")
    print("="*60)

    print("\n[1/4] Loading model...")
    model = load_model(cfg, device)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    print("\n[2/4] Loading calibration images...")
    images_dir = resolve(cfg, 'calibration_images_dir')
    images, names = load_images_tensor(images_dir, cfg['input_size'])

    print("\n[3/4] Collecting FP32 baseline proxies...")
    baselines = collect_baseline_proxies(model, images, device)
    print(f"  Baseline collected")

    candidates = get_candidates(model)
    print(f"\n[4/4] Analyzing {len(candidates)} layers "
          f"(detect head + anchors always skipped)...\n")

    records = []
    for i, (name, module) in enumerate(candidates):
        print(f"  [{i+1:2d}/{len(candidates)}] {name:<55}", end='\r')
        records.append(analyze_layer(model, name, module, images, device, baselines, cfg))
    print()

    df = pd.DataFrame(records).sort_values(
        ['recommendation', 'sensitivity_score'], ascending=[True, False]
    ).reset_index(drop=True)

    # ── save outputs ──────────────────────────────────────────────────────────
    sens_path = os.path.join(results_dir, 'layer_sensitivity_report.csv')
    df.to_csv(sens_path, index=False)

    plan_rows = []
    for _, row in df.iterrows():
        r = row['recommendation']
        if r == 'keep_fp32':
            plan_rows.append(dict(layer_name=row['layer_name'], layer_type=row['layer_type'],
                                  action='protect_fp32', quantize_weights=False,
                                  quantize_activations=False, priority='high', reason=row['rationale']))
        elif r == 'mixed_precision_candidate':
            plan_rows.append(dict(layer_name=row['layer_name'], layer_type=row['layer_type'],
                                  action='test_mixed_precision', quantize_weights=True,
                                  quantize_activations=False, priority='medium', reason=row['rationale']))
        else:
            plan_rows.append(dict(layer_name=row['layer_name'], layer_type=row['layer_type'],
                                  action='quantize_int8', quantize_weights=True,
                                  quantize_activations=True, priority='low', reason=row['rationale']))

    plan_df = pd.DataFrame(plan_rows)
    plan_path = os.path.join(results_dir, 'selective_quant_plan.csv')
    plan_df.to_csv(plan_path, index=False)

    keep  = df[df['recommendation'] == 'keep_fp32']
    mixed = df[df['recommendation'] == 'mixed_precision_candidate']
    ok    = df[df['recommendation'] == 'quantize_candidate']

    summary = dict(
        total_candidates=int(len(df)),
        keep_fp32_count=int(len(keep)),
        mixed_precision_count=int(len(mixed)),
        quantize_candidate_count=int(len(ok)),
        median_proxy_cosine=float(df['proxy_cosine'].median()),
        median_proxy_relative_mae=float(df['proxy_relative_mae'].median()),
        top_fragile_layers=keep.sort_values('sensitivity_score', ascending=False).head(10)[
            ['layer_name', 'layer_type', 'proxy_relative_mae', 'proxy_cosine', 'sensitivity_score']
        ].to_dict(orient='records'),
        diagnostic_conclusion=(
            'YOLOv7-tiny requires selective quantization. '
            'Protect fragile layers. Quantize stable regions only.'
        )
    )

    summ_path = os.path.join(results_dir, 'quantization_summary.json')
    with open(summ_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"  Total layers analyzed  : {summary['total_candidates']}")
    print(f"  Keep FP32 (fragile)    : {summary['keep_fp32_count']}")
    print(f"  Mixed precision        : {summary['mixed_precision_count']}")
    print(f"  Safe to quantize (INT8): {summary['quantize_candidate_count']}")
    print(f"  Median cosine sim      : {summary['median_proxy_cosine']:.6f}")
    print(f"  Median relative MAE    : {summary['median_proxy_relative_mae']:.6f}")
    print(f"\n  Saved:")
    print(f"    {sens_path}")
    print(f"    {plan_path}")
    print(f"    {summ_path}")
    print("="*60)
    print("\nNext: python scripts/step2_selective_ptq.py\n")


if __name__ == '__main__':
    main()
