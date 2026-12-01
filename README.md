# YOLOv7-tiny Selective INT8 Quantization for the NXP i.MX 8M Plus NPU

> Make YOLOv7-tiny fully INT8 for an edge NPU without wrecking its accuracy.

A five-step pipeline that turns YOLOv7-tiny into a fully INT8 TFLite model for the **NXP i.MX 8M Plus NPU**, without the accuracy collapse that naive post-training quantization causes. Instead of quantizing every layer blindly, it first measures how much each layer's output changes when fake-quantized, keeps the fragile layers in FP32 during calibration, and only then exports the integer model the NPU delegate needs.

**Contents:** [At a glance](#at-a-glance) · [Technical overview](#technical-overview) · [In depth](#in-depth) · [Getting started](#getting-started)

---

## At a glance

**What it is.** A five-step pipeline that converts YOLOv7-tiny into a fully integer TFLite model for the NXP i.MX 8M Plus NPU. It first measures how sensitive each layer is to quantization and protects the fragile ones during calibration.

**Why it matters.** Naive post-training quantization often destroys detection accuracy, but NPUs only run integer models. Layer-by-layer sensitivity analysis keeps the speed gain without the accuracy collapse.

**Highlights**

- Per-layer sensitivity scoring by output cosine similarity and relative error
- Selective PTQ, ONNX export and full-integer TFLite with INT8 input/output for the NPU delegate
- Benchmark step comparing size, latency, output similarity and detection counts
- One command runs everything, or resume from any step

**Stack:** Python, PyTorch, ONNX, TensorFlow Lite, NXP i.MX 8M Plus

---

## Technical overview

![Pipeline: sensitivity analysis, selective PTQ, ONNX and full-integer TFLite export, benchmark, NPU deployment](docs/images/selective_quantization_pipeline.png)

*Sensitivity-guided INT8 quantization flow for the i.MX 8M Plus NPU.*


### Pipeline

```mermaid
flowchart LR
    W[yolov7-tiny.pt<br/>FP32 weights] --> S1
    subgraph S1[Step 1: Sensitivity analysis]
        direction TB
        A[Fake-quantize each layer<br/>to INT8] --> B[Compare output to FP32<br/>cosine + relative MAE]
        B --> C{Fragile?}
        C -- cosine < 0.995 or MAE > 5% --> K[keep FP32]
        C -- otherwise --> Q[quantize]
    end
    S1 --> S2[Step 2: Selective PTQ<br/>calibrate safe layers]
    S2 --> S3[Step 3: Export ONNX]
    S3 --> S4[Step 4: TFLite export<br/>full integer, INT8 in/out]
    S4 --> S5[Step 5: Benchmark<br/>size, latency, output cosine,<br/>detection delta]
    S5 --> NPU[Deploy on i.MX 8M Plus<br/>NPU delegate]
```

| Step | What it does | Output |
|------|--------------|--------|
| 1. Sensitivity | Scores every layer by output cosine similarity and relative error after INT8 fake quantization | `layer_sensitivity_report.csv`, `selective_quant_plan.csv` |
| 2. Selective PTQ | Applies the plan: quantizes safe layers, leaves fragile ones in FP32 | `yolov7_tiny_selective_int8.pt` |
| 3. ONNX export | Exports the FP32 graph | `yolov7_tiny_fp32.onnx` |
| 4. TFLite export | Full-integer TFLite with INT8 input and output, as required by the NPU delegate | `yolov7_tiny_int8.tflite` |
| 5. Benchmark | Compares FP32 and INT8: file size, latency, output cosine, detection count | `benchmark_report.txt` |

**Skills shown:** post-training quantization, per-layer sensitivity analysis, PyTorch to ONNX to TFLite conversion, edge NPU deployment constraints.

### Folder Structure

```
├── run_pipeline.py              ← run everything in one command
├── config.yaml                  ← all settings and thresholds
├── requirements.txt
├── scripts/
│   ├── pipeline_utils.py        ← shared helpers
│   ├── step1_sensitivity.py
│   ├── step2_selective_ptq.py
│   ├── step3_export_onnx.py
│   ├── step4_export_tflite.py
│   └── step5_benchmark.py
├── calibration_images/          ← put calibration images here
├── results/                     ← auto-created
├── quantized_models/            ← auto-created
└── benchmark_reports/           ← auto-created
```

You also need `yolov7-tiny.pt` and a copy of the official [YOLOv7 repo](https://github.com/WongKinYiu/yolov7) (as `yolov7-main/`) next to `run_pipeline.py`.

### What Each Step Does

| Step | Script | Time | Output |
|------|--------|------|--------|
| 1 | step1_sensitivity.py | ~5-10 min | layer_sensitivity_report.csv, selective_quant_plan.csv |
| 2 | step2_selective_ptq.py | ~1 min | yolov7_tiny_selective_int8.pt, ptq_layer_summary.json |
| 3 | step3_export_onnx.py | ~1 min | yolov7_tiny_fp32.onnx |
| 4 | step4_export_tflite.py | ~2-3 min | yolov7_tiny_fp32.tflite, yolov7_tiny_int8.tflite |
| 5 | step5_benchmark.py | ~2 min | benchmark_report.json, benchmark_report.txt |

---

## In depth

### Final Outputs

```
results/
├── layer_sensitivity_report.csv   ← every layer scored: keep_fp32 / quantize
├── selective_quant_plan.csv       ← the plan applied in Step 2
├── quantization_summary.json      ← top fragile layers, stats
└── ptq_layer_summary.json         ← which layers were actually quantized

quantized_models/
├── yolov7_tiny_fp32.onnx          ← FP32 ONNX
├── yolov7_tiny_fp32.tflite        ← FP32 TFLite (baseline)
└── yolov7_tiny_int8.tflite        ← INT8 TFLite — deploy this on NXP

benchmark_reports/
├── benchmark_report.json
└── benchmark_report.txt           ← human-readable before/after summary
```

### Reading the Results

#### layer_sensitivity_report.csv

| Column | What it means |
|--------|--------------|
| `recommendation` | `keep_fp32` = too fragile / `quantize_candidate` = safe to quantize |
| `proxy_cosine` | How similar output is after fake-quantizing. 1.0 = no change |
| `proxy_relative_mae` | Output error after quantization. Below 2% = safe |
| `sensitivity_score` | Higher = more dangerous to quantize |

#### benchmark_report.txt

- **Size reduction** — how much smaller INT8 TFLite is vs FP32
- **Latency** — measured on your CPU (workstation). On NXP NPU will be faster
- **Output cosine similarity** — proxy for output quality. 0.999+ = near-identical
- **Detection delta** — difference in number of detections

### If TensorFlow Won't Install (Step 4)

TF is large. If you can't install it locally, run Step 4 on Google Colab:

1. Upload `quantized_models/yolov7_tiny_fp32.onnx` and `calibration_images/` to Colab
2. In Colab:
```python
!pip install tensorflow onnx-tf onnx
# upload step4_export_tflite.py and config.yaml
# run it
```
3. Download `yolov7_tiny_int8.tflite` back
4. Run Step 5 locally

### Common Errors

**`No module named 'models'`**  
→ `yolov7_repo_dir` in config.yaml is wrong. Must point to the folder containing `models/`

**`UnpicklingError` or `WeightsOnly` error on torch.load**  
→ Apply the `weights_only=False` fix in Step 3 of Setup above

**`No images found in calibration_images/`**  
→ Copy images into `calibration_images/`

**`ONNX not found` when running step4**  
→ Run step3 first

**`qnnpack` backend error on Windows**  
→ Change `backend: "qnnpack"` to `backend: "fbgemm"` in config.yaml

---

## Getting started

### Setup — Do This Once

#### 1. Install Python packages

```bash
pip install -r requirements.txt
```

Python 3.9, 3.10, or 3.11 recommended.

#### 2. Place yolov7-main folder

Clone the official YOLOv7 repo into this folder as `yolov7-main/`:
```bash
git clone https://github.com/WongKinYiu/yolov7 yolov7-main
```
```
yolov7-main/
    ├── models/
    ├── utils/
    └── ...
```

#### 3. Fix one line in yolov7-main (required for PyTorch 2.0+)

Open `yolov7-main/models/experimental.py` and find line ~252:
```python
ckpt = torch.load(w, map_location=map_location)
```
Change it to:
```python
ckpt = torch.load(w, map_location=map_location, weights_only=False)
```
Save and close.

#### 4. Download yolov7-tiny.pt weights

```bash
# Option A — command line
wget https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt

# Option B — browser
# Go to: https://github.com/WongKinYiu/yolov7/releases/tag/v0.1
# Download yolov7-tiny.pt
# Place it next to run_pipeline.py
```

#### 5. Add calibration images

```bash
# Copy the 6 sample images (enough for Phase 1)
cp yolov7-main/inference/images/* calibration_images/
```

### Run the Pipeline

```bash
# Run all 5 steps
python run_pipeline.py

# Or run from a specific step (useful if one step fails)
python run_pipeline.py 2    # start from step 2
python run_pipeline.py 4    # start from step 4 (TFLite)
```

Or run steps individually:
```bash
python scripts/step1_sensitivity.py
python scripts/step2_selective_ptq.py
python scripts/step3_export_onnx.py
python scripts/step4_export_tflite.py
python scripts/step5_benchmark.py
```
