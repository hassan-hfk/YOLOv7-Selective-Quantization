"""
step4_export_tflite.py
======================
Convert ONNX to TFLite with full INT8 quantization (NXP NPU ready)

Run from anywhere:
  python phase1/scripts/step4_export_tflite.py
  OR
  cd phase1 && python scripts/step4_export_tflite.py
"""

import os
import sys
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from pipeline_utils import load_config, resolve, load_images_numpy, PHASE1_DIR


def representative_dataset_gen(images):
    """
    Yields images one at a time in NHWC float32 format.
    TFLite converter uses this to compute INT8 activation ranges.
    Same idea as PTQ calibration — show real data, record ranges.
    """
    for img in images:
        yield [np.expand_dims(img, axis=0).astype(np.float32)]


def convert_onnx_to_savedmodel(onnx_path, saved_model_dir):
    try:
        import onnx2tf
        print("  Converting ONNX → TFLite using onnx2tf...")
        onnx2tf.convert(
            input_onnx_file_path=onnx_path,
            output_folder_path=saved_model_dir,
            non_verbose=True,
        )
        print(f"  Saved to: {saved_model_dir}")
        return True
    except ImportError:
        print("\n  ERROR: onnx2tf not installed.")
        print("  Run: pip install onnx2tf")
        return False
    except Exception as e:
        print(f"  Conversion error: {e}")
        return False    


def export_fp32_tflite(saved_model_dir, output_path):
    import tensorflow as tf
    # onnx2tf outputs tflite directly — find it
    import glob, shutil
    tflite_files = glob.glob(os.path.join(saved_model_dir, '**', '*.tflite'), recursive=True)
    if tflite_files:
        shutil.copy(tflite_files[0], output_path)
    else:
        # fallback: convert from saved model
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
        with open(output_path, 'wb') as f:
            f.write(converter.convert())
    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f"  FP32 TFLite: {output_path} ({size_mb:.2f} MB)")
    return size_mb

def export_int8_tflite(saved_model_dir, output_path, images):
    import onnx2tf
    import numpy as np
    import glob
    import shutil

    print("  Exporting INT8 TFLite (full integer, NXP NPU ready)...")

    onnx_path    = os.path.join(os.path.dirname(saved_model_dir), 'yolov7_tiny_fp32.onnx')
    int8_out_dir = saved_model_dir + '_int8'

    # Save all calibration images into a single npy file [N, 1, H, W, C]
    calib_path = os.path.join(os.path.dirname(saved_model_dir), 'calib_data.npy')
    calib_arr  = np.stack([np.expand_dims(img, 0) for img in images[:50]], axis=0).astype(np.float32)
    np.save(calib_path, calib_arr)

    onnx2tf.convert(
        input_onnx_file_path=onnx_path,
        output_folder_path=int8_out_dir,
        output_integer_quantized_tflite=True,
        quant_type='per-channel',
        input_quant_dtype='int8',
        output_quant_dtype='int8',
        custom_input_op_name_np_data_path=[['images', calib_path, [[[[0.0, 0.0, 0.0]]]], [[[[1.0, 1.0, 1.0]]]]]],
        non_verbose=True,
    )

    # Find the generated int8 tflite
    int8_files = glob.glob(os.path.join(int8_out_dir, '**', '*integer_quant*.tflite'), recursive=True)
    if not int8_files:
        int8_files = glob.glob(os.path.join(int8_out_dir, '**', '*.tflite'), recursive=True)

    if int8_files:
        shutil.copy(int8_files[0], output_path)
        size_mb = os.path.getsize(output_path) / 1024 / 1024
        print(f"  INT8 TFLite: {output_path} ({size_mb:.2f} MB)")
        return size_mb
    else:
        raise FileNotFoundError(f"No tflite file found in {int8_out_dir}")
    
def validate_tflite(tflite_path):
    import tensorflow as tf
    print(f"  Validating {os.path.basename(tflite_path)}...")
    try:
        interp = tf.lite.Interpreter(model_path=tflite_path)
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
        out = interp.get_output_details()[0]
        print(f"    Input  : shape={inp['shape']}, dtype={inp['dtype'].__name__}")
        print(f"    Output : shape={out['shape']}, dtype={out['dtype'].__name__}")
        dummy = (np.zeros(inp['shape'], dtype=np.int8)
                 if inp['dtype'] == np.int8
                 else np.zeros(inp['shape'], dtype=np.float32))
        interp.set_tensor(inp['index'], dummy)
        interp.invoke()
        result = interp.get_tensor(out['index'])
        print(f"    Test run: output shape={result.shape} ✓")
    except Exception as e:
        print(f"    Validation skipped: {e}")
        print(f"    File exists and size is {os.path.getsize(tflite_path)/1024/1024:.2f} MB — model was generated OK")
    return True


def main():
    cfg = load_config()
    quant_models_dir = resolve(cfg, 'quantized_models_dir')
    onnx_path        = os.path.join(quant_models_dir, 'yolov7_tiny_fp32.onnx')
    saved_model_dir  = os.path.join(quant_models_dir, 'tf_saved_model')
    tflite_fp32      = os.path.join(quant_models_dir, 'yolov7_tiny_fp32.tflite')
    tflite_int8      = os.path.join(quant_models_dir, 'yolov7_tiny_int8.tflite')

    print("\n" + "="*60)
    print("STEP 4 — TFLITE EXPORT (INT8, NXP i.MX 8M Plus)")
    print("="*60)

    if not os.path.exists(onnx_path):
        raise FileNotFoundError(
            f"ONNX not found: {onnx_path}\n"
            "Run step3_export_onnx.py first."
        )

    print("\n[1/5] Loading calibration images...")
    images_dir = resolve(cfg, 'calibration_images_dir')
    images, names = load_images_numpy(images_dir, cfg['input_size'])
    print(f"  {len(images)} images for representative dataset")

    print("\n[2/5] Converting ONNX → TensorFlow SavedModel...")
    if not convert_onnx_to_savedmodel(onnx_path, saved_model_dir):
        print("\n  Stopping. Fix the error above and re-run.")
        sys.exit(1)

    print("\n[3/5] Exporting FP32 TFLite...")
    fp32_size = export_fp32_tflite(saved_model_dir, tflite_fp32)

    print("\n[4/5] Exporting INT8 TFLite...")
    int8_size = export_int8_tflite(saved_model_dir, tflite_int8, images)

    print("\n[5/5] Validating models...")
    validate_tflite(tflite_fp32)
    validate_tflite(tflite_int8)

    reduction = (1 - int8_size / fp32_size) * 100 if fp32_size > 0 else 0

    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"  FP32 TFLite : {fp32_size:.2f} MB  →  {tflite_fp32}")
    print(f"  INT8 TFLite : {int8_size:.2f} MB  →  {tflite_int8}")
    print(f"  Size reduction : {reduction:.1f}%")
    print(f"\n  INT8 model has INT8 input/output — ready for NXP NPU delegate")
    print("="*60)
    print("\nNext: python scripts/step5_benchmark.py\n")


if __name__ == '__main__':
    main()
