# dental-Ai MO7

Research/prototype only; not a medical device. Outputs of the `mo7_core` and `dental_002` models are **not a medical diagnosis**: they must not be used for diagnosis or treatment decisions and require review by a qualified dental specialist. No model or clinical validation is included.

## Windows 10 (CPU)

Open PowerShell in this folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Place your compatible model at model\best.onnx
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Image uploads are limited to 20 MB and 40 million pixels. Data stays on the local server; downloaded JSON contains the filename and results.

The model must be a float32 YOLO11-style detection ONNX export with a 640×640 NCHW input, raw output `[1, 4 + classes, anchors]` (or transposed), and Ultralytics `names` metadata. It must not include embedded NMS, objectness, segmentation, or end-to-end output. Class names are read from metadata, including for compatible 3-class models; other architectures require conversion or adaptation. A model is not supplied. Reload the server after changing the model. Multi-model runs are configured in `model/models.json` (`mo7_core`, `dental_002`), where each model's `class_prefix` namespaces its class names (e.g. `mo7_caries`) so `detections.json` keys stay stable across models; without the manifest, `*.onnx` files in `model/` are auto-discovered. `training/train_colab.ipynb` exports a compatible model; edit `training/data.yaml` for your dataset.

For tests, install the development-only tools separately: `pip install pytest httpx`, then run `python -m pytest -q`. The tests use a fake detector and do not verify model accuracy.
