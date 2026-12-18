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

The model must be a float32 YOLO-style ONNX export with a 640×640 NCHW input, raw output `[1, 4 + classes, anchors]` (or transposed), and Ultralytics `names` metadata. It must not include embedded NMS, objectness, or end-to-end output. Segmentation exports (YOLOv8-seg style, with a second proto/mask output) are supported for the research models; each detection then carries a `mask` field with an RLE mask at the original image size. Class names are read from metadata, including for compatible 3-class models; other architectures require conversion or adaptation. A model is not supplied. Reload the server after changing the model. Multi-model runs are configured in `model/models.json` (`mo7_core`, `dental_002`), where each model's `class_prefix` namespaces its class names (e.g. `mo7_caries`) so `detections.json` keys stay stable across models; without the manifest, `*.onnx` files in `model/` are auto-discovered. `training/train_colab.ipynb` exports a compatible model; edit `training/data.yaml` for your dataset.

For tests, install the development-only tools separately: `pip install pytest httpx`, then run `python -m pytest -q`. The tests use a fake detector and do not verify model accuracy.

## The 11 specialized models

`model/models.json` declares 14 models: `mo7_core`, `dental_002`, `loki_31_seg`, and the 11
specialized models below. Nine of the 11 are **derived views** of `loki_31_seg`: they need no
separate weights file, run through the single loki session (lazy, one session at a time), and
return only the detections of their mapped loki class. Two have **no trained weights** and stay
disabled until a dedicated model is trained.

| id | Arabic `name` | kind | source (loki class index) |
|---|---|---|---|
| missing_tooth | فقدان الأسنان | derived | Missing teeth (6) |
| fractured_tooth | كسور الأسنان | derived | Fracture teeth (14) |
| bone_loss | فقدان عظام الفك | derived | Bone Loss (13) |
| cyst | الأكياس الفكية | derived | Cyst (28) |
| retained_root | بقايا جذور الأسنان | derived | Retained root (8) |
| root_canal_treatment | علاج العصب | derived | Root Canal Treatment (9) |
| dental_crown | تيجان الأسنان | derived | Crown (1) |
| dental_filling | حشوات الأسنان | derived | Filling (2) |
| root_resorption | امتصاص جذور الأسنان | derived | Root resorption (29) |
| supernumerary_tooth | الأسنان الزائدة | needs weights | — (no loki class maps to it) |
| dental_calculus | جير الأسنان | needs weights | — (no loki class maps to it) |

Derived models require `models/loki_31_seg.onnx`; without it they report `missing` (and `/analyze`
returns 503 for them). The two "needs weights" models report `no_weights` and are skipped in `all`
selections. Class names and order come from the ONNX metadata; `config/loki_31_classes.json` adds
the Arabic labels and the `mapped_mo7_11` bridge.

## Run locally on Windows with the loki weights

```powershell
# 1. Weights: place the YOLOv8x-seg 31-class export at:
#       models\loki_31_seg.onnx        (create the models\ folder if needed)
#    model\dental_002_refined.onnx is optional (for the dental_002 model).

# 2. Regenerate the class config from the weights metadata (keeps Arabic labels/mappings):
python scripts\sync_loki_classes.py

# 3. Start the server:
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 4. Smoke check with a panoramic image (status codes, classes found, latency, cache hit, memory):
python scripts\smoke_local.py path\to\panoramic.png
```

Open http://127.0.0.1:8000 for the interface. JSON responses are UTF-8 (`charset=utf-8`), so
PowerShell 5.1's `Invoke-RestMethod` prints Arabic class names correctly.
