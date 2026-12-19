import base64
import binascii
import io
import logging
import time
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError

from .analytics_store import AnalyticsStore, compute_detection_metrics
from .assistant import answer as assistant_answer
from .batch_queue import BatchQueue
from .chart_mapping import map_detections_to_fdi
from .compare import compare_analyses
from .config import CONFIDENCE, IOU, MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES, STATIC_PATH
from .inference import get_multi_detector
from .labels_ar import label_map
from .pdf_report import generate_pdf
from .quality import assess_quality
from .schemas import (AnalysisPayload, AnalysisResponse, AssistantRequest, ChartRequest,
                      CompareRequest, EvaluationRequest, PdfReportRequest, XaiHeatmapRequest)
from .xai import anomaly_indicators, generate_heatmap


class Utf8JSONResponse(JSONResponse):
    """JSON always advertised as UTF-8 (PowerShell 5.1 reads Arabic via the charset)."""
    media_type = 'application/json; charset=utf-8'


app = FastAPI(title="dental-Ai MO7", default_response_class=Utf8JSONResponse)
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return Utf8JSONResponse(status_code=exc.status_code, content={'detail': exc.detail})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return Utf8JSONResponse(status_code=422, content={'detail': jsonable_encoder(exc.errors())})


@app.get('/')
def index():
    return FileResponse(STATIC_PATH, media_type='text/html; charset=utf-8')


def _load_image(raw):
    """Decode uploaded image bytes within the shared size/pixel limits."""
    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, 'Image exceeds the pixel limit.')
            return ImageOps.exif_transpose(source).convert('RGB')
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, 'Invalid or unsupported image.') from exc


def _record_analysis(body):
    """Persist a finished analysis for history/analytics; never breaks the response."""
    try:
        stored = [dict(detection) for detection in body['detections']]
        for flag in anomaly_indicators(stored, (body['width'], body['height'])):
            stored[flag['detection_index']]['needs_review'] = True
        _store.record_analysis(dict(filename=body['filename'], detections=stored,
                                    timings=body['timings'], width=body['width'],
                                    height=body['height'],
                                    per_model_ms=body['timings'].get('per_model_ms')))
    except Exception:
        logging.exception('analysis history recording failed')


_store = AnalyticsStore()


def _analyze_batch_item(item, confidence, iou, models):
    filename, raw = item
    image = _load_image(raw)
    selection = [token.strip() for token in (models or '').split(',') if token.strip()]
    selection = None if (not selection or selection == ['all']) else selection
    outcome = get_multi_detector().analyze(image, confidence, iou, selection)
    return dict(filename=filename, width=image.width, height=image.height,
                classes=outcome['classes'], detections=outcome['detections'],
                models=outcome['models'],
                timings=dict(inference_ms=round(outcome['timings_ms'], 2),
                             per_model_ms={k: round(v, 2) for k, v in outcome['per_model_ms'].items()}))


_batch_queue = BatchQueue(_store, _analyze_batch_item)


def _rss_mb():
    """Server process RSS in MB (Windows process counters; resource elsewhere)."""
    try:
        import ctypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                        ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                        ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return round(counters.WorkingSetSize / (1024 * 1024), 1)
    except Exception:
        try:
            import resource
            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        except Exception:
            return None


@app.get('/health')
def health():
    report = get_multi_detector().report()
    return {'status': 'ok', 'models': sum(1 for model in report['models'] if model['status'] == 'loaded'),
            'rss_mb': _rss_mb()}


@app.get('/models')
def models():
    return get_multi_detector().report()


@app.get('/labels')
def labels():
    """Class-name -> Arabic label map (the UI's shared Arabic resolver source)."""
    return label_map()


def _decode_report_image(value):
    """Decode the report image (data URL or raw base64); None when empty."""
    if not value:
        return None
    data = value.split(',', 1)[1] if value.startswith('data:') and ',' in value else value
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(400, 'Invalid base64 image data.') from exc
    if not raw:
        return None
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, 'Image exceeds the 20 MB limit.')
    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, 'Image exceeds the pixel limit.')
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, 'Invalid or unsupported image.') from exc
    return raw


@app.post('/report/pdf')
def report_pdf(payload: PdfReportRequest):
    """Build the RTL Arabic PDF report for the current analysis."""
    data = payload.model_dump(exclude_unset=True)
    pdf_bytes = generate_pdf(
        data.get('detections') or [], data.get('models_used') or (), data.get('timings'),
        _decode_report_image(payload.image_base64), data.get('filename') or '',
        original_bytes=_decode_report_image(payload.original_image_base64),
        heatmap_bytes=_decode_report_image(payload.heatmap_image_base64),
        segmentation=data.get('segmentation'), chart=data.get('chart'),
        comparison=data.get('comparison'), model_meta=data.get('model_meta'))
    return Response(content=pdf_bytes, media_type='application/pdf',
                    headers={'Content-Disposition': 'attachment; filename="dental_report.pdf"'})


@app.post('/quality')
def quality(file: UploadFile = File(...)):
    """Assess image quality (blur/brightness/contrast/resolution) without inference."""
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, 'Image exceeds the 20 MB limit.')
    try:
        image = _load_image(data)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(400, 'Invalid or unsupported image.') from exc
    return assess_quality(image)


@app.post('/xai/heatmap')
def xai_heatmap(payload: XaiHeatmapRequest):
    """Generate the Grad-CAM-style saliency overlay for image + detections."""
    raw = _decode_report_image(payload.image_base64)
    if raw is None:
        raise HTTPException(400, 'An image is required.')
    try:
        image = Image.open(io.BytesIO(raw)).convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(400, 'Invalid or unsupported image.') from exc
    detections = [d.model_dump(exclude_unset=True) for d in payload.detections]
    result = generate_heatmap(image, detections, alpha=min(1.0, max(0.0, payload.alpha)))
    result['anomalies'] = anomaly_indicators(detections, image.size)
    return result


@app.post('/chart/fdi')
def chart_fdi(payload: ChartRequest):
    """Map detections to the approximate FDI tooth chart summary."""
    detections = [d.model_dump(exclude_unset=True) for d in payload.detections]
    return map_detections_to_fdi(detections, payload.width, payload.height)


@app.post('/compare')
def compare(payload: CompareRequest):
    """Compare baseline vs follow-up analyses (new/changed/unchanged/resolved)."""
    return compare_analyses(payload.baseline.model_dump(exclude_unset=True),
                            payload.follow_up.model_dump(exclude_unset=True))


@app.post('/batch')
def batch(files: List[UploadFile] = File(...), models: str = Form('all'),
          confidence: float = Form(CONFIDENCE), iou: float = Form(IOU)):
    """Queue multiple X-rays for sequential CPU processing."""
    if not 0 <= confidence <= 1 or not 0 <= iou <= 1:
        raise HTTPException(422, 'Confidence and IoU must be between 0 and 1.')
    if len(files) > 20:
        raise HTTPException(413, 'A batch is limited to 20 images.')
    items = []
    for upload in files:
        raw = upload.file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, 'Image exceeds the 20 MB limit.')
        items.append(((upload.filename or 'image'), raw))
    if not items:
        raise HTTPException(422, 'At least one image is required.')
    job_id = _batch_queue.submit(items, confidence, iou, models)
    return {'job_id': job_id, 'total': len(items), 'status': 'running'}


@app.get('/batch/{job_id}')
def batch_status(job_id: str):
    """Poll batch status and per-image results."""
    job = _store.get_batch_job(job_id)
    if job is None:
        raise HTTPException(404, 'Unknown batch job.')
    return job


@app.get('/analytics')
def analytics():
    """Aggregated analytics for the dashboard (from the local SQLite store)."""
    return _store.analytics_summary()


@app.get('/history')
def history(limit: int = 20):
    """Recent analyses for comparison selection."""
    return _store.list_history(limit=max(1, min(int(limit), 100)))


@app.get('/models/dashboard')
def models_dashboard():
    """Model management view: status, classes, fingerprint, latency, memory."""
    detector = get_multi_detector()
    report = detector.report()
    latency = {}
    for item in _store.list_history(limit=500):
        for model_id, value in (item.get('per_model_ms') or {}).items():
            latency.setdefault(model_id, []).append(float(value or 0))
    items = []
    for model in report['models']:
        values = latency.get(model['id']) or []
        spec = getattr(detector, '_by_id', {}).get(model['id'])
        fingerprint = None
        if spec is not None and spec.file is not None and spec.file.is_file():
            stat = spec.file.stat()
            fingerprint = f'{stat.st_size}:{stat.st_mtime_ns}'
        items.append({**model,
                      'avg_latency_ms': round(sum(values) / len(values), 2) if values else None,
                      'fingerprint': fingerprint})
    import onnxruntime
    return dict(models=items, warnings=report.get('warnings', []),
                runtime=dict(provider='CPUExecutionProvider',
                             onnxruntime=onnxruntime.__version__,
                             rss_mb=_rss_mb(), evaluations=len(_store.list_evaluations())))


@app.get('/evaluations')
def evaluations_list():
    """Stored evaluation metrics, or an honest empty state."""
    items = _store.list_evaluations()
    return dict(evaluations=items, ready=bool(items),
                note='' if items else 'لا توجد بيانات تقييم مرفوعة بعد')


@app.post('/evaluations')
def evaluations_create(payload: EvaluationRequest):
    """Ingest real metrics, or compute them from predictions + ground truth."""
    if payload.metrics:
        metrics = dict(payload.metrics)
    elif payload.predictions is not None and payload.ground_truth is not None:
        metrics = compute_detection_metrics(payload.predictions, payload.ground_truth,
                                            payload.iou_threshold)
    else:
        raise HTTPException(422, 'Provide "metrics", or both "predictions" and "ground_truth".')
    return dict(id=_store.save_evaluation(payload.name, metrics),
                name=payload.name, metrics=metrics)


@app.post('/assistant/ask')
def assistant_ask(payload: AssistantRequest):
    """Grounded Arabic Q&A strictly over the current analysis/comparison JSON."""
    analysis = payload.analysis.model_dump(exclude_unset=True) if payload.analysis else None
    return assistant_answer(payload.question, analysis, payload.comparison)


@app.post('/analyze', response_model=AnalysisResponse, response_model_exclude_unset=True)
def analyze(file: UploadFile = File(...), confidence: float = Form(CONFIDENCE), iou: float = Form(IOU),
            models: str = Form('all')):
    start = time.perf_counter()
    if not 0 <= confidence <= 1 or not 0 <= iou <= 1:
        raise HTTPException(422, 'Confidence and IoU must be between 0 and 1.')
    raw = (models or '').strip()
    selection = [token.strip() for token in raw.split(',') if token.strip()] if raw else []
    if raw and not selection:
        raise HTTPException(422, 'Models must be "all" or comma-separated model ids.')
    if 'all' in selection:
        selection = None
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, 'Image exceeds the 20 MB limit.')
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, 'Image exceeds the pixel limit.')
            image = ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, 'Invalid or unsupported image.') from exc
    try:
        outcome = get_multi_detector().analyze(image, confidence, iou, selection)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logging.exception('Model loading or inference failed')
        raise HTTPException(500, 'Models could not be loaded or run. Check the server logs and model format.') from exc
    if not any(model['status'] == 'ok' for model in outcome['models']):
        detail = '; '.join(filter(None, (model['warning'] for model in outcome['models'])))
        raise HTTPException(503, detail or 'No ONNX model is available. Place best.onnx in the model folder or add model/models.json.')
    body = dict(filename=Path((file.filename or 'image').replace('\\', '/')).name,
                width=image.width, height=image.height, classes=outcome['classes'],
                detections=outcome['detections'],
                timings=dict(inference_ms=round(outcome['timings_ms'], 2),
                             total_ms=round((time.perf_counter() - start) * 1000, 2),
                             per_model_ms={key: round(value, 2) for key, value in outcome['per_model_ms'].items()}),
                models=[{**model, 'timings_ms': round(model['timings_ms'], 2) if model['timings_ms'] is not None else None}
                        for model in outcome['models']])
    _record_analysis(body)
    return body
