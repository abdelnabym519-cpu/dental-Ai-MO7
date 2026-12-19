import base64
import binascii
import io
import logging
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import CONFIDENCE, IOU, MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES, STATIC_PATH
from .inference import get_multi_detector
from .labels_ar import label_map
from .pdf_report import generate_pdf
from .schemas import AnalysisResponse, PdfReportRequest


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
    pdf_bytes = generate_pdf(data.get('detections') or [], data.get('models_used') or (),
                             data.get('timings'), _decode_report_image(payload.image_base64),
                             data.get('filename') or '')
    return Response(content=pdf_bytes, media_type='application/pdf',
                    headers={'Content-Disposition': 'attachment; filename="dental_report.pdf"'})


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
    return dict(filename=Path((file.filename or 'image').replace('\\', '/')).name,
                width=image.width, height=image.height, classes=outcome['classes'],
                detections=outcome['detections'],
                timings=dict(inference_ms=round(outcome['timings_ms'], 2),
                             total_ms=round((time.perf_counter() - start) * 1000, 2),
                             per_model_ms={key: round(value, 2) for key, value in outcome['per_model_ms'].items()}),
                models=[{**model, 'timings_ms': round(model['timings_ms'], 2) if model['timings_ms'] is not None else None}
                        for model in outcome['models']])
