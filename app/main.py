import io
import logging
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import CONFIDENCE, IOU, MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES, STATIC_PATH
from .inference import get_multi_detector
from .schemas import AnalysisResponse

app = FastAPI(title="dental-Ai MO7")
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


@app.get('/')
def index():
    return FileResponse(STATIC_PATH, media_type='text/html; charset=utf-8')


@app.get('/health')
def health():
    report = get_multi_detector().report()
    return {'status': 'ok', 'models': sum(1 for model in report['models'] if model['status'] == 'loaded')}


@app.get('/models')
def models():
    return get_multi_detector().report()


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
        raise HTTPException(422, str(exc)) from exc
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
