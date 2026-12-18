import io
import logging
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import CONFIDENCE, IOU, MAX_IMAGE_PIXELS, MAX_UPLOAD_BYTES, STATIC_PATH
from .inference import get_detector
from .schemas import AnalysisResponse

app = FastAPI(title="dental-Ai MO7")
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


@app.get('/')
def index():
    return FileResponse(STATIC_PATH, media_type='text/html; charset=utf-8')


@app.post('/analyze', response_model=AnalysisResponse)
def analyze(file: UploadFile = File(...), confidence: float = Form(CONFIDENCE), iou: float = Form(IOU)):
    start = time.perf_counter()
    if not 0 <= confidence <= 1 or not 0 <= iou <= 1:
        raise HTTPException(422, 'Confidence and IoU must be between 0 and 1.')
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
        detector = get_detector()
        detections, inference_ms = detector.analyze(image, confidence, iou)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logging.exception('Model loading or inference failed')
        raise HTTPException(500, 'Model could not be loaded or run. Check the server logs and model format.') from exc
    return dict(filename=Path((file.filename or 'image').replace('\\', '/')).name,
                width=image.width, height=image.height, classes=detector.names,
                detections=detections, timings=dict(inference_ms=round(inference_ms, 2),
                total_ms=round((time.perf_counter() - start) * 1000, 2)))
