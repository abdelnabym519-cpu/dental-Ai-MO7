"""Explainable AI & confidence calibration - pure domain module (no FastAPI).

Lightweight CPU saliency overlays: detection boxes (and RLE segmentation
masks when present) drive a Gaussian "Grad-CAM-style" heatmap that is blended
over the original image and returned as a base64 PNG. Also provides bounded
confidence calibration and anomaly indicators that flag findings needing
manual clinician review.
"""
import base64
import io

import numpy as np
from PIL import Image

LOW_CONFIDENCE = 0.15
HIGH_CONFIDENCE = 0.995
TINY_AREA_FRACTION = 0.001
HUGE_AREA_FRACTION = 0.60


def rle_decode(mask):
    """Decode {"size": [h, w], "counts": [...]} to a boolean numpy array."""
    flat, value = [], 0
    for run in mask.get('counts', []):
        flat.extend([value] * int(run))
        value ^= 1
    array = np.array(flat, dtype=np.uint8)
    h, w = mask['size']
    if array.size < h * w:
        array = np.concatenate([array, np.zeros(h * w - array.size, dtype=np.uint8)])
    return array.reshape(h, w)[:h, :w].astype(bool)


def _gaussian_blob(canvas, cx, cy, sx, sy, amplitude):
    """Add a Gaussian bump (clipped to ~2.5 sigma) onto the canvas."""
    height, width = canvas.shape
    radius_x = max(2, int(min(sx * 2.5, width)))
    radius_y = max(2, int(min(sy * 2.5, height)))
    x0, x1 = max(0, int(cx - radius_x)), min(width, int(cx + radius_x) + 1)
    y0, y1 = max(0, int(cy - radius_y)), min(height, int(cy + radius_y) + 1)
    if x0 >= x1 or y0 >= y1:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1]
    bump = np.exp(-(((xs - cx) ** 2) / (2.0 * max(sx, 1.0) ** 2)
                    + ((ys - cy) ** 2) / (2.0 * max(sy, 1.0) ** 2)))
    canvas[y0:y1, x0:x1] += amplitude * bump


def saliency_map(image, detections):
    """Detections/masks -> saliency array (0..1) at the original image size."""
    width, height = image.size
    canvas = np.zeros((height, width), dtype=np.float32)
    for detection in detections or ():
        confidence = float(detection.get('confidence') or 0.5)
        mask = detection.get('mask')
        if mask and mask.get('counts'):
            try:
                region = rle_decode(mask)
                if region.shape == (height, width):
                    canvas[region] += confidence
                    continue
            except (ValueError, KeyError, IndexError):
                pass
        box = detection.get('box') or {}
        x1, y1 = float(box.get('x1', 0)), float(box.get('y1', 0))
        x2, y2 = float(box.get('x2', width)), float(box.get('y2', height))
        _gaussian_blob(canvas, (x1 + x2) / 2.0, (y1 + y2) / 2.0,
                       max((x2 - x1) / 2.0, 4.0), max((y2 - y1) / 2.0, 4.0), confidence)
    peak = float(canvas.max())
    return canvas / peak if peak > 0 else canvas


def _colorize(saliency):
    """0..1 saliency -> RGB uint8 hot colormap (dark red -> yellow)."""
    t = np.clip(saliency, 0.0, 1.0)
    red = np.clip(t * 2.2, 0, 1)
    green = np.clip((t - 0.35) * 1.8, 0, 1)
    blue = np.clip(0.25 * (1.0 - t), 0, 1)
    return (np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)


def generate_heatmap(image, detections, alpha=0.45):
    """Blend a saliency heatmap over the image; returns base64 PNG overlay."""
    saliency = saliency_map(image, detections)
    base = np.asarray(image.convert('RGB'), dtype=np.float32)
    overlay = base * (1.0 - alpha) + _colorize(saliency).astype(np.float32) * alpha
    buffer = io.BytesIO()
    Image.fromarray(overlay.astype(np.uint8)).save(buffer, format='PNG')
    encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
    return dict(overlay_base64=f'data:image/png;base64,{encoded}',
                width=image.width, height=image.height,
                detections_covered=len(detections or ()))


def calibrate_confidence(confidence, temperature=1.0):
    """Bounded reliability adjustment: temperature scaling on the logit.

    temperature > 1 softens over-confident scores toward 0.5; < 1 sharpens.
    Result is always clamped to [0, 1].
    """
    confidence = min(1.0, max(0.0, float(confidence)))
    temperature = float(temperature)
    if temperature <= 0:
        raise ValueError('temperature must be positive.')
    if confidence in (0.0, 1.0):
        return confidence
    logit = np.log(confidence / (1.0 - confidence)) / temperature
    calibrated = 1.0 / (1.0 + np.exp(-logit))
    return float(min(1.0, max(0.0, calibrated)))


def temperature_scale(confidences, temperature=1.0):
    """Apply temperature scaling to a list of confidences."""
    return [calibrate_confidence(value, temperature) for value in confidences]


def anomaly_indicators(detections, image_size):
    """Flag unusual findings (confidence/size/distribution) for clinician review."""
    width, height = image_size
    area_total = float(width * height) or 1.0
    class_counts = {}
    for detection in detections or ():
        name = detection.get('class_name') or ''
        class_counts[name] = class_counts.get(name, 0) + 1
    flags = []
    for index, detection in enumerate(detections or ()):
        reasons = []
        confidence = float(detection.get('confidence') or 0.0)
        if confidence < LOW_CONFIDENCE:
            reasons.append('ثقة منخفضة جداً — راجع النتيجة يدوياً.')
        if confidence > HIGH_CONFIDENCE:
            reasons.append('ثقة مرتفعة بشكل غير معتاد — تحقق من النتيجة.')
        box = detection.get('box') or {}
        area = abs(float(box.get('x2', 0)) - float(box.get('x1', 0))) * abs(float(box.get('y2', 0)) - float(box.get('y1', 0)))
        fraction = area / area_total
        if 0 < fraction < TINY_AREA_FRACTION:
            reasons.append('حجم المنطقة صغير جداً مقارنة بالصورة.')
        if fraction > HUGE_AREA_FRACTION:
            reasons.append('المنطقة كبيرة بشكل غير معتاد مقارنة بالصورة.')
        name = detection.get('class_name') or ''
        if class_counts.get(name, 0) > 8:
            reasons.append('تكرار غير معتاد لنفس الفئة في الصورة الواحدة.')
        if reasons:
            flags.append(dict(detection_index=index, class_name=name,
                              confidence=confidence, reasons=reasons))
    return flags
