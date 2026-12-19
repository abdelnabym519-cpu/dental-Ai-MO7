"""Interactive FDI dental chart mapping - pure domain module (no FastAPI).

Maps normalized detection boxes / segmentation regions to approximate FDI
tooth numbers (11-48) on a panoramic layout and builds per-tooth health
summaries. Panoramic convention: the patient's RIGHT side appears on the
image LEFT. Localization is APPROXIMATE and assistive only - it must never be
treated as a clinical tooth identification.
"""
import time

UPPER = (1, 2)   # FDI quadrants upper right (1x) / upper left (2x)
LOWER = (4, 3)   # panoramic: image-left lower = quadrant 4, image-right lower = 3
ARCH_THRESHOLD = 0.45  # cy < 0.45 upper arch, cy > 0.55 lower arch, else nearest

APPROXIMATE_NOTE_AR = ('تحديد تقريبي استرشادي للمواقع بنظام FDI وفق تخطيط الأشعة '
                       'البانورامية — يتطلب مراجعة الطبيب المختص.')


def fdi_for_point(x, y):
    """Approximate FDI number for normalized image coordinates (0..1)."""
    if y < ARCH_THRESHOLD or (y <= 0.55 and y < 0.5):
        quadrant = UPPER[0] if x < 0.5 else UPPER[1]
    else:
        quadrant = LOWER[0] if x < 0.5 else LOWER[1]
    if x < 0.5:  # image-left = patient right: tooth 8 at far edge, 1 near center
        index = 8 - min(7, int((x / 0.5) * 8))
    else:        # image-right = patient left: tooth 1 near center, 8 at far edge
        index = 1 + min(7, int(((x - 0.5) / 0.5) * 8))
    return quadrant * 10 + index


def all_fdi_teeth():
    """The 28 permanent teeth in display order (upper row, then lower row)."""
    upper = list(range(18, 10, -1)) + list(range(21, 29))
    lower = list(range(48, 40, -1)) + list(range(31, 39))
    return upper + lower


def map_detections_to_fdi(detections, width, height, timestamp=None):
    """Build per-tooth summaries from detections on a width x height image."""
    timestamp = timestamp or time.strftime('%Y-%m-%d %H:%M:%S')
    teeth = {}
    for detection in detections or ():
        box = detection.get('box') or {}
        x1, y1 = float(box.get('x1', 0)), float(box.get('y1', 0))
        x2, y2 = float(box.get('x2', 0)), float(box.get('y2', 0))
        if width <= 0 or height <= 0:
            continue
        cx = min(1.0, max(0.0, (x1 + x2) / 2.0 / width))
        cy = min(1.0, max(0.0, (y1 + y2) / 2.0 / height))
        tooth = fdi_for_point(cx, cy)
        entry = teeth.setdefault(tooth, dict(fdi=tooth, status='needs_review',
                                             conditions=[], labels_ar=[],
                                             max_confidence=0.0, model_ids=[],
                                             timestamp=timestamp))
        name = detection.get('class_name') or detection.get('label') or '?'
        entry['conditions'].append(name)
        label = detection.get('label_ar') or detection.get('label') or name
        if label not in entry['labels_ar']:
            entry['labels_ar'].append(label)
        entry['max_confidence'] = max(entry['max_confidence'], float(detection.get('confidence') or 0.0))
        model_id = detection.get('model_id') or ''
        if model_id and model_id not in entry['model_ids']:
            entry['model_ids'].append(model_id)
    healthy = [tooth for tooth in all_fdi_teeth() if tooth not in teeth]
    return dict(approximate=True, note=APPROXIMATE_NOTE_AR, timestamp=timestamp,
                teeth={str(key): teeth[key] for key in sorted(teeth)},
                healthy_teeth=healthy)
