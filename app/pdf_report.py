"""RTL Arabic PDF report generation for dental-Ai MO7.

Reporting layer only: no web-framework imports. Arabic text is shaped with
arabic-reshaper + python-bidi and drawn with reportlab using the first font
found in a Windows-first fallback chain (Arial, Tahoma, Segoe UI, then
DejaVu Sans on other systems, then Helvetica). Supports the annotated
image, the original image, an optional XAI heatmap, segmentation / FDI
chart / comparison summaries, model metadata, and a verification hash with
a QR code when the optional `qrcode` package is available (text hash
fallback otherwise).
"""
import hashlib
import io
import json
from datetime import datetime

import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdf_canvas

from .labels_ar import localize_detections, translate_label_ar

try:  # optional dependency: QR code in the report footer
    import qrcode
except ImportError:  # pragma: no cover - graceful fallback to the text hash
    qrcode = None

FONT_CANDIDATES = (
    'C:/Windows/Fonts/arial.ttf',
    'C:/Windows/Fonts/tahoma.ttf',
    'C:/Windows/Fonts/segoeui.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
)
FONT_NAME = 'Helvetica'  # last resort: no Arabic glyphs, but the PDF still builds

DISCLAIMER_AR = 'لأغراض بحثية واسترشادية فقط وليس تشخيصاً طبياً'
REVIEW_NOTE_AR = 'لا تُستخدم هذه النتائج للتشخيص أو اتخاذ قرار علاجي دون مراجعة طبيب أسنان مؤهل.'


def _register_font():
    global FONT_NAME
    if FONT_NAME != 'Helvetica':
        return FONT_NAME
    for path in FONT_CANDIDATES:
        try:
            pdfmetrics.registerFont(TTFont('DentalSans', path))
            FONT_NAME = 'DentalSans'
            return FONT_NAME
        except Exception:
            continue
    return FONT_NAME


def rtl(text):
    """Shape an Arabic string for right-to-left drawing."""
    return get_display(arabic_reshaper.reshape(str(text)))


def verification_hash(payload):
    """Stable SHA-256 fingerprint of the report payload."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def qr_png(text):
    """QR PNG bytes for text, or None when qrcode is unavailable."""
    if qrcode is None:
        return None
    buffer = io.BytesIO()
    qrcode.make(text).save(buffer, format='PNG')
    return buffer.getvalue()


def _draw_right(doc, text, y, size, width, margin, fill='#203239'):
    doc.setFont(FONT_NAME, size)
    doc.setFillColor(fill)
    doc.drawRightString(width - margin, y, rtl(text))


def _draw_ltr(doc, text, y, size, margin, fill='#7b8a8f'):
    doc.setFont(FONT_NAME, size)
    doc.setFillColor(fill)
    doc.drawString(margin, y, str(text))


def generate_pdf(detections, models_used=(), timings=None, image_bytes=None, filename='',
                 original_bytes=None, heatmap_bytes=None, segmentation=None,
                 chart=None, comparison=None, model_meta=None):
    """Build the RTL Arabic PDF report and return its bytes.

    ``detections`` are localized through labels_ar.localize_detections(); a
    detection carrying label_ar keeps it. All extra sections are optional and
    appear only when their data is provided.
    """
    font = _register_font()
    detections = localize_detections(detections)
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M')
    digest = verification_hash(dict(filename=filename, detections=detections,
                                    models_used=list(models_used) if models_used else [],
                                    timings=dict(timings or {}), timestamp=timestamp))
    buffer = io.BytesIO()
    doc = pdf_canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    margin = 18 * mm
    y = height - 20 * mm

    def space(needed):
        nonlocal y
        if y < needed:
            doc.showPage()
            y = height - 20 * mm

    def heading(text):
        nonlocal y
        space(14 * mm)
        _draw_right(doc, text, y, 12, width, margin)
        y -= 6 * mm

    def line(left_text, right_text):
        nonlocal y
        space(10 * mm)
        _draw_right(doc, right_text, y, 10, width, margin)
        _draw_ltr(doc, left_text, y, 9, margin)
        y -= 5.5 * mm

    def image_block(data, caption):
        nonlocal y
        if not data:
            return
        space(80 * mm)
        heading(caption)
        try:
            image = ImageReader(io.BytesIO(data))
            iw, ih = image.getSize()
            scale = min(1.0, (width - 2 * margin) / iw, (y - 18 * mm) / ih)
            doc.drawImage(image, margin, y - ih * scale, iw * scale, ih * scale)
            y -= ih * scale + 8 * mm
        except Exception:
            _draw_right(doc, 'تعذر تضمين الصورة في التقرير.', y, 9, width, margin, '#86979b')
            y -= 6 * mm

    _draw_right(doc, 'تقرير تحليل الأشعة البانورامية', y, 17, width, margin)
    y -= 8 * mm
    _draw_right(doc, 'dental-Ai MO7 - لأغراض المراجعة البحثية فقط', y, 9, width, margin, '#7b8a8f')
    y -= 10 * mm
    if filename:
        _draw_ltr(doc, filename, y, 9, margin)
        y -= 5 * mm
    _draw_ltr(doc, timestamp, y, 8, margin, '#a0abad')
    y -= 10 * mm

    if models_used:
        heading('النماذج المستخدمة')
        for model in models_used:
            name = model.get('model_name') or model.get('model_id') or ''
            status = model.get('status') or ''
            count = model.get('detections', 0)
            line(f'{model.get("model_id", "")} · {status} · {count}', name)

    if model_meta:
        heading('بيانات النماذج والإصدارات')
        for meta in model_meta:
            left = ' · '.join(str(meta.get(key, '')) for key in ('id', 'version', 'classes', 'provider'))
            line(left, meta.get('name') or meta.get('id') or '')

    if timings:
        heading('التوقيتات')
        line(f'{timings.get("total_ms", 0)} ms', 'الوقت الكلي')
        line(f'{timings.get("inference_ms", 0)} ms', 'وقت الاستدلال')
        for model_id, value in (timings.get('per_model_ms') or {}).items():
            line(f'{value} ms', model_id)

    if segmentation:
        heading('ملخص التجزئة (Segmentation)')
        summary = segmentation.get('summary_ar') or segmentation.get('summary')
        if summary:
            line('', summary)
        for item in segmentation.get('classes') or []:
            line(str(item.get('count', '')), item.get('label') or item.get('class_name') or '')

    if chart:
        heading('مخطط الأسنان FDI (تقريبي)')
        if chart.get('note'):
            line('', chart['note'])
        for fdi, tooth in sorted((chart.get('teeth') or {}).items()):
            labels = '، '.join(tooth.get('labels_ar') or tooth.get('conditions') or [])
            line(f"{tooth.get('max_confidence', 0):.2f} · {','.join(tooth.get('model_ids') or [])}",
                 f'سن {fdi}: {labels}')

    if comparison:
        heading('ملخص المقارنة الزمنية')
        if comparison.get('summary_ar'):
            line('', comparison['summary_ar'])
        for key in ('new_findings', 'changed_findings', 'unchanged_findings', 'resolved_findings'):
            if comparison.get(key):
                line(str(len(comparison[key])), comparison.get('summaries', {}).get(key, key))

    heading(f'النتائج ({len(detections)})')
    if not detections:
        _draw_right(doc, 'لا توجد نتائج للعرض', y, 10, width, margin, '#86979b')
        y -= 6 * mm
    for detection in detections:
        label = detection.get('label_ar') or translate_label_ar(detection.get('class_name', ''))
        confidence = detection.get('confidence')
        percent = f'{round(float(confidence) * 100)}%' if confidence is not None else ''
        box = detection.get('box') or {}
        box_text = ' '.join(str(box.get(axis, '')) for axis in ('x1', 'y1', 'x2', 'y2'))
        line(f'{detection.get("class_name", "")} · {percent}', label)
        if box_text.strip():
            line(f'box: {box_text}', '')
        for field in ('mapped_mo7_11', 'model_name'):
            if detection.get(field):
                line(f'{field}: {detection[field]}', '')

    image_block(image_bytes, 'الصورة المشروحة')
    image_block(original_bytes, 'الصورة الأصلية')
    image_block(heatmap_bytes, 'خريطة التفسير الحراري (XAI)')

    space(40 * mm)
    heading('التحقق من التقرير')
    qr = qr_png(f'dental-ai-mo7:{digest}')
    if qr:
        try:
            image = ImageReader(io.BytesIO(qr))
            size = 24 * mm
            doc.drawImage(image, width - margin - size, y - size, size, size)
            y -= size + 6 * mm
        except Exception:
            qr = None
    if not qr:
        line('', 'بصمة التحقق (SHA-256):')
    _draw_ltr(doc, digest, y, 6, margin)
    y -= 6 * mm

    space(16 * mm)
    _draw_right(doc, DISCLAIMER_AR, 12 * mm, 9, width, margin, '#86979b')
    _draw_right(doc, REVIEW_NOTE_AR, 7 * mm, 8, width, margin, '#86979b')
    _draw_ltr(doc, f'dental-Ai MO7 · {font}', 7 * mm, 7, margin, '#a0abad')
    doc.save()
    return buffer.getvalue()
