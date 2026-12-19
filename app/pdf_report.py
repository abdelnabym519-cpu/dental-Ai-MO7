"""RTL Arabic PDF report generation for dental-Ai MO7.

Reporting layer only: no web-framework imports. Arabic text is shaped with
arabic-reshaper + python-bidi and drawn with reportlab using the first font
found in a Windows-first fallback chain (Arial, Tahoma, Segoe UI, then
DejaVu Sans on other systems, then Helvetica).
"""
import io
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

FONT_CANDIDATES = (
    'C:/Windows/Fonts/arial.ttf',
    'C:/Windows/Fonts/tahoma.ttf',
    'C:/Windows/Fonts/segoeui.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
)
FONT_NAME = 'Helvetica'  # last resort: no Arabic glyphs, but the PDF still builds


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


def _draw_right(doc, text, y, size, width, margin, fill='#203239'):
    doc.setFont(FONT_NAME, size)
    doc.setFillColor(fill)
    doc.drawRightString(width - margin, y, rtl(text))


def _draw_ltr(doc, text, y, size, margin, fill='#7b8a8f'):
    doc.setFont(FONT_NAME, size)
    doc.setFillColor(fill)
    doc.drawString(margin, y, str(text))


def generate_pdf(detections, models_used=(), timings=None, image_bytes=None, filename=''):
    """Build the RTL Arabic PDF report and return its bytes.

    ``detections`` are localized through labels_ar.localize_detections(); a
    detection carrying label_ar keeps it. ``models_used`` is an iterable of
    mapping-like model reports; ``timings`` is a mapping with inference_ms,
    total_ms and per_model_ms. ``image_bytes`` is an optional PNG/JPEG of the
    annotated viewer.
    """
    font = _register_font()
    detections = localize_detections(detections)
    buffer = io.BytesIO()
    doc = pdf_canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    margin = 18 * mm
    y = height - 20 * mm

    _draw_right(doc, 'تقرير تحليل الأشعة البانورامية', y, 17, width, margin)
    y -= 8 * mm
    _draw_right(doc, 'dental-Ai MO7 - لأغراض المراجعة البحثية فقط', y, 9, width, margin, '#7b8a8f')
    y -= 10 * mm
    if filename:
        _draw_ltr(doc, filename, y, 9, margin)
        y -= 5 * mm
    _draw_ltr(doc, datetime.now().strftime('%Y-%m-%d %H:%M'), y, 8, margin, '#a0abad')
    y -= 10 * mm

    def heading(text):
        nonlocal y
        _draw_right(doc, text, y, 12, width, margin)
        y -= 6 * mm

    def line(left_text, right_text):
        nonlocal y
        if y < 18 * mm:
            doc.showPage()
            y = height - 20 * mm
        _draw_right(doc, right_text, y, 10, width, margin)
        _draw_ltr(doc, left_text, y, 9, margin)
        y -= 5.5 * mm

    if models_used:
        heading('النماذج المستخدمة')
        for model in models_used:
            name = model.get('model_name') or model.get('model_id') or ''
            status = model.get('status') or ''
            count = model.get('detections', 0)
            line(f'{model.get("model_id", "")} · {status} · {count}', name)

    if timings:
        heading('التوقيتات')
        line(f'{timings.get("total_ms", 0)} ms', 'الوقت الكلي')
        line(f'{timings.get("inference_ms", 0)} ms', 'وقت الاستدلال')
        for model_id, value in (timings.get('per_model_ms') or {}).items():
            line(f'{value} ms', model_id)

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

    if image_bytes:
        if y < 80 * mm:
            doc.showPage()
            y = height - 20 * mm
        heading('الصورة المشروحة')
        try:
            image = ImageReader(io.BytesIO(image_bytes))
            iw, ih = image.getSize()
            max_width = width - 2 * margin
            scale = min(1.0, max_width / iw, (y - 20 * mm) / ih)
            doc.drawImage(image, margin, y - ih * scale, iw * scale, ih * scale)
            y -= ih * scale + 8 * mm
        except Exception:
            _draw_right(doc, 'تعذر تضمين الصورة في التقرير.', y, 9, width, margin, '#86979b')
            y -= 6 * mm

    if y < 22 * mm:
        doc.showPage()
        y = height - 20 * mm
    _draw_right(doc, 'لا تُستخدم هذه النتائج للتشخيص أو اتخاذ قرار علاجي دون مراجعة طبيب أسنان مؤهل.',
                12 * mm, 8, width, margin, '#86979b')
    _draw_ltr(doc, f'dental-Ai MO7 · {font}', 12 * mm, 7, margin, '#a0abad')
    doc.save()
    return buffer.getvalue()
