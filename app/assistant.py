"""Grounded AI dental assistant - pure domain module (no FastAPI).

Deterministic, keyword-driven Arabic Q&A that answers STRICTLY from the
current analysis payload (and an optional comparison report). It never
invents diagnoses, never gives clinical certainty, and always attaches a
safety disclaimer.
"""
import time

DISCLAIMER_AR = ('تنبيه: إجاباتي مسترشدة بنتائج التحليل البحثية فقط وليست تشخيصاً '
                 'طبياً — راجع طبيب الأسنان المختص.')

INTENTS = (
    ('locations', ('أين', 'موقع', 'مواقع', 'أسنان', 'سن', 'fdi', 'مخطط')),
    ('review', ('مراجعة', 'خطر', 'غير واض', 'شك', 'شاذ', 'مريب')),
    ('comparison', ('مقارنة', 'قارن', 'تغي', 'تطور', 'فرق', 'قبل', 'بعد')),
    ('timing', ('وقت', 'زمن', 'سرعة', 'استدلال', 'مدة', 'استغرق', 'مللي')),
    ('explain', ('اشرح', 'شرح', 'تفسير', 'وضح', 'معنى', 'ماذا تعني')),
    ('conditions', ('حالات', 'نتائج', 'تشخيص', 'وجد', 'اكتشف', 'ما هي', 'ماذا')),
)


def _detect_intent(question):
    lowered = (question or '').lower()
    for intent, keywords in INTENTS:
        if any(keyword in lowered for keyword in keywords):
            return intent
    return 'unknown'


def _conditions_summary(analysis):
    detections = (analysis or {}).get('detections') or []
    counts = {}
    for detection in detections:
        label = detection.get('label_ar') or detection.get('label') or detection.get('class_name') or '?'
        counts[label] = counts.get(label, 0) + 1
    if not counts:
        return 'لا توجد نتائج مسجّلة في التحليل الحالي.'
    parts = [f'{label} ({count})' for label, count in
             sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
    return 'النتائج المكتشفة في التحليل الحالي: ' + '، '.join(parts) + '.'


def _locations_summary(analysis):
    from .chart_mapping import map_detections_to_fdi

    analysis = analysis or {}
    teeth = map_detections_to_fdi(analysis.get('detections') or (),
                                  float(analysis.get('width') or 0),
                                  float(analysis.get('height') or 0))['teeth']
    if not teeth:
        return 'لا توجد مواقع مسجّلة في التحليل الحالي.'
    parts = [f"سن {fdi}: {'، '.join(item['labels_ar'])}" for fdi, item in sorted(teeth.items())]
    return ('المواقع التقريبية على مخطط FDI (استرشادي): ' + ' | '.join(parts) + '.')


def _review_summary(analysis):
    analysis = analysis or {}
    flagged = [d for d in (analysis.get('detections') or ()) if d.get('needs_review')]
    anomalies = analysis.get('anomalies') or []
    if not flagged and not anomalies:
        return 'لا توجد عناصر معلّمة للمراجعة اليدوية في التحليل الحالي.'
    labels = [d.get('label_ar') or d.get('label') or d.get('class_name') or '?' for d in flagged]
    text = 'عناصر تحتاج مراجعة طبية يدوية: ' + ('، '.join(labels) if labels else 'مؤشرات شذوذ عامة')
    if anomalies:
        text += f' (مؤشرات شذوذ: {len(anomalies)}).'
    return text


def _explain_summary(analysis):
    detections = (analysis or {}).get('detections') or []
    if not detections:
        return 'لا توجد نتائج لتفسيرها في التحليل الحالي.'
    parts = []
    for detection in detections[:10]:
        label = detection.get('label_ar') or detection.get('label') or detection.get('class_name')
        confidence = round(float(detection.get('confidence') or 0) * 100)
        parts.append(f'{label} بثقة {confidence}% ({detection.get("model_id", "")})')
    return 'تفسير النتائج كما وردت في التحليل: ' + '؛ '.join(parts) + '.'


def _comparison_summary(comparison):
    if not comparison:
        return 'لا يوجد تقرير مقارنة مرفق بالسؤال الحالي.'
    if comparison.get('summary_ar'):
        return f'ملخص المقارنة: {comparison["summary_ar"]}.'
    counts = {key: len(comparison.get(key) or ())
              for key in ('new_findings', 'changed_findings', 'unchanged_findings', 'resolved_findings')}
    return ('ملخص المقارنة: ' + '، '.join(f'{key}: {value}' for key, value in counts.items()) + '.')


def _timing_summary(analysis):
    timings = (analysis or {}).get('timings') or {}
    if not timings:
        return 'لا توجد بيانات توقيت في التحليل الحالي.'
    return (f'وقت الاستدلال {timings.get("inference_ms", 0)} مللي ثانية، '
            f'والوقت الكلي {timings.get("total_ms", 0)} مللي ثانية.')


def answer(question, analysis=None, comparison=None):
    """Answer an Arabic question strictly from the supplied analysis/comparison."""
    intent = _detect_intent(question)
    handlers = {
        'conditions': lambda: _conditions_summary(analysis),
        'locations': lambda: _locations_summary(analysis),
        'review': lambda: _review_summary(analysis),
        'explain': lambda: _explain_summary(analysis),
        'comparison': lambda: _comparison_summary(comparison),
        'timing': lambda: _timing_summary(analysis),
    }
    if intent == 'unknown':
        text = ('لا أستطيع الإجابة على هذا السؤال من بيانات التحليل الحالية. '
                'أستطيع شرح الحالات المكتشفة، مواقعها، العناصر التي تحتاج مراجعة، '
                'وملخص المقارنة إن وُجدت.')
    else:
        text = handlers[intent]()
    return dict(answer=text, intent=intent, grounded=True,
                disclaimer=DISCLAIMER_AR, timestamp=time.strftime('%Y-%m-%d %H:%M:%S'))
