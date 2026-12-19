"""Tests for app.assistant — deterministic grounded Arabic Q&A (pure domain)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.assistant import DISCLAIMER_AR, answer


def _analysis():
    return {
        'filename': 'pan.png', 'width': 640, 'height': 480,
        'detections': [
            {'class_name': 'caries', 'label': 'تسوس', 'confidence': 0.85,
             'box': dict(x1=40, y1=30, x2=140, y2=130),
             'model_id': 'mo7_core', 'model_name': 'MO7 Core'},
            {'class_name': 'cyst', 'label': 'كيس', 'confidence': 0.62,
             'box': dict(x1=300, y1=200, x2=380, y2=260),
             'model_id': 'dental_002', 'model_name': 'Dental 002'},
        ],
        'timings': {'inference_ms': 105.2, 'total_ms': 108.4, 'per_model_ms': {}},
    }


def test_conditions_intent_grounded():
    r = answer('ما هي الحالات المكتشفة؟', _analysis())
    assert r['grounded'] is True and r['intent'] == 'conditions'
    assert 'تسوس' in r['answer'] and 'كيس' in r['answer']
    assert r['disclaimer'] == DISCLAIMER_AR


def test_locations_intent_lists_teeth():
    r = answer('أين مواقع النتائج على الأسنان؟', _analysis())
    assert r['intent'] == 'locations'
    assert 'سن' in r['answer'] and 'FDI' in r['answer']


def test_review_intent():
    analysis = _analysis()
    analysis['detections'][0]['needs_review'] = True
    r = answer('ما الذي يحتاج مراجعة؟', analysis)
    assert r['intent'] == 'review'
    assert 'مراجعة' in r['answer'] and 'تسوس' in r['answer']


def test_explanation_intent_lists_findings():
    r = answer('اشرح النتائج', _analysis())
    assert r['intent'] == 'explain'
    assert 'تسوس' in r['answer'] and '85' in r['answer']


def test_timing_intent():
    r = answer('كم استغرق التحليل؟', _analysis())
    assert r['intent'] == 'timing'
    assert '105' in r['answer'] and '108' in r['answer']


def test_comparison_intent_uses_comparison():
    comparison = {'summary_ar': 'نتائج ثابتة: 1', 'new_findings': [], 'changed_findings': [],
                  'unchanged_findings': [{}], 'resolved_findings': []}
    r = answer('ملخص المقارنة', None, comparison=comparison)
    assert r['intent'] == 'comparison'
    assert 'نتائج ثابتة' in r['answer']


def test_ungrounded_question_gets_guarded_answer():
    r = answer('هل هذا سرطان؟', None)
    assert r['intent'] == 'unknown'
    assert 'سرطان' not in r['answer']
    assert r['disclaimer'] == DISCLAIMER_AR


def test_no_analysis_context():
    r = answer('ما هي الحالات المكتشفة؟', None)
    assert 'لا توجد نتائج' in r['answer']


def test_assistant_never_claims_certainty():
    r = answer('هل النتائج تشخيص نهائي؟', _analysis())
    assert r['disclaimer'] == DISCLAIMER_AR
    assert 'تشخيص نهائي' not in r['answer']
