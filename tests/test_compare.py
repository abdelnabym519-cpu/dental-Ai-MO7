"""Tests for app.compare — baseline vs follow-up comparison (pure domain)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.compare import compare_analyses


def _det(name, confidence, box):
    return {'class_name': name, 'label': name, 'confidence': confidence,
            'box': dict(x1=box[0], y1=box[1], x2=box[2], y2=box[3])}


def _analysis(detections, width=100, height=100):
    return {'filename': 'x.png', 'width': width, 'height': height, 'classes': [],
            'detections': detections, 'timings': {}}


def test_identical_analyses_all_unchanged():
    det = [_det('caries', 0.8, (10, 10, 30, 30))]
    result = compare_analyses(_analysis(det), _analysis(det))
    assert len(result['unchanged_findings']) == 1
    assert result['new_findings'] == [] and result['changed_findings'] == []
    assert result['resolved_findings'] == []
    assert 'ثابت' in result['summary_ar']
    assert set(result['summaries']) == {'new', 'changed', 'unchanged', 'resolved'}
    assert set(result) == {'timestamp', 'offset_applied', 'new_findings', 'changed_findings',
                           'unchanged_findings', 'resolved_findings', 'summaries', 'summary_ar'}


def test_new_finding_detected():
    old = _analysis([_det('caries', 0.8, (10, 10, 30, 30))])
    new = _analysis([_det('caries', 0.8, (10, 10, 30, 30)), _det('cyst', 0.7, (60, 60, 80, 80))])
    result = compare_analyses(old, new)
    assert len(result['new_findings']) == 1
    assert result['new_findings'][0]['class_name'] == 'cyst'


def test_resolved_finding_detected():
    old = _analysis([_det('caries', 0.8, (10, 10, 30, 30))])
    new = _analysis([])
    result = compare_analyses(old, new)
    assert len(result['resolved_findings']) == 1
    assert result['resolved_findings'][0]['class_name'] == 'caries'


def test_changed_confidence_detected():
    old = _analysis([_det('caries', 0.5, (10, 10, 30, 30))])
    new = _analysis([_det('caries', 0.95, (10, 10, 30, 30))])
    result = compare_analyses(old, new)
    assert len(result['changed_findings']) == 1
    assert result['changed_findings'][0]['confidence_delta'] > 0.3


def test_small_shift_stays_unchanged():
    old = _analysis([_det('caries', 0.8, (10, 10, 30, 30)), _det('cyst', 0.8, (50, 50, 70, 70))])
    new = _analysis([_det('caries', 0.8, (12, 12, 32, 32)), _det('cyst', 0.8, (52, 52, 72, 72))])
    result = compare_analyses(old, new)
    assert isinstance(result['offset_applied'], dict)
    assert len(result['unchanged_findings']) == 2
    assert result['new_findings'] == [] and result['changed_findings'] == []


def test_brief_fields_present():
    old = _analysis([_det('caries', 0.8, (10, 10, 30, 30))])
    new = _analysis([])
    brief = compare_analyses(old, new)['resolved_findings'][0]
    assert set(brief) == {'class_name', 'label', 'confidence', 'mapped_mo7_11', 'model_id', 'box'}
