"""Tests for app.chart_mapping — FDI panoramic mapping (pure domain, approximate)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.chart_mapping import (APPROXIMATE_NOTE_AR, all_fdi_teeth, fdi_for_point,
                               map_detections_to_fdi)


def test_fdi_quadrants_far_edges():
    assert fdi_for_point(0.02, 0.1) == 18   # upper-right third molar
    assert fdi_for_point(0.97, 0.1) == 28   # upper-left third molar
    assert fdi_for_point(0.02, 0.9) == 48   # lower-right third molar
    assert fdi_for_point(0.97, 0.9) == 38   # lower-left third molar


def test_fdi_center_teeth():
    assert fdi_for_point(0.31, 0.15) in (13, 14)  # upper-right anterior region
    assert fdi_for_point(0.7, 0.85) in (33, 34)   # lower-left anterior region


def test_all_fdi_teeth():
    teeth = all_fdi_teeth()
    assert len(teeth) == 32
    assert set(teeth) == {18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28,
                          48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38}


def test_map_detections_basic_record():
    detections = [{'box': dict(x1=40, y1=30, x2=140, y2=130), 'class_name': 'caries',
                   'label': 'تسوس', 'confidence': 0.88, 'model_id': 'mo7_core'}]
    chart = map_detections_to_fdi(detections, 320, 240)
    assert chart['approximate'] is True
    assert chart['note'] == APPROXIMATE_NOTE_AR
    assert chart['timestamp']
    assert '14' in chart['teeth']
    tooth = chart['teeth']['14']
    assert tooth['fdi'] == 14 and tooth['status'] == 'needs_review'
    assert 'caries' in tooth['conditions']
    assert 'تسوس' in tooth['labels_ar']
    assert tooth['max_confidence'] == 0.88
    assert 'mo7_core' in tooth['model_ids']
    assert len(chart['healthy_teeth']) == 31
    assert 14 not in chart['healthy_teeth']


def test_map_detections_multiple_on_same_tooth():
    box = dict(x1=40, y1=30, x2=140, y2=130)
    detections = [{'box': box, 'class_name': 'caries', 'label': 'تسوس', 'confidence': 0.8,
                   'model_id': 'mo7_core'},
                  {'box': box, 'class_name': 'cyst', 'label': 'كيس', 'confidence': 0.6,
                   'model_id': 'dental_002'}]
    chart = map_detections_to_fdi(detections, 320, 240)
    tooth = chart['teeth']['14']
    assert sorted(tooth['conditions']) == ['caries', 'cyst']
    assert tooth['max_confidence'] == 0.8
    assert sorted(tooth['model_ids']) == ['dental_002', 'mo7_core']


def test_map_detections_zero_dimensions_skips():
    detections = [{'box': dict(x1=40, y1=30, x2=140, y2=130), 'class_name': 'caries'}]
    chart = map_detections_to_fdi(detections, 0, 0)
    assert chart['teeth'] == {} and len(chart['healthy_teeth']) == 32
