"""Tests for app.xai — heatmap overlays, calibration, anomaly flags (pure domain)."""
import base64
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from app.xai import (anomaly_indicators, calibrate_confidence, generate_heatmap,
                     saliency_map, temperature_scale)


def _image(width=320, height=240):
    return Image.new('RGB', (width, height), (180, 180, 180))


def _det(box, name='caries', confidence=0.9, **extra):
    d = {'class_name': name, 'confidence': confidence,
         'box': dict(x1=box[0], y1=box[1], x2=box[2], y2=box[3])}
    d.update(extra)
    return d


def test_saliency_map_returns_original_size_array():
    saliency = saliency_map(_image(40, 30), [_det([4, 4, 24, 24])])
    assert isinstance(saliency, np.ndarray) and saliency.shape == (30, 40)
    assert 0.0 <= float(saliency.min()) and float(saliency.max()) <= 1.0
    assert float(saliency.max()) > 0  # the box region lights up


def test_saliency_map_with_rle_mask():
    mask = {'size': [4, 4], 'counts': [2, 2, 2, 10]}
    saliency = saliency_map(_image(4, 4), [_det([0, 0, 2, 2], mask=mask)])
    assert saliency.shape == (4, 4)
    assert float(saliency.max()) > 0


def test_generate_heatmap_returns_overlay_dict():
    result = generate_heatmap(_image(320, 240), [_det([40, 30, 140, 130])])
    assert set(result) == {'overlay_base64', 'width', 'height', 'detections_covered'}
    assert result['overlay_base64'].startswith('data:image/png;base64,')
    assert result['width'] == 320 and result['height'] == 240
    assert result['detections_covered'] == 1
    img = Image.open(io.BytesIO(base64.b64decode(result['overlay_base64'].split(',', 1)[1])))
    assert img.size == (320, 240)


def test_calibrate_confidence_softens_with_high_temperature():
    softened = calibrate_confidence(0.9, temperature=2.0)
    assert 0.5 < softened < 0.9


def test_calibrate_confidence_sharpens_with_low_temperature():
    assert calibrate_confidence(0.9, temperature=0.5) > 0.9


def test_calibrate_confidence_bounds():
    assert calibrate_confidence(0.0) == 0.0 and calibrate_confidence(1.0) == 1.0
    assert 0.0 <= calibrate_confidence(1.7) <= 1.0
    try:
        calibrate_confidence(0.5, temperature=0)
    except ValueError:
        pass
    else:
        raise AssertionError('non-positive temperature must raise')


def test_temperature_scale_monotonic():
    scaled = temperature_scale([0.2, 0.5, 0.9], 2.0)
    assert scaled[0] < scaled[1] < scaled[2]
    assert all(0 <= s <= 1 for s in scaled)


def test_anomaly_indicators_clean():
    detections = [_det([10, 10, 20, 20], confidence=0.8), _det([30, 10, 40, 20], confidence=0.82)]
    assert anomaly_indicators(detections, (100, 100)) == []


def test_anomaly_indicators_flags_low_confidence():
    detections = [_det([10, 10, 20, 20], name='cyst', confidence=0.03)]
    flags = anomaly_indicators(detections, (100, 100))
    assert len(flags) == 1 and flags[0]['detection_index'] == 0
    assert any('ثقة' in reason for reason in flags[0]['reasons'])


def test_anomaly_indicators_flags_oversized_box():
    detections = [_det([0, 0, 90, 90], confidence=0.9)]
    flags = anomaly_indicators(detections, (100, 100))
    assert any('كبيرة' in reason for reason in flags[0]['reasons'])
