"""Tests for app.quality — image quality assessment (pure domain)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from app.quality import assess_quality, laplacian_variance


def _gray(image):
    return np.asarray(image.convert('L'), dtype=np.float32) / 255.0


def test_laplacian_variance_higher_for_edges():
    flat = Image.new('L', (64, 64), 128)
    checker = Image.new('L', (64, 64))
    px = checker.load()
    for y in range(64):
        for x in range(64):
            px[x, y] = 255 if (x // 4 + y // 4) % 2 else 0
    assert laplacian_variance(_gray(checker)) > laplacian_variance(_gray(flat))


def test_laplacian_variance_tiny_image_zero():
    assert laplacian_variance(np.zeros((2, 2), dtype=np.float32)) == 0.0


def test_flat_image_scores_low_with_arabic_guidance():
    report = assess_quality(Image.new('RGB', (300, 300), (128, 128, 128)))
    assert 0 <= report['score'] <= 100
    assert report['score'] < 50
    assert 'blurry' in report['warnings'] and 'low_contrast' in report['warnings']
    assert report['guidance'] and all(isinstance(s, str) for s in report['guidance'])
    assert set(report) == {'score', 'blur_variance', 'brightness', 'contrast', 'width',
                           'height', 'warnings', 'guidance'}


def test_sharp_image_no_blur_warning():
    checker = Image.new('RGB', (320, 240))
    px = checker.load()
    for y in range(240):
        for x in range(320):
            px[x, y] = (255, 255, 255) if (x // 10 + y // 10) % 2 else (0, 0, 0)
    report = assess_quality(checker)
    assert 'blurry' not in report['warnings']
    assert report['score'] > 50


def test_small_resolution_warning():
    report = assess_quality(Image.new('RGB', (100, 100), (200, 200, 200)))
    assert 'low_resolution' in report['warnings']
    assert any('دقة' in g for g in report['guidance'])


def test_dark_image_brightness_warning():
    report = assess_quality(Image.new('RGB', (300, 300), (10, 10, 10)))
    assert 'dark' in report['warnings']
    assert any('مظلمة' in g for g in report['guidance'])


def test_good_image_positive_guidance():
    checker = Image.new('RGB', (1600, 1600))
    px = checker.load()
    for y in range(0, 1600, 20):
        for x in range(0, 1600, 20):
            for dy in range(10):
                for dx in range(10):
                    px[x + dx, y + dy] = (255, 255, 255)
    report = assess_quality(checker)
    assert report['guidance']
