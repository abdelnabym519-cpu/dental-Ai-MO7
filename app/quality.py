"""Image Quality Assessment - pure domain module (no FastAPI imports).

Measures blur (Laplacian variance), brightness, contrast and resolution of a
panoramic X-ray, and returns a 0-100 overall quality score with Arabic
guidance for the operator.
"""
import numpy as np

MIN_SIDE = 512
GOOD_SIDE = 1600
TARGET_BRIGHTNESS = 0.45
TARGET_CONTRAST = 0.22


def _to_gray(image):
    """PIL Image -> float grayscale numpy array in 0..1."""
    gray = image.convert('L')
    return np.asarray(gray, dtype=np.float32) / 255.0


def laplacian_variance(gray):
    """Variance of the discrete Laplacian: high = sharp, low = blurry."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (-4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
           + gray[1:-1, :-2] + gray[1:-1, 2:])
    return float(lap.var())


def assess_quality(image):
    """Assess a PIL image; returns metrics, score 0-100 and Arabic guidance."""
    gray = _to_gray(image)
    width, height = image.size
    blur = laplacian_variance(gray * 255.0)  # 255-scale: calibrated blur thresholds
    brightness = float(gray.mean())
    contrast = float(gray.std())

    sharpness_score = min(blur / 500.0, 1.0) * 40.0
    brightness_score = max(0.0, 1.0 - abs(brightness - TARGET_BRIGHTNESS) / 0.45) * 25.0
    contrast_score = min(contrast / TARGET_CONTRAST, 1.0) * 20.0
    min_side = min(width, height)
    resolution_score = 5.0 if min_side < MIN_SIDE else (10.0 if min_side < GOOD_SIDE else 15.0)
    score = round(max(0.0, min(100.0, sharpness_score + brightness_score + contrast_score + resolution_score)), 1)

    warnings, guidance = [], []
    if blur < 120.0:
        warnings.append('blurry')
        guidance.append('الصورة غير واضحة (ضبابية) — أعد التقاط صورة أوضح قبل التحليل.')
    if brightness < 0.18:
        warnings.append('dark')
        guidance.append('الصورة مظلمة جداً — اضبط الإضاءة أو التعرض وأعد المحاولة.')
    elif brightness > 0.78:
        warnings.append('bright')
        guidance.append('الصورة ساطعة جداً — قلل شدة التعرض لتحسين الوضوح.')
    if contrast < 0.08:
        warnings.append('low_contrast')
        guidance.append('تباين الصورة منخفض — قد يصعب تمييز التفاصيل الدقيقة.')
    if min_side < MIN_SIDE:
        warnings.append('low_resolution')
        guidance.append(f'دقة الصورة منخفضة ({width}×{height}) — يُفضّل صورة بدقة أعلى.')
    if not guidance:
        guidance.append('جودة الصورة جيدة ويمكن الاعتماد على نتائج التحليل الاسترشادية.')

    return dict(score=score, blur_variance=round(blur, 2), brightness=round(brightness, 3),
                contrast=round(contrast, 3), width=width, height=height,
                warnings=warnings, guidance=guidance)
