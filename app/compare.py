"""Temporal X-ray comparison - pure domain module (no FastAPI).

Compares two analysis payloads (baseline vs follow-up) using normalized box
alignment (global offset compensation) and per-class IoU matching, and
categorizes findings into new / changed / unchanged / resolved with Arabic
summaries.
"""
import time

MATCH_IOU = 0.40
UNCHANGED_CONFIDENCE_DELTA = 0.15

NEW_AR = 'نتائج جديدة'
CHANGED_AR = 'نتائج تغيّرت'
UNCHANGED_AR = 'نتائج ثابتة'
RESOLVED_AR = 'نتائج اختفت'


def _normalized_boxes(payload):
    width = float(payload.get('width') or 0) or 1.0
    height = float(payload.get('height') or 0) or 1.0
    rows = []
    for detection in payload.get('detections') or ():
        box = detection.get('box') or {}
        rows.append(dict(detection=detection,
                         box=(float(box.get('x1', 0)) / width, float(box.get('y1', 0)) / height,
                              float(box.get('x2', 0)) / width, float(box.get('y2', 0)) / height)))
    return rows


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _shift(rows, dx, dy):
    return [(x1 + dx, y1 + dy, x2 + dx, y2 + dy) for x1, y1, x2, y2 in rows]


def _global_offset(baseline_rows, follow_rows):
    """Median center shift between the two sets (compensates repositioning)."""
    if not baseline_rows or not follow_rows:
        return 0.0, 0.0
    base_cx = sorted((b[0] + b[2]) / 2.0 for b in (r['box'] for r in baseline_rows))
    follow_cx = sorted((b[0] + b[2]) / 2.0 for b in (r['box'] for r in follow_rows))
    base_cy = sorted((b[1] + b[3]) / 2.0 for b in (r['box'] for r in baseline_rows))
    follow_cy = sorted((b[1] + b[3]) / 2.0 for b in (r['box'] for r in follow_rows))
    dx = base_cx[len(base_cx) // 2] - follow_cx[len(follow_cx) // 2]
    dy = base_cy[len(base_cy) // 2] - follow_cy[len(follow_cy) // 2]
    return dx, dy


def _match(baseline_rows, follow_rows):
    """Greedy same-class IoU matching -> list of (base_index, follow_index, iou)."""
    candidates = []
    for i, base in enumerate(baseline_rows):
        for j, follow in enumerate(follow_rows):
            if base['detection'].get('class_name') != follow['detection'].get('class_name'):
                continue
            candidates.append((_iou(base['box'], follow['box']), i, j))
    candidates.sort(reverse=True)
    used_base, used_follow, pairs = set(), set(), []
    for score, i, j in candidates:
        if score < MATCH_IOU or i in used_base or j in used_follow:
            continue
        used_base.add(i)
        used_follow.add(j)
        pairs.append((i, j, score))
    return pairs, used_base, used_follow


def compare_analyses(baseline, follow_up, timestamp=None):
    """Compare two analysis payloads; returns categorized findings + Arabic summaries."""
    timestamp = timestamp or time.strftime('%Y-%m-%d %H:%M:%S')
    base_rows = _normalized_boxes(baseline)
    follow_rows = _normalized_boxes(follow_up)
    dx, dy = _global_offset(base_rows, follow_rows)
    shifted = [{'detection': r['detection'], 'box': b}
               for r, b in zip(follow_rows, _shift([r['box'] for r in follow_rows], -dx, -dy))]
    direct_pairs, direct_base, direct_follow = _match(base_rows, follow_rows)
    offset_pairs, offset_base, offset_follow = _match(base_rows, shifted)
    if len(offset_pairs) > len(direct_pairs):
        pairs, used_base, used_follow = offset_pairs, offset_base, offset_follow
    else:
        pairs, used_base, used_follow = direct_pairs, direct_base, direct_follow

    def brief(row):
        detection = row['detection']
        box = detection.get('box') or {}
        return dict(class_name=detection.get('class_name', ''),
                    label=detection.get('label_ar') or detection.get('label') or '',
                    confidence=float(detection.get('confidence') or 0.0),
                    mapped_mo7_11=detection.get('mapped_mo7_11'),
                    model_id=detection.get('model_id', ''),
                    box=dict(box))

    unchanged, changed = [], []
    for i, j, score in pairs:
        base_det = base_rows[i]['detection']
        follow_det = follow_rows[j]['detection']
        delta = abs(float(follow_det.get('confidence') or 0) - float(base_det.get('confidence') or 0))
        item = dict(baseline=brief(base_rows[i]), follow_up=brief(follow_rows[j]),
                    iou=round(score, 3), confidence_delta=round(delta, 3))
        if score >= 0.5 and delta <= UNCHANGED_CONFIDENCE_DELTA:
            unchanged.append(item)
        else:
            changed.append(item)
    new = [brief(row) for j, row in enumerate(follow_rows) if j not in used_follow]
    resolved = [brief(row) for i, row in enumerate(base_rows) if i not in used_base]

    summary_ar = (f'{NEW_AR}: {len(new)} — {CHANGED_AR}: {len(changed)} — '
                  f'{UNCHANGED_AR}: {len(unchanged)} — {RESOLVED_AR}: {len(resolved)}')
    return dict(timestamp=timestamp, offset_applied=dict(dx=round(dx, 4), dy=round(dy, 4)),
                new_findings=new, changed_findings=changed,
                unchanged_findings=unchanged, resolved_findings=resolved,
                summaries=dict(new=NEW_AR, changed=CHANGED_AR,
                               unchanged=UNCHANGED_AR, resolved=RESOLVED_AR),
                summary_ar=summary_ar)
