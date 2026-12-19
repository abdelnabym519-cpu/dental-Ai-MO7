"""SQLite persistence, analytics, batch queue & evaluation store (no FastAPI).

Database lives at data/mo7_platform.db (override with db_path). One short
connection per operation keeps the store safe across the batch worker thread
and request threads. Evaluation metrics are only ever what the caller
submits or computes from real ground truth - never fabricated.
"""
import json
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / 'data' / 'mo7_platform.db'


def _box_iou(a, b):
    ix1, iy1 = max(a['x1'], b['x1']), max(a['y1'], b['y1'])
    ix2, iy2 = min(a['x2'], b['x2']), min(a['y2'], b['y2'])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a['x2'] - a['x1']) * max(0.0, a['y2'] - a['y1'])
    area_b = max(0.0, b['x2'] - b['x1']) * max(0.0, b['y2'] - b['y1'])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_detection_metrics(predictions, ground_truth, iou_threshold=0.5):
    """Compute real Precision/Recall/F1/mAP/Dice/IoU + confusion matrix.

    Everything is derived strictly from the submitted predictions and ground
    truth at the given IoU threshold - no benchmark numbers are invented.
    """
    predictions = list(predictions or ())
    ground_truth = list(ground_truth or ())
    class_names = sorted({(p.get('class_name') or 'unknown') for p in predictions}
                         | {(g.get('class_name') or 'unknown') for g in ground_truth})
    per_class, all_ious, confusion = [], [], {}
    total_tp = total_fp = total_fn = 0
    aps = []
    for name in class_names:
        preds = sorted((p for p in predictions if (p.get('class_name') or 'unknown') == name),
                       key=lambda p: -float(p.get('confidence') or 0))
        truths = [g for g in ground_truth if (g.get('class_name') or 'unknown') == name]
        matched_truth, tp_ious = set(), []
        ranked_tp = []
        tp = fp = 0
        for pred in preds:
            best, best_iou = None, 0.0
            for index, truth in enumerate(truths):
                if index in matched_truth:
                    continue
                score = _box_iou(pred.get('box') or {}, truth.get('box') or {})
                if score > best_iou:
                    best, best_iou = index, score
            if best is not None and best_iou >= iou_threshold:
                matched_truth.add(best)
                tp += 1
                tp_ious.append(best_iou)
                ranked_tp.append(1)
            else:
                fp += 1
                ranked_tp.append(0)
                confusion.setdefault('background', {})
                confusion['background'][name] = confusion['background'].get(name, 0) + 1
        fn = len(truths) - len(matched_truth)
        for index in range(len(truths)):
            if index not in matched_truth:
                confusion.setdefault(name, {})
                confusion[name]['missed'] = confusion[name].get('missed', 0) + 1
        for index in matched_truth:
            confusion.setdefault(name, {})
            confusion[name][name] = confusion[name].get(name, 0) + 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        # Average precision: precision at each true positive in confidence order.
        ap, seen_tp = 0.0, 0
        for rank, hit in enumerate(ranked_tp, start=1):
            if hit:
                seen_tp += 1
                ap += seen_tp / rank
        ap = ap / len(truths) if truths else 0.0
        if truths:
            aps.append(ap)
        all_ious.extend(tp_ious)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        per_class.append(dict(class_name=name, precision=round(precision, 4),
                              recall=round(recall, 4), f1_score=round(f1, 4),
                              dice=round(dice, 4), average_precision=round(ap, 4),
                              tp=tp, fp=fp, fn=fn,
                              mean_iou=round(sum(tp_ious) / len(tp_ious), 4) if tp_ious else 0.0))
    mean_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    mean_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    mean_f1 = (2 * mean_precision * mean_recall / (mean_precision + mean_recall)
               if (mean_precision + mean_recall) else 0.0)
    return dict(
        computed_from=dict(predictions=len(predictions), ground_truth=len(ground_truth),
                           iou_threshold=iou_threshold),
        precision=round(mean_precision, 4), recall=round(mean_recall, 4),
        f1_score=round(mean_f1, 4),
        mAP=round(sum(aps) / len(aps), 4) if aps else 0.0,
        dice_score=round(2 * total_tp / (2 * total_tp + total_fp + total_fn), 4)
        if (2 * total_tp + total_fp + total_fn) else 0.0,
        mean_iou=round(sum(all_ious) / len(all_ious), 4) if all_ious else 0.0,
        confusion_matrix=confusion, per_class=per_class)

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    filename TEXT,
    model_ids TEXT,
    detections_json TEXT,
    inference_ms REAL,
    total_ms REAL,
    review_count INTEGER DEFAULT 0,
    per_model_json TEXT,
    width INTEGER DEFAULT 0,
    height INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS batch_jobs (
    job_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    total INTEGER DEFAULT 0,
    done INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS batch_items (
    job_id TEXT NOT NULL,
    item_index INTEGER NOT NULL,
    filename TEXT,
    status TEXT,
    result_json TEXT,
    PRIMARY KEY (job_id, item_index)
);
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    name TEXT,
    metrics_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    model_id TEXT NOT NULL,
    metrics_json TEXT NOT NULL
);
"""


class AnalyticsStore:
    """Thin persistence gateway for analyses, batches and evaluations."""

    def __init__(self, db_path=None):
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(SCHEMA)
            try:  # older databases created before per-model timings
                connection.execute('ALTER TABLE analyses ADD COLUMN per_model_json TEXT')
            except sqlite3.OperationalError:
                pass
            for column in ('width', 'height'):
                try:
                    connection.execute(f'ALTER TABLE analyses ADD COLUMN {column} INTEGER DEFAULT 0')
                except sqlite3.OperationalError:
                    pass

    def _connect(self):
        connection = sqlite3.connect(str(self.db_path), timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    # ---- analysis history -------------------------------------------------
    def record_analysis(self, payload):
        detections = payload.get('detections') or []
        review_count = sum(1 for d in detections if d.get('needs_review'))
        model_ids = sorted({d.get('model_id') for d in detections if d.get('model_id')})
        timings = payload.get('timings') or {}
        with self._connect() as connection:
            cursor = connection.execute(
                'INSERT INTO analyses (created_at, filename, model_ids, detections_json, '
                'inference_ms, total_ms, review_count, per_model_json, width, height) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (payload.get('created_at') or time.strftime('%Y-%m-%d %H:%M:%S'),
                 payload.get('filename') or '', json.dumps(model_ids, ensure_ascii=False),
                 json.dumps(detections, ensure_ascii=False),
                 float(timings.get('inference_ms') or 0), float(timings.get('total_ms') or 0),
                 review_count,
                 json.dumps(payload.get('per_model_ms') or timings.get('per_model_ms') or {},
                            ensure_ascii=False),
                 int(payload.get('width') or 0), int(payload.get('height') or 0)))
            return cursor.lastrowid

    def list_history(self, limit=20):
        with self._connect() as connection:
            rows = connection.execute(
                'SELECT id, created_at, filename, model_ids, detections_json, inference_ms, '
                'total_ms, review_count, per_model_json, width, height FROM analyses '
                'ORDER BY id DESC LIMIT ?', (int(limit),)).fetchall()
        history = []
        for row in rows:
            detections = json.loads(row['detections_json'] or '[]')
            history.append(dict(id=row['id'], created_at=row['created_at'],
                                filename=row['filename'], width=row['width'] or 0,
                                height=row['height'] or 0,
                                model_ids=json.loads(row['model_ids'] or '[]'),
                                detections=detections,
                                detections_count=len(detections),
                                inference_ms=row['inference_ms'], total_ms=row['total_ms'],
                                review_count=row['review_count'],
                                per_model_ms=json.loads(row['per_model_json'] or '{}')))
        return history

    def get_analysis(self, analysis_id):
        for item in self.list_history(limit=100000):
            if item['id'] == analysis_id:
                return item
        return None

    # ---- batch jobs -------------------------------------------------------
    def create_batch_job(self, job_id, filenames):
        with self._connect() as connection:
            connection.execute(
                'INSERT OR REPLACE INTO batch_jobs (job_id, created_at, status, total, done) '
                'VALUES (?, ?, ?, ?, 0)',
                (job_id, time.strftime('%Y-%m-%d %H:%M:%S'), 'running', len(filenames)))
            for index, filename in enumerate(filenames):
                connection.execute(
                    'INSERT OR REPLACE INTO batch_items (job_id, item_index, filename, status) '
                    'VALUES (?, ?, ?, ?)', (job_id, index, filename, 'pending'))
        return job_id

    def update_batch_item(self, job_id, item_index, status, result=None):
        with self._connect() as connection:
            connection.execute(
                'UPDATE batch_items SET status = ?, result_json = ? WHERE job_id = ? AND item_index = ?',
                (status, json.dumps(result, ensure_ascii=False) if result is not None else None,
                 job_id, item_index))
            connection.execute(
                'UPDATE batch_jobs SET done = (SELECT COUNT(*) FROM batch_items '
                'WHERE job_id = ? AND status IN (?, ?)) WHERE job_id = ?',
                (job_id, 'done', 'error', job_id))

    def finish_batch_job(self, job_id, status='done'):
        with self._connect() as connection:
            connection.execute('UPDATE batch_jobs SET status = ? WHERE job_id = ?', (status, job_id))

    def get_batch_job(self, job_id):
        with self._connect() as connection:
            job = connection.execute('SELECT * FROM batch_jobs WHERE job_id = ?', (job_id,)).fetchone()
            if job is None:
                return None
            items = connection.execute(
                'SELECT item_index, filename, status, result_json FROM batch_items '
                'WHERE job_id = ? ORDER BY item_index', (job_id,)).fetchall()
        return dict(job_id=job['job_id'], created_at=job['created_at'], status=job['status'],
                    total=job['total'], done=job['done'],
                    items=[dict(index=row['item_index'], filename=row['filename'],
                                status=row['status'],
                                result=json.loads(row['result_json']) if row['result_json'] else None)
                           for row in items])

    # ---- evaluations ------------------------------------------------------
    def save_evaluation(self, name, metrics):
        with self._connect() as connection:
            cursor = connection.execute(
                'INSERT INTO evaluations (created_at, name, metrics_json) VALUES (?, ?, ?)',
                (time.strftime('%Y-%m-%d %H:%M:%S'), name or '',
                 json.dumps(metrics, ensure_ascii=False)))
            return cursor.lastrowid

    def list_evaluations(self):
        with self._connect() as connection:
            rows = connection.execute(
                'SELECT id, created_at, name, metrics_json FROM evaluations ORDER BY id DESC').fetchall()
        return [dict(id=row['id'], created_at=row['created_at'], name=row['name'],
                     metrics=json.loads(row['metrics_json'])) for row in rows]

    def save_model_snapshot(self, model_id, metrics):
        with self._connect() as connection:
            connection.execute(
                'INSERT INTO model_snapshots (created_at, model_id, metrics_json) VALUES (?, ?, ?)',
                (time.strftime('%Y-%m-%d %H:%M:%S'), model_id,
                 json.dumps(metrics, ensure_ascii=False)))

    # ---- analytics dashboard ----------------------------------------------
    def analytics_summary(self):
        with self._connect() as connection:
            totals = connection.execute(
                'SELECT COUNT(*) AS n, AVG(inference_ms) AS avg_inference, AVG(total_ms) AS avg_total, '
                'SUM(review_count) AS review FROM analyses').fetchone()
            rows = connection.execute('SELECT detections_json, model_ids FROM analyses').fetchall()
        conditions, models, per_model = {}, {}, {}
        for row in rows:
            for detection in json.loads(row['detections_json'] or '[]'):
                name = detection.get('class_name') or 'unknown'
                conditions[name] = conditions.get(name, 0) + 1
                model_id = detection.get('model_id') or 'unknown'
                per_model[model_id] = per_model.get(model_id, 0) + 1
            for model_id in json.loads(row['model_ids'] or '[]'):
                models[model_id] = models.get(model_id, 0) + 1
        top = sorted(conditions.items(), key=lambda item: (-item[1], item[0]))
        total_detections = sum(conditions.values())
        return dict(total_analyses=totals['n'] or 0,
                    total_detections=total_detections,
                    top_conditions=[dict(class_name=name, count=count) for name, count in top],
                    condition_distribution=[dict(class_name=name, count=count,
                                                  percent=round(100.0 * count / total_detections, 1))
                                            for name, count in top] if total_detections else [],
                    avg_inference_ms=round(totals['avg_inference'] or 0.0, 2),
                    avg_total_ms=round(totals['avg_total'] or 0.0, 2),
                    per_model_usage=[dict(model_id=name, count=count)
                                     for name, count in sorted(models.items(),
                                                               key=lambda item: (-item[1], item[0]))],
                    per_model_detections=[dict(model_id=name, count=count)
                                          for name, count in sorted(per_model.items(),
                                                                    key=lambda item: (-item[1], item[0]))],
                    requiring_review=totals['review'] or 0)
