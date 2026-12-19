"""Tests for app.analytics_store — SQLite history + evaluation metrics (no fabrication)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.analytics_store import AnalyticsStore, compute_detection_metrics


def test_record_and_list_history_roundtrip(tmp_path):
    store = AnalyticsStore(tmp_path / 'test.db')
    det = [{'class_id': 0, 'class_name': 'caries', 'label': 'Caries', 'confidence': 0.8,
            'box': [1, 2, 3, 4], 'model_id': 'mo7_core', 'model_name': 'MO7 Core'}]
    row_id = store.record_analysis(dict(filename='a.png', detections=det, width=640, height=480,
                                        timings={'inference_ms': 10, 'total_ms': 12,
                                                 'per_model_ms': {'mo7_core': 10}}))
    history = store.list_history()
    assert len(history) == 1 and history[0]['id'] == row_id
    assert history[0]['filename'] == 'a.png' and history[0]['width'] == 640
    assert history[0]['detections_count'] == 1
    assert history[0]['per_model_ms'] == {'mo7_core': 10}


def test_analytics_summary_aggregates(tmp_path):
    store = AnalyticsStore(tmp_path / 'test.db')
    store.record_analysis(dict(filename='a.png', width=1, height=1,
                               detections=[{'class_name': 'caries', 'confidence': 0.6,
                                            'box': [1, 2, 3, 4], 'model_id': 'mo7_core'},
                                           {'class_name': 'cyst', 'confidence': 0.9,
                                            'box': [5, 6, 7, 8], 'model_id': 'mo7_core'}],
                               timings={'inference_ms': 10, 'total_ms': 12}))
    store.record_analysis(dict(filename='b.png', width=1, height=1,
                               detections=[{'class_name': 'caries', 'confidence': 0.7,
                                            'box': [1, 2, 3, 4], 'model_id': 'dental_002'}],
                               timings={'inference_ms': 20, 'total_ms': 22}))
    summary = store.analytics_summary()
    assert summary['total_analyses'] == 2 and summary['total_detections'] == 3
    assert summary['top_conditions'][0]['class_name'] == 'caries'
    assert summary['avg_inference_ms'] == 15.0
    per_model = {m['model_id']: m['count'] for m in summary['per_model_usage']}
    assert per_model == {'mo7_core': 1, 'dental_002': 1}  # analyses per model
    per_model_dets = {m['model_id']: m['count'] for m in summary['per_model_detections']}
    assert per_model_dets == {'mo7_core': 2, 'dental_002': 1}  # detections per model


def test_analytics_summary_empty(tmp_path):
    summary = AnalyticsStore(tmp_path / 'empty.db').analytics_summary()
    assert summary['total_analyses'] == 0 and summary['condition_distribution'] == []


def test_requires_review_count(tmp_path):
    store = AnalyticsStore(tmp_path / 'test.db')
    store.record_analysis(dict(filename='a.png', width=1, height=1,
                               detections=[{'class_name': 'caries', 'confidence': 0.9,
                                            'box': dict(x1=1, y1=2, x2=3, y2=4),
                                            'model_id': 'm'}],
                               timings={'inference_ms': 1, 'total_ms': 1}))
    store.record_analysis(dict(filename='b.png', width=1, height=1,
                               detections=[{'class_name': 'caries', 'confidence': 0.9,
                                            'box': dict(x1=1, y1=2, x2=3, y2=4),
                                            'model_id': 'm', 'needs_review': True}],
                               timings={'inference_ms': 1, 'total_ms': 1}))
    assert store.analytics_summary()['requiring_review'] == 1


def test_compute_detection_metrics_perfect_match():
    box = dict(x1=10, y1=10, x2=30, y2=30)
    predictions = [{'class_name': 'caries', 'confidence': 0.9, 'box': dict(box)}]
    ground_truth = [{'class_name': 'caries', 'box': dict(box)}]
    m = compute_detection_metrics(predictions, ground_truth)
    assert m['precision'] == 1.0 and m['recall'] == 1.0 and m['f1_score'] == 1.0
    assert m['mAP'] == 1.0 and m['dice_score'] == 1.0 and m['mean_iou'] > 0.99
    per_class = {c['class_name']: c for c in m['per_class']}
    assert per_class['caries']['tp'] == 1


def test_compute_detection_metrics_missed_and_extra():
    predictions = [{'class_name': 'cyst', 'confidence': 0.5,
                    'box': dict(x1=50, y1=50, x2=70, y2=70)}]
    ground_truth = [{'class_name': 'caries', 'box': dict(x1=10, y1=10, x2=30, y2=30)}]
    m = compute_detection_metrics(predictions, ground_truth)
    assert m['precision'] == 0.0 and m['recall'] == 0.0
    per_class = {c['class_name']: c for c in m['per_class']}
    assert per_class['caries']['fn'] == 1
    assert per_class['cyst']['fp'] == 1
    assert isinstance(m['confusion_matrix'], dict)


def test_evaluation_listing_and_note(tmp_path):
    store = AnalyticsStore(tmp_path / 'test.db')
    assert store.list_evaluations() == []
    store.save_evaluation('run1', {'precision': 1.0})
    rows = store.list_evaluations()
    assert len(rows) == 1
    assert rows[0]['name'] == 'run1' and rows[0]['metrics'] == {'precision': 1.0}
    assert rows[0]['created_at']
