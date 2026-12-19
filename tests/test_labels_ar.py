from app.labels_ar import label_map, localize_detections, translate_label_ar


def test_translate_label_ar_glossary_and_model_prefixes():
    assert translate_label_ar('caries') == 'تسوس'
    assert translate_label_ar('mo7_periapical_lesion') == 'آفة حول الذروة'
    assert translate_label_ar('d002_impacted') == 'سن مطمور'
    assert translate_label_ar('d002_periapical_lesion') == 'آفة حول الذروة'


def test_translate_label_ar_loki_names_and_fallback():
    assert translate_label_ar('Missing teeth') == 'أسنان مفقودة'
    assert translate_label_ar('Root Canal Treatment') == 'علاج العصب'
    assert translate_label_ar('Filling') == 'حشوات الأسنان'
    assert translate_label_ar('unknown_thing') == 'unknown_thing'
    assert translate_label_ar('') == ''


def test_localize_detections_fills_and_keeps_label_ar():
    detections = [
        {'class_id': 0, 'class_name': 'mo7_caries', 'label': 'تسوس', 'confidence': 0.9},
        {'class_id': 6, 'class_name': 'Missing teeth', 'label': 'أسنان مفقودة', 'label_ar': 'محفوظ'},
    ]
    localized = localize_detections(detections)
    assert localized[0]['label_ar'] == 'تسوس'
    assert localized[1]['label_ar'] == 'محفوظ'  # kept when already present
    assert localized[0]['class_name'] == 'mo7_caries' and localized[0]['confidence'] == 0.9
    assert 'label_ar' not in detections[0]  # inputs are never mutated


def test_label_map_covers_glossary_and_loki_names():
    mapping = label_map()
    assert mapping['caries'] == 'تسوس'
    assert mapping['periapical_lesion'] == 'آفة حول الذروة'
    assert mapping['Missing teeth'] == 'أسنان مفقودة'
