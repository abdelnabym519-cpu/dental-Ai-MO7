import pytest

from app.names_meta import parse_names


def test_dict_literal_string_ultralytics_style():
    # The real models/loki_31_seg.onnx stores exactly this shape (int keys).
    assert parse_names("{0: 'Caries', 1: 'Crown', 2: 'Filling'}") == ['Caries', 'Crown', 'Filling']


def test_json_string_with_numeric_string_keys():
    assert parse_names('{"0": "Caries", "1": "Crown"}') == ['Caries', 'Crown']


def test_numeric_string_keys_in_dict_literal():
    assert parse_names("{'0': 'Caries', '1': 'Crown', '2': 'Filling'}") == ['Caries', 'Crown', 'Filling']


def test_mixed_int_and_numeric_string_keys():
    assert parse_names("{0: 'Caries', '1': 'Crown', 2: 'Filling'}") == ['Caries', 'Crown', 'Filling']


def test_list_literal_string():
    assert parse_names("['caries', 'cyst']") == ['caries', 'cyst']


def test_json_list_string():
    assert parse_names('["caries", "cyst"]') == ['caries', 'cyst']


def test_already_parsed_dict_and_list():
    assert parse_names({'0': 'a', 1: 'b'}) == ['a', 'b']
    assert parse_names(['a', 'b']) == ['a', 'b']


def test_non_contiguous_keys_rejected_with_raw_excerpt():
    with pytest.raises(ValueError) as excinfo:
        parse_names("{0: 'a', 2: 'b'}")
    message = str(excinfo.value)
    assert 'contiguous' in message
    assert "{0: 'a', 2: 'b'}" in message


def test_garbage_rejected_with_first_200_chars():
    raw = 'A' * 200 + 'MARKER_Beyond_The_Excerpt'
    with pytest.raises(ValueError) as excinfo:
        parse_names(raw)
    message = str(excinfo.value)
    assert raw[:200] in message
    assert 'MARKER_Beyond_The_Excerpt' not in message


def test_non_integer_key_rejected_with_excerpt():
    with pytest.raises(ValueError) as excinfo:
        parse_names("{'tooth': 'a', 'crown': 'b'}")
    message = str(excinfo.value)
    assert 'tooth' in message and 'integer' in message


def test_non_string_values_rejected_with_excerpt():
    with pytest.raises(ValueError) as excinfo:
        parse_names("{0: 'a', 1: 2}")
    assert "{0: 'a', 1: 2}" in str(excinfo.value)


def test_empty_and_wrong_types_rejected():
    for raw in ('', '   ', '[]', '{}', "['a', '']", '{0: ""}', 42, None, 3.5):
        with pytest.raises(ValueError):
            parse_names(raw)
