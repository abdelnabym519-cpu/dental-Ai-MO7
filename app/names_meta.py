"""Parse ONNX custom-metadata \"names\" into an ordered list of class names.

Ultralytics exports store \"names\" as a Python-literal dict string such as
\"{0: 'Caries', 1: 'Crown', ...}\" (int keys); other tools use numeric-string
keys, a plain list, or JSON. parse_names() accepts all of those and rejects
anything else with a message that quotes the first 200 chars of the raw value.
"""
import ast
import json


def _invalid(raw, reason):
    excerpt = raw[:200] if isinstance(raw, str) else repr(raw)[:200]
    return ValueError(f'Invalid ONNX "names" metadata ({reason}); raw begins with: "{excerpt}"')


def parse_names(raw):
    """Parse an ONNX \"names\" metadata value into an ordered list of class names.

    Accepts a dict (literal string, JSON, or already parsed) with int or
    numeric-string keys contiguous from 0 to N-1, or a list of non-empty
    strings (literal string, JSON, or already parsed).
    """
    if isinstance(raw, (list, tuple, dict)):
        parsed = raw
    elif isinstance(raw, str):
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError) as literal_exc:
            try:
                parsed = json.loads(raw)
            except ValueError as json_exc:
                raise _invalid(raw, f'not a Python literal or JSON: {literal_exc}') from json_exc
    else:
        raise _invalid(raw, 'expected a string, list, or dict')
    if isinstance(parsed, dict):
        pairs = []
        for key, value in parsed.items():
            if isinstance(key, bool) or not isinstance(key, (int, str)):
                raise _invalid(raw, f'key {key!r} is not an integer or numeric string')
            try:
                index = int(key)
            except ValueError:
                raise _invalid(raw, f'key {key!r} is not an integer or numeric string') from None
            pairs.append((index, value))
        pairs.sort(key=lambda pair: pair[0])
        if [index for index, _ in pairs] != list(range(len(pairs))):
            raise _invalid(raw, 'dict keys must be contiguous from 0 to N-1')
        names = [value for _, value in pairs]
    elif isinstance(parsed, (list, tuple)):
        names = list(parsed)
    else:
        raise _invalid(raw, 'expected a dict or list of class names')
    if not names or not all(isinstance(name, str) and name for name in names):
        raise _invalid(raw, 'class names must be non-empty strings')
    return names
