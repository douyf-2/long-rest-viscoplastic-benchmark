"""Minimal integrity, JSON validation, and hashing helpers for Study 1 evaluation utilities."""
import hashlib
import json
import math
from pathlib import Path
import re


CARD = {'file': 'OPENING_CARD_V1_DRAFT.md', 'scope': 'public_release'}


class OpeningFailure(RuntimeError):
    def __init__(self, category, message, **details):
        super().__init__(message)
        self.category, self.details = category, details


def need(condition, message, category='F2', **details):
    if not condition:
        raise OpeningFailure(category, message, **details)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest_file(path):
    return sha(Path(path).read_bytes())


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def strict_json(raw):
    def pairs(items):
        out = {}
        for k, v in items:
            need(k not in out, 'Duplicate JSON key', key=k)
            out[k] = v
        return out

    def bad(x):
        raise OpeningFailure('F2', 'Non-finite JSON literal', literal=x)

    def finite(x):
        value = float(x)
        need(math.isfinite(value), 'Non-finite JSON number')
        return value

    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad, parse_float=finite)
    except (ValueError, UnicodeError) as exc:
        raise OpeningFailure('F2', 'Invalid UTF-8/JSON') from exc


def hash_value(value):
    need(isinstance(value, str) and re.fullmatch('[0-9a-fA-F]{64}', value) is not None,
         'SHA256 must have exactly 64 hexadecimal digits')
    return value


def cost_provenance(stage):
    return ('OPENING_CARD_V1_DRAFT.md', None)
