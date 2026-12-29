"""RFC 8785 JSON Canonicalization Scheme (JCS).

Receipts, policies, skills, suites and episodes are content-addressed by the
SHA-256 of their JCS form, and receipts are signed over their JCS bytes.
Canonicalization rules implemented here:

- Object keys sorted by UTF-16 code units (RFC 8785 section 3.2.3).
- No insignificant whitespace.
- Strings serialized with the shortest JSON escapes; non-ASCII stays literal
  (matches ECMAScript ``JSON.stringify``, which Python's ``json`` string
  escaping agrees with when ``ensure_ascii=False``).
- Numbers serialized per ECMAScript ``Number::toString`` (section 3.2.2.3).
  NaN and Infinity are rejected. Integers outside IEEE-754 exact range
  (|n| > 2**53 - 1) are rejected rather than silently corrupted.

Receipts in this project deliberately store metrics as integers (counts,
basis points, parts-per-million) so canonical hashing never depends on float
subtleties; the float path exists for completeness and is fully tested.
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal

# Largest integer exactly representable as an IEEE-754 double. JSON numbers
# beyond this do not survive a round-trip through JCS-compliant parsers.
_MAX_SAFE_INT = 2**53 - 1


def canonicalize(value) -> bytes:
    """Return the RFC 8785 canonical JSON encoding of *value* as UTF-8 bytes."""
    parts: list[str] = []
    _write(value, parts)
    return "".join(parts).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_hash(doc: dict, exclude: tuple[str, ...] = ()) -> str:
    """Content address of *doc*: sha256 over its JCS form, minus *exclude* keys.

    Used to derive stable IDs (``sha256:<hex>``) for stored documents; the ID
    field itself is excluded so the hash covers everything but the address.
    """
    body = {k: v for k, v in doc.items() if k not in exclude}
    return "sha256:" + sha256_hex(canonicalize(body))


def _write(value, parts: list[str]) -> None:
    if value is None:
        parts.append("null")
    elif value is True:
        parts.append("true")
    elif value is False:
        parts.append("false")
    elif isinstance(value, str):
        # Python's escaping (shortest escapes, lowercase \u00xx for controls,
        # literal non-ASCII) matches JCS string serialization.
        parts.append(json.dumps(value, ensure_ascii=False))
    elif isinstance(value, int):
        if abs(value) > _MAX_SAFE_INT:
            raise ValueError(
                f"integer {value} exceeds IEEE-754 exact range (2**53 - 1); "
                "JCS cannot represent it interoperably"
            )
        parts.append(str(value))
    elif isinstance(value, float):
        parts.append(_es_number(value))
    elif isinstance(value, (list, tuple)):
        parts.append("[")
        for i, item in enumerate(value):
            if i:
                parts.append(",")
            _write(item, parts)
        parts.append("]")
    elif isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f"JCS object keys must be str, got {type(key).__name__}")
        parts.append("{")
        # RFC 8785: sort keys as arrays of UTF-16 code units. Encoding to
        # UTF-16-BE and comparing bytes yields exactly that order (astral
        # chars sort by their surrogate pairs, i.e. before U+FFFF).
        for i, key in enumerate(sorted(value, key=lambda k: k.encode("utf-16-be"))):
            if i:
                parts.append(",")
            parts.append(json.dumps(key, ensure_ascii=False))
            parts.append(":")
            _write(value[key], parts)
        parts.append("}")
    else:
        raise TypeError(f"type {type(value).__name__} is not JCS-serializable")


def _es_number(x: float) -> str:
    """Serialize a float per ECMAScript Number::toString (RFC 8785 3.2.2.3)."""
    if math.isnan(x) or math.isinf(x):
        raise ValueError("NaN and Infinity are not permitted in JCS")
    if x == 0.0:  # covers -0.0: ECMAScript serializes it as "0"
        return "0"
    # repr() gives the shortest digit string that round-trips the double —
    # the same digits ECMAScript uses. Only the formatting rules differ.
    dec = Decimal(repr(x)).normalize()
    sign, digits, exponent = dec.as_tuple()
    s = "".join(str(d) for d in digits)
    k = len(s)
    n = exponent + k  # value == 0.<s> * 10**n

    if k <= n <= 21:
        body = s + "0" * (n - k)
    elif 0 < n <= 21:
        body = s[:n] + "." + s[n:]
    elif -6 < n <= 0:
        body = "0." + "0" * (-n) + s
    else:
        e = n - 1
        mantissa = s[0] + ("." + s[1:] if k > 1 else "")
        body = mantissa + "e" + ("+" if e >= 0 else "-") + str(abs(e))
    return ("-" if sign else "") + body
