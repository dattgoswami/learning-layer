"""Ed25519 signing for receipts.

Two backends behind one API:

- ``cryptography`` (libsodium-grade, used automatically when installed);
- a pure-Python RFC 8032 reference implementation (stdlib-only fallback).

Both produce identical, deterministic signatures — Ed25519 is deterministic
by construction, which matters here: re-signing the same canonical receipt
bytes with the same key yields the same signature, so receipts are
reproducible artifacts, not one-off attestations.

The pure-Python path is transcribed from the RFC 8032 reference code. It is
not constant-time; that is acceptable for this use (local signing of public
artifacts, no remote oracle), and the ``fastsign`` extra swaps in
``cryptography`` for anything beyond that.

Key encodings used across the project:
- public key:  ``ed25519:<64 hex>``   (32-byte compressed point)
- signature:   ``ed25519:<128 hex>``  (64-byte R || S)
- seed file:   64 hex chars (the 32-byte private seed), mode 0600
"""

from __future__ import annotations

import hashlib
import os
import secrets

# --- backend selection ------------------------------------------------------

_FORCE = os.environ.get("LL_SIGNING_BACKEND", "").strip().lower()
try:  # pragma: no cover - exercised only when cryptography is installed
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )
    from cryptography.exceptions import InvalidSignature

    _HAVE_CRYPTOGRAPHY = True
except ImportError:
    _HAVE_CRYPTOGRAPHY = False

_USE_CRYPTOGRAPHY = _HAVE_CRYPTOGRAPHY and _FORCE != "purepy"


def backend() -> str:
    return "cryptography" if _USE_CRYPTOGRAPHY else "purepy-rfc8032"


# --- pure-Python Ed25519 (RFC 8032 reference implementation) ----------------

_p = 2**255 - 19
_q = 2**252 + 27742317777372353535851937790883648493


def _inv(x: int) -> int:
    return pow(x, _p - 2, _p)


_d = (-121665 * _inv(121666)) % _p
_sqrt_m1 = pow(2, (_p - 1) // 4, _p)


def _recover_x(y: int, sign: int):
    if y >= _p:
        return None
    x2 = (y * y - 1) * _inv(_d * y * y + 1) % _p
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_p + 3) // 8, _p)
    if (x * x - x2) % _p != 0:
        x = x * _sqrt_m1 % _p
    if (x * x - x2) % _p != 0:
        return None
    if (x & 1) != sign:
        x = _p - x
    return x


_g_y = (4 * _inv(5)) % _p
_g_x = _recover_x(_g_y, 0)
_G = (_g_x, _g_y, 1, _g_x * _g_y % _p)
_NEUTRAL = (0, 1, 1, 0)


def _point_add(P, Q):
    A = (P[1] - P[0]) * (Q[1] - Q[0]) % _p
    B = (P[1] + P[0]) * (Q[1] + Q[0]) % _p
    C = 2 * P[3] * Q[3] * _d % _p
    D = 2 * P[2] * Q[2] % _p
    E, F, G, H = B - A, D - C, D + C, B + A
    return (E * F % _p, G * H % _p, F * G % _p, E * H % _p)


def _point_mul(s: int, P):
    Q = _NEUTRAL
    while s > 0:
        if s & 1:
            Q = _point_add(Q, P)
        P = _point_add(P, P)
        s >>= 1
    return Q


def _point_equal(P, Q) -> bool:
    if (P[0] * Q[2] - Q[0] * P[2]) % _p != 0:
        return False
    if (P[1] * Q[2] - Q[1] * P[2]) % _p != 0:
        return False
    return True


def _point_compress(P) -> bytes:
    zinv = _inv(P[2])
    x = P[0] * zinv % _p
    y = P[1] * zinv % _p
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def _point_decompress(s: bytes):
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % _p)


def _sha512_modq(data: bytes) -> int:
    return int.from_bytes(hashlib.sha512(data).digest(), "little") % _q


def _secret_expand(seed: bytes):
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def _purepy_public(seed: bytes) -> bytes:
    a, _ = _secret_expand(seed)
    return _point_compress(_point_mul(a, _G))


def _purepy_sign(seed: bytes, msg: bytes) -> bytes:
    a, prefix = _secret_expand(seed)
    A = _point_compress(_point_mul(a, _G))
    r = _sha512_modq(prefix + msg)
    Rs = _point_compress(_point_mul(r, _G))
    h = _sha512_modq(Rs + A + msg)
    s = (r + h * a) % _q
    return Rs + int.to_bytes(s, 32, "little")


def _is_small_order(P) -> bool:
    """True for points in the order-8 torsion subgroup (incl. the identity).

    The raw RFC 8032 verification equation accepts forgeries built from
    small-order A/R (e.g. the all-zeros key), so — like libsodium — we reject
    them outright: 8*P == identity iff P is small-order.
    """
    return _point_equal(_point_mul(8, P), _NEUTRAL)


def _purepy_verify(public: bytes, msg: bytes, signature: bytes) -> bool:
    if len(public) != 32 or len(signature) != 64:
        return False
    A = _point_decompress(public)
    if A is None or _is_small_order(A):
        return False
    Rs = signature[:32]
    R = _point_decompress(Rs)
    if R is None or _is_small_order(R):
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _q:
        return False
    h = _sha512_modq(Rs + public + msg)
    return _point_equal(_point_mul(s, _G), _point_add(R, _point_mul(h, A)))


# --- public API --------------------------------------------------------------


class Signer:
    """Holds a 32-byte Ed25519 seed and signs canonical receipt bytes."""

    def __init__(self, seed: bytes):
        if len(seed) != 32:
            raise ValueError("Ed25519 seed must be exactly 32 bytes")
        self._seed = seed
        if _USE_CRYPTOGRAPHY:  # pragma: no cover
            key = Ed25519PrivateKey.from_private_bytes(seed)
            from cryptography.hazmat.primitives import serialization

            self._key = key
            self._public = key.public_key().public_bytes(
                serialization.Encoding.Raw, serialization.PublicFormat.Raw
            )
        else:
            self._key = None
            self._public = _purepy_public(seed)

    @classmethod
    def generate(cls) -> "Signer":
        return cls(secrets.token_bytes(32))

    @classmethod
    def from_seed_hex(cls, seed_hex: str) -> "Signer":
        return cls(bytes.fromhex(seed_hex.strip()))

    @property
    def seed_hex(self) -> str:
        return self._seed.hex()

    @property
    def public_key(self) -> str:
        return "ed25519:" + self._public.hex()

    @property
    def fingerprint(self) -> str:
        """Short stable identifier for the key: first 16 hex of sha256(pub)."""
        return hashlib.sha256(self._public).hexdigest()[:16]

    def sign(self, message: bytes) -> str:
        if _USE_CRYPTOGRAPHY:  # pragma: no cover
            sig = self._key.sign(message)
        else:
            sig = _purepy_sign(self._seed, message)
        return "ed25519:" + sig.hex()


def verify_signature(public_key: str, message: bytes, signature: str) -> bool:
    try:
        pub = bytes.fromhex(_strip(public_key))
        sig = bytes.fromhex(_strip(signature))
    except ValueError:
        return False
    if _USE_CRYPTOGRAPHY:  # pragma: no cover
        try:
            Ed25519PublicKey.from_public_bytes(pub).verify(sig, message)
            return True
        except (InvalidSignature, ValueError):
            return False
    return _purepy_verify(pub, msg=message, signature=sig)


def _strip(value: str) -> str:
    return value.split(":", 1)[1] if value.startswith("ed25519:") else value
