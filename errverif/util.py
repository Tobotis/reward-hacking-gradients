"""Deterministic seeding shared across phases."""

from __future__ import annotations

import hashlib

# derive_seed hashes (base_seed, namespace, key) into a reproducible seed; the namespace keeps
# streams apart (e.g. "bank" for vLLM sampling). stable_seed hashes a key with no base seed, so it is
# fixed across all runs (e.g. one model parameter's sketch tables).
_MAX_SEED = 2**31 - 1


def derive_seed(base_seed: int, namespace: str, key: str) -> int:
    payload = "\x1f".join((str(base_seed), namespace, key)).encode("utf-8")
    digest = hashlib.blake2s(payload, digest_size=4).digest()
    return int.from_bytes(digest, "big") % _MAX_SEED


def stable_seed(key: str) -> int:
    """Process-independent seed for a key. The hash is frozen: changing it changes the sketch plan,
    and so every Gram built with it."""
    digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFFFFFFFFFF
