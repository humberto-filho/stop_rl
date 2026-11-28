"""Sementes derivadas e reprodutíveis.

A mesma semente de partida produz sempre a mesma sequência de rodadas, mesmo
que a interface rode, pause ou acelere a reprodução. Nada no motor depende do
tempo real.
"""

from __future__ import annotations

import hashlib
import random


def derive_seed(*parts: object) -> int:
    """Deriva uma semente de 64 bits estável entre execuções.

    SHA-256 é usado em vez de ``hash()`` porque o hash de strings do Python é
    aleatorizado por processo; isso quebraria a reprodutibilidade.
    """

    payload = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def make_rng(*parts: object) -> random.Random:
    return random.Random(derive_seed(*parts))
