"""Carregamento e validação do banco de palavras.

Regras verificadas:
* exatamente as 26 letras A--Z;
* exatamente 10 palavras por letra;
* nenhuma duplicata após normalização de acentos e caixa;
* a letra inicial normalizada de cada palavra coincide com a chave.

A grafia original é preservada para exibição; comparações internas usam a
forma normalizada.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .config import DEFAULT_DATASET_PATH

LETTERS: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
WORDS_PER_LETTER = 10
TOTAL_WORDS = len(LETTERS) * WORDS_PER_LETTER
_NORMALIZED_WORD_RE = re.compile(r"^[a-z]+$")


class DatasetError(ValueError):
    """Dataset inválido."""


def normalize_word(word: str) -> str:
    """Normaliza para comparação: sem acentos, minúsculo e sem espaços extras."""

    decomposed = unicodedata.normalize("NFKD", word)
    without_marks = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return without_marks.casefold().strip()


def _validate_word_list(
    letters_data: Mapping[str, Any],
) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    if not isinstance(letters_data, dict):
        raise DatasetError("A chave 'letters' deve ser um objeto JSON")
    keys = set(letters_data)
    expected = set(LETTERS)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        details = []
        if missing:
            details.append(f"faltando: {', '.join(missing)}")
        if extra:
            details.append(f"extras: {', '.join(extra)}")
        raise DatasetError(
            "As chaves devem ser as 26 letras A-Z (" + "; ".join(details) + ")"
        )

    result: dict[str, tuple[str, ...]] = {}
    seen: dict[str, tuple[str, str]] = {}
    for letter in LETTERS:
        raw_words = letters_data[letter]
        if not isinstance(raw_words, list):
            raise DatasetError(f"A letra {letter} deve conter uma lista de palavras")
        if len(raw_words) != WORDS_PER_LETTER:
            raise DatasetError(
                f"A letra {letter} deve ter exatamente {WORDS_PER_LETTER} palavras "
                f"(encontradas: {len(raw_words)})"
            )
        cleaned: list[str] = []
        for index, raw_word in enumerate(raw_words):
            if not isinstance(raw_word, str) or not raw_word.strip():
                raise DatasetError(f"Entrada vazia ou não textual em {letter}[{index}]")
            word = raw_word.strip()
            canonical = normalize_word(word)
            if not canonical or not _NORMALIZED_WORD_RE.fullmatch(canonical):
                raise DatasetError(
                    f"Palavra inválida em {letter}: {word!r} "
                    "(apenas letras são permitidas)"
                )
            initial = canonical[0].upper()
            if initial != letter:
                raise DatasetError(
                    f"A palavra {word!r} está na letra {letter}, "
                    f"mas começa com {initial!r} após normalização"
                )
            if canonical in seen:
                other_letter, other_word = seen[canonical]
                raise DatasetError(
                    f"Duplicata após normalização: {word!r} em {letter} e "
                    f"{other_word!r} em {other_letter} -> {canonical!r}"
                )
            seen[canonical] = (letter, word)
            cleaned.append(word)
        result[letter] = tuple(cleaned)

    if len(seen) != TOTAL_WORDS:
        raise DatasetError(
            f"Esperadas {TOTAL_WORDS} palavras únicas; obtidas {len(seen)}"
        )
    return result, {canonical: word for canonical, (_, word) in seen.items()}


def validate_dataset_data(
    letters_data: Mapping[str, Any],
) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    """Valida dados brutos e devolve (palavras por letra, mapa normalizado)."""

    return _validate_word_list(letters_data)


@dataclass(frozen=True, slots=True)
class Dataset:
    by_letter: Mapping[str, tuple[str, ...]]
    display_by_normalized: Mapping[str, str]
    metadata: Mapping[str, Any]
    digest: str

    def words_for(self, letter: str) -> tuple[str, ...]:
        letter = letter.upper()
        try:
            return self.by_letter[letter]
        except KeyError as exc:
            raise KeyError(f"Letra inválida: {letter!r}") from exc

    def all_words(self) -> tuple[str, ...]:
        return tuple(word for letter in LETTERS for word in self.by_letter[letter])

    def canonical(self, word: str) -> str:
        return normalize_word(word)

    @property
    def total_words(self) -> int:
        return sum(len(words) for words in self.by_letter.values())


def _compute_digest(
    letters_data: Mapping[str, Any], metadata: Mapping[str, Any]
) -> str:
    payload = json.dumps(
        {"letters": letters_data, "metadata": metadata},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def dataset_from_dict(raw: Mapping[str, Any]) -> Dataset:
    if not isinstance(raw, dict):
        raise DatasetError("O dataset raiz deve ser um objeto JSON")
    if "letters" not in raw:
        raise DatasetError("O dataset deve conter a chave 'letters'")
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, dict):
        raise DatasetError("'metadata' deve ser um objeto JSON")
    by_letter, display_by_normalized = validate_dataset_data(raw["letters"])
    return Dataset(
        by_letter=MappingProxyType(by_letter),
        display_by_normalized=MappingProxyType(display_by_normalized),
        metadata=MappingProxyType(metadata),
        digest=_compute_digest(raw["letters"], metadata),
    )


def load_dataset(path: str | Path | None = None) -> Dataset:
    dataset_path = Path(path) if path is not None else DEFAULT_DATASET_PATH
    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Dataset não encontrado: {dataset_path}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"JSON inválido em {dataset_path}: {exc}") from exc
    return dataset_from_dict(raw)
