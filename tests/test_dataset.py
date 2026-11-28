from __future__ import annotations

import json

import pytest

from stop_sim.config import DEFAULT_DATASET_PATH
from stop_sim.dataset import (
    LETTERS,
    TOTAL_WORDS,
    DatasetError,
    dataset_from_dict,
    load_dataset,
    normalize_word,
)


def _raw():
    return json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))


def test_dataset_has_26_letters_10_each_and_260_words(dataset):
    assert len(dataset.by_letter) == 26
    assert tuple(dataset.by_letter) == LETTERS
    assert dataset.total_words == TOTAL_WORDS == 260
    for letter in LETTERS:
        assert len(dataset.words_for(letter)) == 10


def test_dataset_has_no_duplicates_after_normalization(dataset):
    canonical = [normalize_word(word) for word in dataset.all_words()]
    assert len(canonical) == 260
    assert len(set(canonical)) == 260


def test_every_word_starts_with_its_letter(dataset):
    for letter in LETTERS:
        for word in dataset.words_for(letter):
            assert normalize_word(word)[0].upper() == letter


def test_original_spelling_is_preserved(dataset):
    assert "Árvore" in dataset.words_for("A")
    assert "Coração" in dataset.words_for("C")
    assert dataset.canonical("Árvore") == "arvore"
    assert normalize_word("ÁRVORE") == "arvore"


def test_k_w_y_loans_are_documented(dataset):
    note = dataset.metadata["loanword_note"]
    assert "K" in note and "W" in note and "Y" in note
    assert "Karaokê" in dataset.words_for("K")
    assert "Whisky" in dataset.words_for("W")
    assert "Yakisoba" in dataset.words_for("Y")


def test_dataset_rejects_duplicate_after_normalization():
    raw = _raw()
    words = raw["letters"]["A"]
    words[1] = words[0].swapcase()
    with pytest.raises(DatasetError, match="Duplicata"):
        dataset_from_dict(raw)


def test_dataset_rejects_wrong_count():
    raw = _raw()
    raw["letters"]["B"].pop()
    with pytest.raises(DatasetError, match="exatamente 10"):
        dataset_from_dict(raw)


def test_dataset_rejects_wrong_initial_letter():
    raw = _raw()
    raw["letters"]["C"][0] = "Gato"
    with pytest.raises(DatasetError, match="começa com"):
        dataset_from_dict(raw)


def test_dataset_rejects_missing_or_extra_letter():
    raw = _raw()
    raw["letters"].pop("Z")
    with pytest.raises(DatasetError, match="26 letras"):
        dataset_from_dict(raw)

    raw = _raw()
    raw["letters"]["AA"] = ["Abacaxi"] * 10
    with pytest.raises(DatasetError, match="26 letras"):
        dataset_from_dict(raw)


def test_dataset_rejects_empty_or_non_alphabetic_words():
    raw = _raw()
    raw["letters"]["D"][0] = "  "
    with pytest.raises(DatasetError):
        dataset_from_dict(raw)

    raw = _raw()
    raw["letters"]["D"][0] = "doce-de-leite"
    with pytest.raises(DatasetError, match="apenas letras"):
        dataset_from_dict(raw)


def test_load_dataset_is_deterministic():
    a = load_dataset()
    b = load_dataset()
    assert a.digest == b.digest
    assert a.by_letter == b.by_letter


def test_raw_dataset_is_utf8_and_has_expected_shape():
    raw_bytes = DEFAULT_DATASET_PATH.read_bytes()
    raw_bytes.decode("utf-8")
    raw = json.loads(raw_bytes)
    assert set(raw) >= {"metadata", "letters"}
    assert set(raw["letters"]) == set(LETTERS)
