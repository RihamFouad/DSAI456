import pytest

from src.metrics import compute_metrics


def test_normalizes_both_transcripts():
    scores = compute_metrics(["أحب ال+model [HES]"], ["احب ال MODEL, uh"])
    assert scores["wer"] == 0
    assert scores["cer"] == 0
    assert scores["english_token_wer"] == 0
    assert scores["arabic_token_accuracy"] == 100


def test_word_errors():
    scores = compute_metrics(["one two three"], ["one four"])
    assert scores["wer"] == pytest.approx(200 / 3)
    assert scores["substitutions"] == 1
    assert scores["deletions"] == 1
    assert scores["insertions"] == 0


def test_cross_script_substitution():
    scores = compute_metrics(["ده model كبير"], ["ده موديل كبير"])
    assert scores["english_token_wer"] == 100
    assert scores["arabic_token_wer"] == 0
    assert scores["arabic_token_accuracy"] == 100
    assert scores["substitutions"] == 1


def test_english_insertion_in_arabic_utterance():
    scores = compute_metrics(["ده model", "كبير"], ["ده model", "كبير test"])
    assert scores["wer"] == pytest.approx(100 / 3)
    assert scores["english_token_wer"] == 100
    assert scores["arabic_token_wer"] == 0
    assert scores["insertions"] == 1


def test_arabic_accuracy():
    scores = compute_metrics(["ده model كبير"], ["ده model صغير"])
    assert scores["arabic_token_wer"] == 50
    assert scores["arabic_token_accuracy"] == 50
    assert scores["english_token_wer"] == 0


def test_corpus_rates_are_weighted_by_reference_length():
    scores = compute_metrics(["hi", "one two three four"], ["", "one two three four"])
    assert scores["wer"] == 20
    assert scores["english_token_wer"] == 20
    assert scores["cer"] == pytest.approx(200 / 20)


def test_character_errors_include_spaces():
    scores = compute_metrics(["a b"], ["ab"])
    assert scores["cer"] == pytest.approx(100 / 3)


def test_empty_reference_and_hypothesis():
    scores = compute_metrics(["", "model"], ["extra", ""])
    assert scores["wer"] == 200
    assert scores["english_token_wer"] == 200
    assert scores["arabic_token_wer"] is None
    assert scores["insertions"] == 1
    assert scores["deletions"] == 1

    empty = compute_metrics([""], [""])
    assert empty["wer"] is None
    assert empty["cer"] is None


def test_number_of_utterances_must_match():
    with pytest.raises(ValueError):
        compute_metrics(["one"], ["one", "two"])
