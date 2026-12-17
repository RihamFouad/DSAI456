import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.text_norm import (  # noqa: E402
    ARABIC, ENGLISH, english_ratio, is_code_switched, normalize_text, tag_tokens,
)


# ---------------------------------------------------------------- markup
@pytest.mark.parametrize("raw, expected", [
    ("ال+major", "ال major"),
    ("ال+dream*job", "ال dream job"),
    ("بت+handle#ي", "بت handle ي"),
    ("ف+I'm", "ف i'm"),
    ("[HES] طيب [LAUGHTER]", "طيب"),
    ("(HUM) انا", "انا"),
    ("[HES]", ""),
    ("ت .. تشوف", "ت تشوف"),
])
def test_corpus_markup(raw, expected):
    assert normalize_text(raw) == expected


# ---------------------------------------------------------------- Arabic
@pytest.mark.parametrize("raw, expected", [
    ("أنا إزاي آخر ٱلكتاب", "انا ازاي اخر الكتاب"),   # alef/hamza forms
    ("الجامعة", "الجامعه"),                            # taa marbuta
    ("على مستوى", "علي مستوي"),                        # alef maqsura
    ("فرضًا", "فرضا"),                                 # tanween
    ("مُدَرِّسَة", "مدرسه"),                            # harakat + shadda
    ("جـــدا", "جدا"),                                 # tatweel
    ("ﻻ", "لا"),                                       # presentation-form ligature
])
def test_arabic_orthography(raw, expected):
    assert normalize_text(raw) == expected


def test_hamza_on_carrier_kept():
    # Only alef-hamza forms are unified; ؤ ئ ء are left alone.
    assert normalize_text("مسؤول شيء") == "مسؤول شيء"


# ---------------------------------------------------------------- English
@pytest.mark.parametrize("raw, expected", [
    ("Okay I Think", "okay i think"),
    ("don't it’s", "don't it's"),
    ("part-time full-time", "part-time full-time"),
    ("R & D", "r d"),
    ("Merci ça", "merci ça"),            # French kept, accents kept
    ("'quoted'", "quoted"),
])
def test_english(raw, expected):
    assert normalize_text(raw) == expected


# ---------------------------------------------------------------- punctuation
def test_punctuation_removed():
    assert normalize_text("ماشي، طيب؟ okay, really? yes! end.") == "ماشي طيب okay really yes end"


# ---------------------------------------------------------------- numbers
@pytest.mark.parametrize("raw, expected", [
    ("نزلت هنا 2010", "نزلت هنا 2010"),
    ("الساعة ٤", "الساعه 4"),                 # Arabic-Indic -> Western
    ("0.1 percent", "0.1 percent"),            # decimal point kept
    ("1,000 جنيه", "1000 جنيه"),               # thousands separator dropped
    ("٣٫٥", "3.5"),                            # Arabic decimal separator
    ("semester 3.", "semester 3"),             # sentence-final period dropped
])
def test_numbers(raw, expected):
    assert normalize_text(raw) == expected


# ---------------------------------------------------------------- fillers
def test_fillers_kept_by_default():
    assert normalize_text("uh I think امم") == "uh i think امم"


def test_fillers_removed_for_scoring():
    assert normalize_text("uh I um think hmm امم ممم", remove_fillers=True) == "i think"


@pytest.mark.parametrize("word", ["اه", "أه", "أم", "هم", "ا", "يعني"])
def test_meaningful_words_not_treated_as_fillers(word):
    # اه/أه = "yes", أم = "or/mother", هم = "they", ا = truncated word, يعني = discourse word
    assert normalize_text(word, remove_fillers=True) != ""


# ---------------------------------------------------------------- no translation / idempotence
def test_never_translates_and_preserves_order():
    raw = "Okay طيب ال+project بتاعك كان about ايه؟"
    out = normalize_text(raw)
    assert out == "okay طيب ال project بتاعك كان about ايه"


@pytest.mark.parametrize("raw", [
    "Okay و ف .. في ال+weekends بتعملي ايه يوم اجازة؟",
    "[HES] أنا بدأت أ .. اهتم بال .. بال+major بتاعي starting من semester 3",
    "ال+pressure 0.1 percent من ال+atmospheric*pressure",
])
def test_idempotent(raw):
    once = normalize_text(raw)
    assert normalize_text(once) == once


def test_empty_input():
    assert normalize_text("") == ""
    assert normalize_text(None) == ""
    assert tag_tokens("") == []


# ---------------------------------------------------------------- tagging
def test_tag_tokens_basic():
    assert tag_tokens("ال major بتاعي") == [("ال", ARABIC), ("major", ENGLISH), ("بتاعي", ARABIC)]


def test_tag_tokens_numbers_follow_context():
    assert tag_tokens("semester 3 في") == [("semester", ENGLISH), ("3", ENGLISH), ("في", ARABIC)]
    assert tag_tokens("هنا 2010") == [("هنا", ARABIC), ("2010", ARABIC)]
    assert tag_tokens("2010 was") == [("2010", ENGLISH), ("was", ENGLISH)]
    assert tag_tokens("42") == [("42", ARABIC)]


def test_tag_tokens_apostrophe_hyphen_accent():
    assert [l for _, l in tag_tokens("don't part-time ça")] == [ENGLISH] * 3


def test_tag_tokens_mixed_token_majority():
    # Only happens on un-normalized text, e.g. "الmajor".
    assert tag_tokens("الmajor")[0][1] == ENGLISH
    assert tag_tokens("بتاعيx")[0][1] == ARABIC


def test_end_to_end_labels_on_corpus_sentence():
    norm = normalize_text("Okay [HES] كنت major إيه ال+major يعني؟")
    assert norm == "okay كنت major ايه ال major يعني"
    assert [l for _, l in tag_tokens(norm)] == [
        ENGLISH, ARABIC, ENGLISH, ARABIC, ARABIC, ENGLISH, ARABIC]


def test_ratio_and_cs():
    assert english_ratio("ال major") == 0.5
    assert english_ratio("") == 0.0
    assert is_code_switched("ال major")
    assert not is_code_switched("انا هنا")
    assert not is_code_switched("i am here")
