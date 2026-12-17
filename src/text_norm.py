"""Text normalization for Egyptian Arabic-English code-switched transcripts (ArzEn).

The rules are documented in docs/transcription_conventions.md; keep the two in sync.

Two public functions:
    normalize_text(text, remove_fillers=False) -> str
    tag_tokens(text) -> list[tuple[str, str]]   # labels: "ARABIC" / "ENGLISH"

Principles:
  * Never translate. English words stay English, Arabic words stay Arabic.
  * Numbers stay as digits (Arabic-Indic digits are mapped to 0-9); they are
    never spelled out, because the spoken language of a number is ambiguous.
  * Deterministic and dependency-free (stdlib only).
"""

import re
import unicodedata
from typing import List, Tuple

ARABIC = "ARABIC"
ENGLISH = "ENGLISH"

# --- Corpus markup --------------------------------------------------------
# Non-speech tags: [HES] [LAUGHTER] [HUM] [COUGH] [NOISE] [LAUGH] [BREATH], and (HUM).
_TAG_RE = re.compile(r"\[[^\]]*\]|\(\s*[A-Z]+\s*\)")
# Morpheme / phrase joiners: ال+major, ال+dream*job, بت+handle#ي
_JOINER_RE = re.compile(r"[+*#]")

# --- Arabic orthography -----------------------------------------------------
_ARABIC_CHAR_MAP = {
    "آ": "ا",  # آ -> ا
    "أ": "ا",  # أ -> ا
    "إ": "ا",  # إ -> ا
    "ٱ": "ا",  # ٱ -> ا
    "ة": "ه",  # ة -> ه
    "ى": "ي",  # ى -> ي
    "ی": "ي",  # Persian ye ی -> ي
    "ک": "ك",  # Persian keheh ک -> ك
}
# Harakat, tanween, shadda, sukun, superscript alef, Quranic marks, tatweel.
_DIACRITICS_RE = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")

# --- Digits -------------------------------------------------------------------
_DIGIT_MAP = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_DIGIT_MAP.update({ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")})
_DIGIT_MAP[ord("٫")] = "."   # Arabic decimal separator
_DIGIT_MAP[ord("٬")] = ","   # Arabic thousands separator

# --- Fillers (only removed when remove_fillers=True, i.e. for scoring) -------
# NOTE: Egyptian "اه"/"أه" means "yes" and is NOT a filler. Single "ا" is a
# truncated word start (false start), also NOT a filler.
_FILLER_RE = re.compile(
    r"^(?:u+h+|u+h*m+|h+m+|m{2,}|e+r+m*|a+h+|e+h+|mhm+|"   # English
    r"ا*م{2,}|ه+م{2,})$"                                   # Arabic: امم ممم هممم
    # ("ام" alone is NOT matched: after alef normalization it is أم = "or"/"mother".)
)

_LATIN_RE = re.compile(r"[A-Za-zÀ-ɏ]")
_ARABIC_LETTER_RE = re.compile(r"[ء-يٮ-ۓۺ-ۿ]")


def _is_word_char(ch: str) -> bool:
    return ch.isalnum()


def _strip_punctuation(text: str) -> str:
    """Replace punctuation/symbols by spaces, keeping:
    - apostrophes between letters (don't, master's),
    - hyphens between letters/digits (part-time, covid-19),
    - '.' between digits (0.1); ',' between digits is a thousands separator and is dropped.
    """
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        cat = unicodedata.category(ch)
        if not (cat.startswith("P") or cat.startswith("S")):
            out.append(ch)
            continue
        prev = text[i - 1] if i > 0 else ""
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == "'" and prev.isalpha() and nxt.isalpha():
            out.append(ch)
        elif ch == "-" and _is_word_char(prev) and _is_word_char(nxt):
            out.append(ch)
        elif ch == "." and prev.isdigit() and nxt.isdigit():
            out.append(ch)
        elif ch == "," and prev.isdigit() and nxt.isdigit():
            continue
        else:
            out.append(" ")
    return "".join(out)


def normalize_text(text: str, remove_fillers: bool = False) -> str:
    """Normalize a raw ArzEn transcript (or a model hypothesis).

    Training targets: normalize_text(raw)
    Scoring (WER/CER): normalize_text(ref_or_hyp, remove_fillers=True) on BOTH sides.
    """
    if not text:
        return ""
    # 1. Unicode compatibility form (Arabic presentation forms, full-width chars).
    text = unicodedata.normalize("NFKC", text)
    # 2. Non-speech tags.
    text = _TAG_RE.sub(" ", text)
    # 3. Morphological joiners -> space (paper tokenization: "ال major").
    text = _JOINER_RE.sub(" ", text)
    # 4. Typographic quotes / dashes -> ASCII.
    text = (text.replace("’", "'").replace("‘", "'").replace("`", "'")
                .replace("–", "-").replace("‐", "-"))
    # 5. Digits.
    text = text.translate(_DIGIT_MAP)
    # 6. Arabic: diacritics/tatweel, then letter unification.
    text = _DIACRITICS_RE.sub("", text)
    text = "".join(_ARABIC_CHAR_MAP.get(c, c) for c in text)
    # 7. Punctuation (incl. ".." hesitation marks, ، ؟ ؛).
    text = _strip_punctuation(text)
    # 8. Lowercase (only affects Latin script).
    text = text.lower()
    tokens = text.split()
    # 9. Optional filler removal.
    if remove_fillers:
        tokens = [t for t in tokens if not _FILLER_RE.match(t)]
    return " ".join(tokens)


def _script_of(token: str):
    n_lat = len(_LATIN_RE.findall(token))
    n_ar = len(_ARABIC_LETTER_RE.findall(token))
    if n_lat == 0 and n_ar == 0:
        return None
    return ENGLISH if n_lat > n_ar else ARABIC


def tag_tokens(text: str) -> List[Tuple[str, str]]:
    """Label each whitespace token of (already normalized) text as ARABIC or ENGLISH.

    - A token's label comes from its script (Latin -> ENGLISH, Arabic -> ARABIC;
      a mixed token takes the majority script).
    - Tokens with no letters (digits) take the label of the nearest preceding
      lettered token, else the following one, else ARABIC (the matrix language).
    """
    tokens = text.split()
    labels = [_script_of(t) for t in tokens]
    resolved: List[str] = []
    for i, lab in enumerate(labels):
        if lab is None:
            prev = next((resolved[j] for j in range(i - 1, -1, -1) if labels[j] is not None), None)
            nxt = next((labels[j] for j in range(i + 1, len(labels)) if labels[j] is not None), None)
            lab = prev or nxt or ARABIC
        resolved.append(lab)
    return list(zip(tokens, resolved))


def english_ratio(text: str) -> float:
    """Fraction of ENGLISH tokens in normalized text (0.0 for empty text)."""
    tags = tag_tokens(text)
    return sum(1 for _, l in tags if l == ENGLISH) / len(tags) if tags else 0.0


def is_code_switched(text: str) -> bool:
    return len({l for _, l in tag_tokens(text)}) == 2
