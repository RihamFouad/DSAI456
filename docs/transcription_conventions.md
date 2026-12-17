# Transcription and normalization conventions (ArzEn)

Everyone on the team must use **`src/text_norm.py`** for training targets, model outputs and
scoring, so that WER/CER numbers are comparable. Do not write your own cleanup code. If a rule
needs to change, change it in `src/text_norm.py`, add a test to `tests/test_text_norm.py`, and
update this document in the same commit.

```python
from src.text_norm import normalize_text, tag_tokens

target = normalize_text(raw_transcript)                  # Whisper training label
ref = normalize_text(reference, remove_fillers=True)     # scoring: apply to BOTH sides
hyp = normalize_text(model_output, remove_fillers=True)
tag_tokens(ref)   # [("ال", "ARABIC"), ("major", "ENGLISH"), ...]
```

The dataset produced by `scripts/prepare_data.py` contains both `text_raw` (corpus original,
untouched) and `text` (= `normalize_text(text_raw)`).

## 1. Ground rules

1. **Never translate.** English words stay English in Latin script, Arabic words stay Arabic in
   Arabic script, and French words (`merci`, `ça`) are kept as spoken. Do not transliterate
   either way.
2. **Keep word order** exactly as spoken. Code-switch points are the thing we are modelling.
3. **Numbers stay as digits.** We never spell them out, because `2010` may have been spoken in
   Arabic or in English and the transcript does not say which.
4. **The test split is locked.** `configs/test_split.lock.json` holds a SHA-256 of the official
   test utterances (IDs, times, raw text). `prepare_data.py` aborts if they change. Never tune
   on test, and never edit test transcripts.

## 2. Corpus markup (input format)

The ArzEn transcripts (Kaldi `text` file) use these conventions:

| Markup | Meaning | Example (raw) | Normalized |
|---|---|---|---|
| `+` | Arabic prefix attached to an English word | `ال+major`, `بت+handle` | `ال major`, `بت handle` |
| `#` | Arabic suffix attached to an English stem | `بت+handle#ي` | `بت handle ي` |
| `*` | joins the words of an English phrase under one clitic | `ال+dream*job` | `ال dream job` |
| `[HES]` `[HUM]` `(HUM)` | hesitation / humming | `[HES] طيب` | `طيب` |
| `[LAUGHTER]` `[LAUGH]` `[COUGH]` `[NOISE]` `[BREATH]` | non-speech events | `اقنعتني [LAUGHTER]` | `اقنعتني` |
| `..` | hesitation / false start / repetition boundary | `ت .. تشوف` | `ت تشوف` |

The `+`, `#` and `*` markers become **spaces**, so clitics are separate tokens. This matches the
tokenization used in the ArzEn paper (Hamed et al., 2020, Sec. 4.4.1), which keeps our
English-token percentages comparable to the published ones. Truncated words before `..` (e.g.
`ت`, `ا`) are kept: they were spoken.

## 3. Normalization rules, in order

| # | Rule | Before | After |
|---|---|---|---|
| 1 | Unicode NFKC (presentation forms, ligatures) | `ﻻ` | `لا` |
| 2 | Remove non-speech tags `[...]` and `(UPPERCASE)` | `[HES] انا` | `انا` |
| 3 | `+`, `*`, `#` become spaces | `ال+working*life` | `ال working life` |
| 4 | Typographic apostrophes and dashes become ASCII | `it’s` | `it's` |
| 5 | Arabic-Indic or Persian digits become 0-9; `٫` becomes `.` | `٤`, `٣٫٥` | `4`, `3.5` |
| 6 | Remove Arabic diacritics (harakat, tanween, shadda, sukun, dagger alef) and tatweel `ـ` | `فرضًا`, `جـــدا` | `فرضا`, `جدا` |
| 7a | Alef/hamza: `أ إ آ ٱ` become `ا` | `أنا إزاي آخر` | `انا ازاي اخر` |
| 7b | Taa marbuta: `ة` becomes `ه` | `الجامعة` | `الجامعه` |
| 7c | Alef maqsura: `ى` becomes `ي` (also Persian `ی` becomes `ي`, `ک` becomes `ك`) | `على` | `علي` |
| 8 | Remove punctuation and symbols (`، ؟ ؛ . , ? ! & ( ) "` ...), with the exceptions below | `ماشي، طيب؟` | `ماشي طيب` |
| 9 | Lowercase (affects only Latin script) | `Okay I Think` | `okay i think` |
| 10 | Collapse whitespace | | |

Exceptions to rule 8:

- **Apostrophe between letters** is kept: `don't`, `I'm`, `master's`.
- **Hyphen between letters or digits** is kept: `part-time`, `full-time`, `education-wise`.
- **Decimal point between digits** is kept: `0.1`. A **comma between digits** is a thousands
  separator and is dropped: `1,000` becomes `1000`.
- Everything else becomes a space: `R & D` becomes `r d`.

Deliberately **not** normalized:

- `ؤ`, `ئ` and `ء` are left as they are. Only alef-carried hamza is unified.
- Dialect spelling variants (`ازاي`/`إزاى`, `دلوقت`/`دلوقتي`) are not merged beyond rules 7a-7c.
- French accents stay (`ça`, `é`).

## 4. Fillers (`remove_fillers=True`, scoring only)

The corpus marks hesitations with `[HES]`, which is always removed (rule 2). It contains
essentially no written filler words. Model outputs might, though, so for **scoring only** we
also drop:

- English: `uh`, `um`, `uhm`, `hmm`, `hm`, `mm`, `er`, `erm`, `ah`, `eh`, `mhm` (and elongations such as `ummm`)
- Arabic: `امم`, `ممم`, `اممم`, `همم` (two or more `م`)

The following are **never** fillers:

- `اه` / `أه` / `آه` means "yes" in Egyptian Arabic (300+ occurrences).
- `أم` (normalizes to `ام`) means "or" or "mother".
- `هم` means "they".
- A single `ا` / `أ` is a truncated word start (false start).
- `يعني` is a discourse marker with lexical content.

Training targets keep everything except the tags (`remove_fillers=False`).

## 5. Language tags (`tag_tokens`)

Run `tag_tokens()` on **normalized** text. Each whitespace token gets `ARABIC` or `ENGLISH`:

- Latin letters (including accented letters) are `ENGLISH`. French words therefore count as
  `ENGLISH`, meaning "embedded language".
- Arabic letters are `ARABIC`. Split clitics such as `ال`, `ب` and `ي` count as Arabic tokens.
- A mixed-script token (only possible on un-normalized text, e.g. `الmajor`) takes the majority script.
- Tokens without letters (digits) take the label of the nearest **preceding** lettered token,
  else the following one, else `ARABIC` (the matrix language). Example: `semester 3` gives 3 as
  ENGLISH, `الساعه 4` gives 4 as ARABIC.

Helpers: `english_ratio(text)` and `is_code_switched(text)` (the utterance has both labels).

## 6. Data splits

- `data/arzen_official`: the official ArzEn train/dev/test (Hamed et al., 2020, Sec. 4.5).
  Interviewees are disjoint across splits. Both interviewers (I01, I02) are in **train only**.
  Use this split for every reported result.
- Caveat: train contains the interviewers' turns from the dev/test **sessions** (same room,
  microphone and topics, different speaker). This is how the official split is defined. Keep it
  in mind when interpreting dev/test results.
- `--resplit` additionally writes `data/arzen_speaker_resplit`, a speaker-disjoint re-split with
  seed 42. The test split stays locked; the remaining interviewees are shuffled into train/dev
  at about 80:10.
- Utterances whose normalized text is empty (4 in train: tag-only segments such as `[HUM]`) are
  kept in the dataset. Filter them before training with `ds.filter(lambda t: t != "", input_columns="text")`.
