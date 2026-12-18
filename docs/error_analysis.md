# Whisper Small error analysis

## Method

The analysis uses the saved paired predictions for all 1,470 official ArzEn test utterances and
25,294 reference words after scoring normalization. The existing `src/text_norm.py` and
`src/metrics.py` functions normalize and align each reference and prediction.

Substitutions and deletions are attributed to the reference token's language. Insertions are
attributed to the predicted token's language. Language labels follow the project's script-based
token tagging rules, including the contextual labels for numbers. Subgroup WER is calculated from
the total word errors divided by the total reference words in that group.

The analysis uses the fixed epoch-3 adapter and the existing test predictions. See
[evaluation_results.md](evaluation_results.md) for the full model comparison.

## Overall error patterns

| Error type | Zero-shot | Fine-tuned | Relative reduction |
|---|---:|---:|---:|
| Substitutions | 12,933 | 7,805 | 39.65% |
| Deletions | 6,696 | 1,378 | 79.42% |
| Insertions | 5,338 | 2,462 | 53.88% |
| Total | 24,967 | 11,645 | 53.36% |

Deletions saw the largest relative reduction. Substitutions account for 67.02% of the fine-tuned
model's remaining word errors, making incorrect word recognition the largest residual error type.

![Word error types](../data/error_analysis/word_error_types.png)

| Utterance-level outcome | Count | Share of test utterances |
|---|---:|---:|
| Improved | 1,246 | 84.76% |
| Same word-error count | 138 | 9.39% |
| Worsened | 86 | 5.85% |

Exact normalized matches increased from 11 utterances to 83. Utterances with WER above 100%
decreased from 123 to 27. WER can exceed 100% when insertions make the total error count larger
than the number of reference words.

## Code-switching, duration and speaker breakdown

| Group | Utterances | Zero-shot WER | Fine-tuned WER | Reduction (percentage points) |
|---|---:|---:|---:|---:|
| Code-switched | 906 | 97.98% | 41.67% | 56.31 |
| Non-code-switched | 564 | 101.05% | 60.12% | 40.93 |
| Under 5 seconds | 647 | 111.77% | 48.69% | 63.08 |
| 5 to under 10 seconds | 465 | 95.34% | 45.09% | 50.25 |
| 10 seconds or more | 358 | 96.39% | 45.74% | 50.66 |

Speech groups use the original dataset's `is_code_switched` flag. The fine-tuned model performed
better on code-switched utterances (41.67% WER) than on non-code-switched utterances (60.12% WER).
English-token WER within code-switched utterances fell from 97.25% to 22.00%. The difference in
utterance groups also reflects their different word and speaker distributions.

Short clips had the highest remaining WER of the three duration groups. All 13 test speakers
showed lower WER after fine-tuning. Fine-tuned speaker-level WER ranged from 31.54% for S24
(142 utterances) to 64.09% for S35 (94 utterances). Complete speaker, duration and language
metrics are in `data/error_analysis/group_metrics.csv`.

![WER by speech type and duration](../data/error_analysis/group_wer.png)

## Language-specific patterns

| Model | Token language | Substitutions | Deletions | Insertions | Total |
|---|---|---:|---:|---:|---:|
| Zero-shot | Arabic | 10,182 | 5,548 | 5,324 | 21,054 |
| Zero-shot | English | 2,751 | 1,148 | 14 | 3,913 |
| Fine-tuned | Arabic | 7,152 | 1,254 | 2,342 | 10,748 |
| Fine-tuned | English | 653 | 124 | 120 | 897 |

Arabic accounts for 92.30% of the remaining word errors under the project's language attribution.
The overall Arabic-token WER is 50.54%, while English-token WER is 22.26%.

### Substitutions across language labels

| Reference → predicted token language | Zero-shot | Fine-tuned |
|---|---:|---:|
| English → Arabic | 2,746 | 367 |
| Arabic → English | 20 | 285 |

English-to-Arabic aligned substitutions decreased by 86.64%, consistent with the improved
preservation of English terms. Arabic-to-English substitutions increased, showing that language
selection remains an error source. These counts are based on alignment and token script labels.
They can include transliteration, translation-like output, mixed-script words and other
substitutions.

### Frequent residual word errors

| Error type | Reference token | Predicted token | Count |
|---|---|---|---:|
| Arabic substitution | كانت | كت | 30 |
| Arabic substitution | فيه | في | 23 |
| Arabic substitution | هو | و | 17 |
| Arabic deletion | و | — | 87 |
| Arabic deletion | ال | — | 78 |
| Arabic insertion | — | ال | 509 |
| Arabic insertion | — | و | 318 |
| Arabic insertion | — | مش | 205 |
| English substitution | mainly | many | 4 |
| English substitution | siemens | semen's | 4 |

Frequent Arabic errors include function words, clitics and word-boundary differences. Fine-tuning
also leaves some English near-sounding substitutions and missed technical terms. The complete
top-ten error lists by operation, model and language are in `data/error_analysis/common_errors.csv`.

## Representative transcription examples

Examples below are drawn from the ArzEn test transcripts (Hamed et al., LREC 2020), paired with
the actual saved predictions. The utterance IDs allow each example to be traced to the results.

### 1. Technical English words preserved

`S22-C03-R22_013394-014450` · WER 100.0% → 6.2%

- **Reference** — عملنا قبل كده games، عملنا application .. web applications، عملنا .. أشتغلنا software اللي هو full stack development
- **Zero-shot** — نعمل جيمز و ويب ابلكيشن و اشتغل نصف توير وهو فولستاك
- **Fine-tuned** — عملنا بلي كده games عملنا application web applications عملنا اشتغلنا software اللي هو full stack development

The fine-tuned prediction retains the English software-related terms in Latin script.

### 2. Exact normalized code-switched transcript

`S24-C03-R24_105251-106205` · WER 100.0% → 0.0%

- **Reference** — Okay [HES] هو I might say that I look up to many people in different things
- **Zero-shot** — حسناً، أخبرتك أني أرى بمثال في الأشياء الأخرى
- **Fine-tuned** — okay هو i might say that i look up to many people in different things

The fine-tuned prediction matches the reference after normalization, including the English
phrase and Arabic token.

### 3. Residual Arabic-to-English substitution

`S32-C03-R32_085284-085817` · WER 40.0% → 70.0%

- **Reference** — علشان هو دكتور بيطري من أحسن الدكاترة على مستوي العالم
- **Zero-shot** — لذلك هو دكتور بيتاري من أحسن الدكترة على المصطع العالم
- **Fine-tuned** — عليش هنا هو doctor battery من احسن الdakaterه علم سطاع العالم

The fine-tuned prediction substitutes English words and mixed-script output into an Arabic
utterance. This illustrates a language-selection regression.

### 4. Remaining technical-term recognition error

`S35-C03-R35_036562-037029` · WER 100.0% → 112.5%

- **Reference** — أشتغل في my field بصراحة اللي هو mechatronics
- **Zero-shot** — أشترف ما فيه يد بسراحة للمونك تونكس
- **Fine-tuned** — اشتغرف ماي feel بسرعه اللي و انا كنت شروكس

The fine-tuned model produces `feel` in place of `field` and fails to preserve `mechatronics`.

### 5. Additional words at a segment boundary

`S24-C03-R24_059832-060848` · WER 175.0% → 141.7%

- **Reference** — عشان كده أصلا أنا دخلت الجامعة ودخلت digital media engineering especially علشان
- **Fine-tuned** — فعشان كده اصلا دخلت الجامعه و دخلت digital media engineering especially علشان i thought that it was really related to what i wanted to learn

Both models produce the added English phrase, which matches the beginning of the following
reference (`S24-C03-R24_060848-061947`). This indicates a possible transcript or audio-boundary
alignment issue. Audio review is needed to determine the cause of these scored insertions.

## Reproduce and saved outputs

```powershell
.venv/Scripts/python scripts/analyze_errors.py
```

All generated results are stored in `data/error_analysis/`:

| File | Contents |
|---|---|
| `summary.json` | Overall counts, exact matches and cross-language substitutions |
| `utterance_errors.csv` | Both predictions and edit counts for every test utterance |
| `group_metrics.csv` | WER, CER and language-specific metrics by speech type, duration and speaker |
| `language_errors.csv` | Word edit counts by model and language |
| `common_errors.csv` | Most frequent token errors by model, language and operation |
| `examples.csv` | Largest improvements, regressions and high fine-tuned WER among readable-length clips |
| `group_wer.png` | WER comparison chart by speech type and clip duration |
| `word_error_types.png` | Word error count comparison chart |

The automatic example selection uses clips of 5–18 reference words and at most 30 words in each
prediction. The qualitative examples above illustrate observed patterns. Identifying acoustic
causes and validating segment-boundary issues require a separate audio review.
