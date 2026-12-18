# Fine-tuned Whisper Small evaluation

## Evaluation setup

Both systems were evaluated on the official locked ArzEn test split (1,470 utterances,
2.87 hours of audio). The fine-tuned system uses the LoRA adapter selected by validation loss
at epoch 3 (`checkpoint-627`). Code for training and the training history are described in
[training_results.md](training_results.md).

| Setting | Value |
|---|---|
| Base model | `openai/whisper-small` |
| Model revision | `973afd24965f72e36ca33b3055d56a652f456b4d` |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB) |
| PyTorch / CUDA / Transformers | 2.7.1+cu128 / 12.8 / 4.52.4 |
| Seed | 42 |
| Audio | 16 kHz mono |
| Base model precision | FP16 |
| Batch size | 32 |
| Decoding | Greedy, Arabic transcription mode |
| Maximum new tokens | 256 |

The two evaluations use the same processor, decoding settings, reference transcripts and
`src/metrics.py`. Both references and predictions use the project's documented normalization
with fillers removed. The saved prediction IDs and references were verified against the official
test dataset, and scores were recomputed from both prediction files.

## Test results

| Metric | Zero-shot baseline | LoRA fine-tuned | Improvement (percentage points) |
|---|---:|---:|---:|
| WER (lower is better) | 98.71% | **46.04%** | 52.67 |
| CER (lower is better) | 71.91% | **21.90%** | 50.01 |
| English-token WER (lower is better) | 97.12% | **22.26%** | 74.86 |
| Arabic-token WER (lower is better) | 99.01% | **50.54%** | 48.46 |
| Arabic-token accuracy (higher is better) | 26.03% | **60.47%** | 34.44 |

Relative WER reduction is `(baseline WER - fine-tuned WER) / baseline WER × 100`.
The fine-tuned model achieved a **53.36% relative WER reduction**, exceeding the proposal's
20% target. CER was reduced by 69.55%, English-token WER by 77.08% and Arabic-token WER by
48.95%. Arabic-token accuracy increased by 34.44 percentage points. The remaining overall WER
of 46.04% indicates that a substantial number of transcription errors remain.

The test data is informal interview speech from ArzEn. No separately consented lecture test set
or user evaluation was conducted. The results therefore measure recognition on the held-out
ArzEn domain, and do not establish lecture-domain accuracy or accessibility effectiveness.

![Baseline and fine-tuned comparison](../data/comparison/comparison.png)

## Word error counts

| Error type | Zero-shot baseline | LoRA fine-tuned |
|---|---:|---:|
| Substitutions | 12,933 | 7,805 |
| Deletions | 6,696 | 1,378 |
| Insertions | 5,338 | 2,462 |
| Total | 24,967 | 11,645 |

## GPU inference performance

| Measurement | Zero-shot baseline | LoRA fine-tuned |
|---|---:|---:|
| Test audio duration | 10,337.21 s | 10,337.21 s |
| Inference runtime | 423.729 s | 200.143 s |
| Peak allocated GPU memory | 2.719 GB | 2.842 GB |

The fine-tuned evaluation took 3 minutes 20 seconds for the full test set, approximately 2.12
times faster than the initial zero-shot evaluation on this GPU.

The detailed [error analysis](error_analysis.md) examines the remaining errors by language,
utterance group, speaker, clip duration and representative transcript examples.

## Reproduce

From the project root, with the prepared data, pretrained model and trained adapter available:

```powershell
.venv/Scripts/python scripts/whisper_baseline.py --split test --batch-size 32
.venv/Scripts/python scripts/whisper_baseline.py --fine-tuned --split test --batch-size 32
.venv/Scripts/python scripts/compare_models.py
```

## Saved results

- `data/baseline/test/metrics.json` and `predictions.csv` contain the original zero-shot results.
- `data/whisper_lora/evaluation/test/metrics.json` and `predictions.csv` contain the fine-tuned results.
- `data/comparison/comparison.json` contains the exact comparison metrics, relative improvements, error counts and inference measurements.
- `data/comparison/comparison.csv` contains the comparison table.
- `data/comparison/paired_predictions.csv` aligns both model predictions with the same reference for all 1,470 utterances.
- `data/comparison/comparison.png` is the comparison chart.
