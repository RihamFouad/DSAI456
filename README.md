# CodeSwitch Captions

Egyptian Arabic–English lecture captioning with Whisper Small and LoRA. The project includes
an ArzEn data pipeline, a reproducible baseline and fine-tuned comparison, error analysis,
and a CPU-compatible Gradio web demo.

## Teammate setup

Clone the repository and create a fresh Python 3.11 virtual environment. The `data/` directory
and `.venv/` are excluded from Git. Ask the team for the shared `codeswitch-data.zip` archive,
then extract it into the repository root so that its `data/` folder sits beside `README.md`.
The archive includes the Whisper base model, trained LoRA adapter, validation sample, and the
saved training and evaluation results required by the demo and Docker build. The original
ArzEn corpus is distributed separately under its license.

On Windows PowerShell, run these commands from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q tests
.\.venv\Scripts\python scripts/caption_demo.py
```

Open http://127.0.0.1:7860/. The demo uses a compatible NVIDIA GPU when available, otherwise CPU.
For GPU training or evaluation, install the CUDA PyTorch wheel described in the baseline section
before installing the requirements. To build the CPU Docker image after extracting the archive:

```bash
docker build --platform linux/amd64 -t codeswitch-captions:submission .
docker run --rm -p 127.0.0.1:7860:7860 codeswitch-captions:submission
```

Docker must be installed and running. Retraining also requires the ArzEn corpus and a CUDA GPU;
see the data preparation and fine-tuning sections below.

## Layout

```
scripts/prepare_data.py           corpus -> HF DatasetDict (16 kHz mono) + manifests + stats
scripts/whisper_baseline.py       zero-shot and fine-tuned Whisper Small GPU evaluation
scripts/train_whisper.py          LoRA fine-tuning with Hugging Face Trainer
scripts/plot_training.py          plot the saved training and validation losses
scripts/compare_models.py          compare saved baseline and fine-tuned test results
scripts/analyze_errors.py          analyze word errors and utterance groups
scripts/caption_demo.py            launch the lecture captioning web demo
scripts/prepare_demo_sample.py     save an optional validation audio sample for the demo
scripts/verify_docker.py          verify the packaged demo and recompute saved evaluation scores
src/text_norm.py                  normalize_text(), tag_tokens()
src/metrics.py                    compute_metrics() for ASR evaluation
tests/test_text_norm.py           unit tests (pytest)
tests/test_metrics.py             evaluation metric tests
docs/transcription_conventions.md normalization rules every teammate must follow
configs/test_split.lock.json      hash of the locked official test split (committed)
data/                             generated, git-ignored
reports/                          local course references, archived experiments and submission PDFs (git-ignored)
```

## Reproduce

1. **Get the corpus** (not in git). Unzip `ArzEn_SpeechCorpus_1.0.zip` anywhere. The folder you
   point at must contain `ASR_files/`, `recordings/*.WAV` and `splits/`. Don't use the
   `__MACOSX/` copy, which holds only `._*` stub files.

2. **Environment** (Python 3.11):
   ```bash
   py -3.11 -m venv .venv            # Linux/macOS: python3.11 -m venv .venv
   # For NVIDIA GPU inference, install the CUDA PyTorch wheel shown below first.
   .venv/Scripts/python -m pip install -r requirements.txt     # exact: requirements-lock.txt
   ```

3. **Tests**
   ```bash
   .venv/Scripts/python -m pytest -q tests
   ```

4. **Build the dataset** (about 10 minutes, about 1.3 GB per version):
   ```bash
   .venv/Scripts/python scripts/prepare_data.py --corpus-dir D:/ArzEn_SpeechCorpus_1.0 --out-dir data
   # options: --no-audio (manifests + stats only), --resplit (also save speaker-disjoint re-split), --seed 42
   ```

5. **Load it**
   ```python
   from datasets import load_from_disk
   ds = load_from_disk("data/arzen_official")      # train / dev / test
   ds["train"][0]["audio"]["array"], ds["train"][0]["text"]
   ```

## Dataset fields

`id, audio (16 kHz mono), text (normalized target), text_raw (corpus original), speaker,
role (interviewer/interviewee), recording, kaldi_recording_id, start, end, duration,
is_code_switched`

## Evaluation metrics

Use the same function for all models. Pass matching lists of reference transcripts and
predicted transcripts, in the same utterance order:

```python
from src.metrics import compute_metrics

references = ["انا بحب ال+machine learning"]
hypotheses = ["أنا بحب ال machine"]
print(compute_metrics(references, hypotheses))
```

Both sides are normalized with fillers removed. WER, CER (including spaces), English-token
WER, Arabic-token WER and Arabic-token accuracy are returned as percentages. Errors are summed
across utterances before dividing by the total reference count. For language-specific WER,
align the full utterance first. Substitutions and deletions count toward the reference word's
language, and insertions count toward the inserted word's language. Arabic-token accuracy is
the percentage of reference Arabic words correctly matched. A percentage is `None` if its
reference count is zero.

## Zero-shot Whisper baseline

For an NVIDIA GPU with a compatible driver, install the CUDA 12.8 PyTorch wheel first:

```bash
.venv/Scripts/python -m pip install torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r requirements.txt
```

Run a small validation example to check the setup, then evaluate the official test split:

```bash
.venv/Scripts/python scripts/whisper_baseline.py --split dev --limit 8
.venv/Scripts/python scripts/whisper_baseline.py --split test --batch-size 32
```

The baseline uses pretrained `openai/whisper-small`, FP16, Arabic transcription mode and
greedy decoding (seed 42). It loads the pinned model weights from `data/models/whisper-small`
if available, or downloads the same model revision. The batch size defaults to 8 and can be
adjusted with `--batch-size` for GPU memory. A batch size of 32 was verified on the RTX 4050
Laptop GPU (6 GB VRAM).

The full test results are saved to `data/baseline/test/metrics.json` and the paired transcripts
to `data/baseline/test/predictions.csv`. These are generated files under the ignored `data/` folder.

## LoRA fine-tuning

```bash
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/train_whisper.py --smoke-test
.venv/Scripts/python scripts/train_whisper.py --batch-size 16 --gradient-accumulation 1
.venv/Scripts/python scripts/plot_training.py
```

The script loads the same Whisper Small checkpoint, trains LoRA adapters on the attention
query and value projections, and uses normalized ArzEn transcripts as labels. Training uses
three epochs, mixed precision, gradient checkpointing, and an effective batch size of 16.
The command above uses a single batch of 16 on the RTX 4050; the default uses four examples
per batch and four gradient accumulation steps for GPUs with less memory. The best checkpoint is
selected by validation loss. The test split is reserved for the final evaluation.

The trained adapter and processor are saved to `data/whisper_lora/adapter`, and the training
history and metrics are saved to `data/whisper_lora/trainer_state.json` and `train_results.json`.
Use `--resume` to continue after an interruption from the latest saved checkpoint.

The training configuration and results are documented in [docs/training_results.md](docs/training_results.md).

## Fine-tuned model evaluation

The same evaluation script loads the trained LoRA adapter when `--fine-tuned` is supplied.
This keeps the scoring, preprocessing and decoding settings consistent with the baseline.

```bash
.venv/Scripts/python scripts/whisper_baseline.py --fine-tuned --split dev --limit 32 --batch-size 32
.venv/Scripts/python scripts/whisper_baseline.py --fine-tuned --split test --batch-size 32
.venv/Scripts/python scripts/compare_models.py
```

The fine-tuned metrics and predictions are written to `data/whisper_lora/evaluation/test/`.
The comparison is written to `data/comparison/` with JSON and CSV results, matched predictions
for both models, and a comparison chart.

On the official test split, LoRA fine-tuning reduced WER from 98.71% to 46.04% and English-token
WER from 97.12% to 22.26%. The relative WER reduction was 53.36%, exceeding the proposal's 20%
target. See [docs/evaluation_results.md](docs/evaluation_results.md) for all metrics, GPU
performance measurements, and the comparison chart.

## Error analysis

```bash
.venv/Scripts/python scripts/analyze_errors.py
```

The script analyzes the saved paired test predictions using the project's existing normalization
and word alignment. It writes per-utterance errors, group-level scores, common errors by language,
representative examples, and charts to `data/error_analysis/`.

Fine-tuning improved 1,246 of the 1,470 test utterances (84.76%). Deletions decreased by 79.42%,
and English-to-Arabic aligned substitutions decreased by 86.64%. See
[docs/error_analysis.md](docs/error_analysis.md) for the complete breakdown and examples.

## Lecture captioning demo

```bash
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/prepare_demo_sample.py
.venv/Scripts/python scripts/caption_demo.py
```

Open `http://127.0.0.1:7860` to upload lecture audio or load the optional ArzEn validation sample.
The demo loads the trained LoRA adapter on Whisper Small and groups Whisper's word timestamps into
short captions. Longer recordings use Whisper's native long-form decoding. The transcript, SRT subtitles and JSON results are
saved under `data/demo_outputs/`. The evaluation tab displays the saved model comparison,
training curves and error analysis.

The demo uses CUDA when available and can also run on CPU with `--cpu`. Use `--host`, `--port`
and `--output-dir` to change the server address and output location.

The demo was verified on CUDA and CPU, including short and longer audio, 44.1 kHz stereo audio,
and WAV, MP3, FLAC and OGG uploads. See [docs/demo.md](docs/demo.md) for its configuration,
verification results and saved outputs.

## Docker submission

```bash
docker build --platform linux/amd64 -t codeswitch-captions:submission .
docker run --rm -p 127.0.0.1:7860:7860 codeswitch-captions:submission
```

The Docker image bundles the model, adapter, validation sample and saved research results. It runs
on CPU, serves the web demo on port 7860, uses `/data` for mounted audio and saves results in `/out`.
See [docs/submission.md](docs/submission.md) for the course grading restrictions, verification commands,
submission metadata and private registry instructions.

## Official split statistics (generated by the script, `data/stats.json`)

| split | hours | utterances | speakers | % English tokens | % code-switched utterances |
|---|---|---|---|---|---|
| train | 5.62 | 3344 | 14 (12 interviewees + 2 interviewers) | 15.18 | 64.56 |
| dev   | 2.90 | 1402 | 13 | 13.63 | 63.77 |
| test  | 2.87 | 1470 | 13 | 15.93 | 61.63 |

Interviewees don't overlap across splits, so no re-split is required. Train does contain the
interviewers' turns from the dev/test sessions; see `docs/transcription_conventions.md` §6.

## Rules

- **Test split is locked**: `prepare_data.py` aborts if the test content differs from
  `configs/test_split.lock.json`. Never tune on test.
- **Never translate** code-switched words; use `src/text_norm.py` for every target, hypothesis
  and score.
- **Never commit the raw corpus or `data/`** (see `.gitignore`).
- Fixed seed: 42.

## License and citation

The ArzEn Speech Corpus is licensed **CC BY-SA 4.0**. Anything we redistribute that is derived
from it (processed audio, transcripts, manifests) must carry the same license, credit the
authors and cite:

> Hamed, Injy, Ngoc Thang Vu, and Slim Abdennadher. "ArzEn: A speech corpus for code-switched
> Egyptian Arabic-English." Proceedings of the 12th Language Resources and Evaluation
> Conference (LREC), 2020.

The corpus license and notices for the Whisper model are in [docs/licenses](docs/licenses/).
The bundled audio is a resampled validation excerpt. The held-out measurements use interview speech.
No separate lecture test set or accessibility user evaluation was conducted.
