# CodeSwitch Captions demo

The local web demo accepts an Egyptian Arabic–English lecture audio clip and produces a transcript,
timestamped captions, a TXT download and an SRT subtitle download. The evaluation tab displays the
saved baseline and fine-tuned model results, training curve and error analysis.

The tactile editorial interface uses four color tokens with locally bundled Syne headings and
Cairo for Arabic and English text. The styles are defined in `scripts/caption_demo.css`, and
the SIL Open Font Licenses are included in `scripts/fonts/`.

| Design token | Color |
|---|---|
| Paper background | `#F4F0E6` |
| Elevated surface | `#FFFDF6` |
| Ink | `#20251F` |
| Electric accent (primary actions and active states) | `#D8F34B` |

The main action uses offset shadows and spring-like hover movement. The layout stacks on narrow
screens, and animations respect the user's reduced-motion preference.

## Run locally

```powershell
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/prepare_demo_sample.py
.venv/Scripts/python scripts/caption_demo.py
```

Open [http://127.0.0.1:7860/](http://127.0.0.1:7860/). Upload a WAV, MP3, FLAC or OGG audio file,
or use the provided ArzEn validation sample. Press **Generate captions**. The model loads on the
first transcription request and stays in memory for subsequent requests.

Use **Find in captions** to live-filter the timestamped captions for an Arabic or English word.
Clear the search to restore the complete caption list. The TXT and SRT downloads contain the full
transcription.

For CPU inference, run:

```powershell
.venv/Scripts/python scripts/caption_demo.py --cpu
```

The server uses port 7860 and its health path is `/`. The `--host`, `--port` and `--output-dir`
options allow the demo to run in a container. Inference uses the saved weights on the server.

The Docker image serves the same interface and trained model on port 7860. See
[submission.md](submission.md) for grading instructions.

## Model and caption timing

- Base model — multilingual Whisper Small, revision `973afd24965f72e36ca33b3055d56a652f456b4d`.
- Adapter — the selected epoch-3 LoRA weights in `data/whisper_lora/adapter/`.
- Audio preprocessing — librosa converts uploaded audio to 16 kHz mono.
- Inference — Hugging Face's speech recognition pipeline and word timestamps, Arabic transcription
  mode with greedy decoding. The saved adapter is merged into the base model in memory for inference.
- Caption formatting — adjacent word timestamps are grouped into captions targeting at most five
  seconds, 12 words and 80 characters, with breaks for pauses.
- Device — FP16 on CUDA and FP32 on CPU. Native Whisper long-form decoding supports clips longer
  than 30 seconds.

The caption times are model estimates. The evaluation report measures the trained model on the
official utterance-level ArzEn test split. Caption timing accuracy and lecture accessibility
effectiveness require dedicated evaluation.

## Verification results

The local server returned HTTP 200, and the upload, sample-loading, transcript and SRT download
actions passed end-to-end tests. The subtitle intervals were checked for valid, chronological
timestamps within the duration of each tested clip.

| Audio test | Device | Audio duration | Inference time | Captions |
|---|---|---:|---:|---:|
| Validation WAV sample | CUDA | 9.39 s | 1.38 s | 3 |
| Longer validation audio | CUDA | 39.89 s | 10.50 s | 10 |
| 44.1 kHz stereo WAV | CUDA | 9.39 s | 1.21 s | 3 |
| MP3 | CUDA | 9.39 s | 1.34 s | 3 |
| FLAC | CUDA | 9.39 s | 1.10 s | 3 |
| OGG | CUDA | 9.39 s | 1.19 s | 3 |
| Validation WAV sample | CPU | 9.39 s | 4.03 s | 3 |

The longest caption in the longer audio test was 4.98 seconds. Inference times exclude initial model
loading. The full verification record, including the individual generated output directories, is
saved in `data/demo_outputs/verification_summary.json`.

The included audio sample is from the ArzEn Speech Corpus (Hamed et al., LREC 2020), CC BY-SA 4.0.
Its validation utterance ID is `S13-C03-R13_022249-023188`, and its reference transcription is saved
with the sample in `data/demo_samples/reference.txt`. It is a code-switched interview excerpt.

## Saved outputs

Each transcription request creates a separate folder in `data/demo_outputs/` containing:

- `transcript.txt` — the generated English and Arabic text.
- `captions.srt` — numbered, timestamped subtitles.
- `captions.json` — transcript, caption segments, audio duration, device and inference runtime.

The [evaluation results](evaluation_results.md), [training results](training_results.md) and
[error analysis](error_analysis.md) remain available as the source documentation for the demo's
evaluation tab.
