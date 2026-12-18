"""Browser demo for Egyptian Arabic-English lecture captions."""

import argparse
import json
import os
import shutil
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("GRADIO_TEMP_DIR", str(ROOT / "data" / "demo_cache"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import librosa
import pandas as pd
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

MODEL_DIR = ROOT / "data" / "models" / "whisper-small"
ADAPTER_DIR = ROOT / "data" / "whisper_lora" / "adapter"
SAMPLE_CLIP = ROOT / "data" / "demo_samples" / "arzen_dev_sample.wav"
DEMO_CSS = Path(__file__).with_name("caption_demo.css")
CAIRO_FONT = ROOT / "scripts" / "fonts" / "Cairo.ttf"
SYNE_FONT = ROOT / "scripts" / "fonts" / "Syne.ttf"


@lru_cache(maxsize=1)
def load_recognizer(device):
    """Load the trained model once and use Whisper's built-in timestamp decoding."""
    dtype = torch.float16 if device == "cuda" else torch.float32
    torch.set_num_threads(4)
    torch.manual_seed(42)
    processor = WhisperProcessor.from_pretrained(ADAPTER_DIR, local_files_only=True)
    base = WhisperForConditionalGeneration.from_pretrained(
        MODEL_DIR, torch_dtype=dtype, local_files_only=True, low_cpu_mem_usage=True,
        attn_implementation="eager"
    )
    model = PeftModel.from_pretrained(base, ADAPTER_DIR, local_files_only=True).merge_and_unload()
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.eval()

    return pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device=0 if device == "cuda" else -1,
        torch_dtype=dtype,
    )


def srt_time(seconds):
    milliseconds = round(seconds * 1000)
    hours, remaining = divmod(milliseconds, 3600000)
    minutes, remaining = divmod(remaining, 60000)
    seconds, milliseconds = divmod(remaining, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def caption_segments(result, duration):
    """Group Whisper word timestamps into short, readable subtitles."""
    segments = []
    previous_end = 0.0
    for chunk in result.get("chunks", []):
        text = chunk["text"].strip()
        if not text:
            continue

        start, end = chunk["timestamp"]
        start = min(duration, max(previous_end, start if start is not None else previous_end))
        end = max(start, min(duration, end if end is not None else duration))

        if segments:
            previous = segments[-1]
            combined = previous["text"] + " " + text
            if (end - previous["start"] <= 5 and start - previous["end"] <= 1.5
                    and len(combined.split()) <= 12 and len(combined) <= 80):
                previous["text"] = combined
                previous["end"] = end
                previous_end = end
                continue

        if end > start:
            segments.append({"start": start, "end": end, "text": text})
            previous_end = end
        elif segments:
            segments[-1]["text"] += " " + text
        else:
            segments.append({"start": 0.0, "end": duration, "text": text})
            previous_end = duration

    if not segments and result["text"].strip():
        segments.append({"start": 0.0, "end": duration, "text": result["text"].strip()})
    return segments


def transcribe_audio(audio_path, device, output_dir):
    if not audio_path:
        raise gr.Error("Upload an audio clip first.")
    try:
        audio, sample_rate = librosa.load(audio_path, sr=16000, mono=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise gr.Error("Could not read the audio. Try a WAV, MP3, FLAC or OGG file.") from error
    if audio.size == 0:
        raise gr.Error("The audio file is empty.")

    duration = len(audio) / sample_rate
    recognizer = load_recognizer(device)
    start_time = time.perf_counter()
    result = recognizer(
        audio,
        return_timestamps="word",
        generate_kwargs={"language": "ar", "task": "transcribe", "do_sample": False, "num_beams": 1},
    )
    transcript = result["text"].strip()
    segments = caption_segments(result, duration)
    elapsed = time.perf_counter() - start_time

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="caption_", dir=output_dir))
    txt_path = folder / "transcript.txt"
    srt_path = folder / "captions.srt"
    txt_path.write_text(transcript + "\n", encoding="utf-8")
    with open(srt_path, "w", encoding="utf-8") as file:
        for index, segment in enumerate(segments, 1):
            file.write(f"{index}\n{srt_time(segment['start'])} --> {srt_time(segment['end'])}\n{segment['text']}\n\n")
    with open(folder / "captions.json", "w", encoding="utf-8") as file:
        json.dump({"source_filename": Path(audio_path).name, "audio_seconds": duration,
                   "inference_seconds": elapsed, "device": device,
                   "transcript": transcript, "segments": segments}, file, ensure_ascii=False, indent=2)

    table = [[srt_time(segment["start"]), srt_time(segment["end"]), segment["text"]] for segment in segments]
    status = f"{duration:.1f} seconds of audio · {elapsed:.1f} seconds inference · {device.upper()}"
    return transcript, table, str(txt_path), str(srt_path), status


def filter_captions(query, rows):
    phrase = (query or "").strip().casefold()
    return [row for row in (rows or []) if phrase in row[2].casefold()]


def mounted_audio_files(input_dir):
    if input_dir is None or not input_dir.is_dir():
        return []
    extensions = {".wav", ".mp3", ".flac", ".ogg"}
    return [(path.relative_to(input_dir).as_posix(), str(path)) for path in sorted(input_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in extensions and path.resolve().is_relative_to(input_dir)]


def copy_saved_results(output_dir):
    """Make the measured research results available in the grader's output directory."""
    files = [
        "baseline/test/metrics.json", "baseline/test/predictions.csv",
        "whisper_lora/evaluation/test/metrics.json", "whisper_lora/evaluation/test/predictions.csv",
        "whisper_lora/train_results.json", "whisper_lora/trainer_state.json", "whisper_lora/training_curve.png",
        "comparison/comparison.json", "comparison/comparison.csv", "comparison/comparison.png", "comparison/paired_predictions.csv",
        "error_analysis/summary.json", "error_analysis/group_metrics.csv", "error_analysis/examples.csv",
        "error_analysis/common_errors.csv", "error_analysis/language_errors.csv", "error_analysis/utterance_errors.csv",
        "error_analysis/group_wer.png", "error_analysis/word_error_types.png",
    ]
    for relative in files:
        source = ROOT / "data" / relative
        if source.is_file():
            destination = output_dir / "results" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    license_dir = output_dir / "results" / "licenses"
    shutil.copytree(ROOT / "docs" / "licenses", license_dir, dirs_exist_ok=True)


def build_demo(device, output_dir, input_dir=None):
    mounted_files = mounted_audio_files(input_dir)
    theme = gr.themes.Base(primary_hue="lime", secondary_hue="lime", neutral_hue="stone",
                           radius_size="sm", font=("Cairo", "Tahoma", "sans-serif"))
    cairo_url = "/gradio_api/file=" + quote(CAIRO_FONT.as_posix(), safe="/:")
    syne_url = "/gradio_api/file=" + quote(SYNE_FONT.as_posix(), safe="/:")
    css = DEMO_CSS.read_text(encoding="utf-8").replace("__CAIRO_FONT_URL__", cairo_url)
    css = css.replace("__SYNE_FONT_URL__", syne_url)
    with gr.Blocks(title="CodeSwitch Captions", theme=theme, css=css) as demo:
        gr.HTML(
            "<header class='hero-layout'>"
            "<h1>CodeSwitch<br>Captions<span>.</span></h1>"
            "<p>Turn Egyptian Arabic–English lecture audio into searchable transcripts and timestamped subtitles.</p>"
            "</header>",
            elem_id="caption-hero",
        )

        with gr.Tab("Transcribe"):
            all_captions = gr.State([])
            with gr.Row(elem_id="workspace-row"):
                with gr.Column(scale=1, elem_id="upload-panel"):
                    audio = gr.Audio(sources=["upload"], type="filepath", label="Lecture audio (WAV, MP3, FLAC, OGG)")
                    if SAMPLE_CLIP.exists():
                        sample = gr.Button("Load ArzEn validation sample", elem_id="load-sample")
                        sample.click(lambda: str(SAMPLE_CLIP), outputs=audio)
                    if mounted_files:
                        mounted = gr.Dropdown(choices=mounted_files, label="Audio in mounted dataset")
                        load_mounted = gr.Button("Load selected audio")
                        load_mounted.click(lambda path: path, inputs=mounted, outputs=audio, api_name="load_mounted_audio")
                    run = gr.Button("Generate captions", variant="primary", elem_id="generate-captions")
                    status = gr.Textbox(label="Status", interactive=False, elem_id="status-box")
                with gr.Column(scale=2, elem_id="transcript-panel"):
                    transcript = gr.Textbox(label="Transcript", lines=9, interactive=False, rtl=True, elem_id="transcript-box")
                    with gr.Row():
                        txt_file = gr.File(label="Download transcript (.txt)", elem_id="txt-download")
                        srt_file = gr.File(label="Download subtitles (.srt)", elem_id="srt-download")

            search = gr.Textbox(label="Find in captions", placeholder="Search Arabic or English words…",
                                elem_id="caption-search")
            captions = gr.Dataframe(headers=["Start", "End", "Caption"], datatype=["str", "str", "str"],
                                    label="Timestamped captions", interactive=False, wrap=True, elem_id="captions-table")

            def generate(path):
                result = transcribe_audio(path, device, output_dir)
                return (*result, result[1])

            run.click(generate, inputs=audio, outputs=[transcript, captions, txt_file, srt_file, status, all_captions],
                      api_name="transcribe").then(lambda: "", outputs=search, api_name=False)
            search.input(filter_captions, inputs=[search, all_captions], outputs=captions,
                         api_name="filter_captions", show_progress="hidden")

        with gr.Tab("Evaluation results"):
            comparison = ROOT / "data" / "comparison" / "comparison.csv"
            if comparison.exists():
                gr.Markdown("Results from the official ArzEn test split (1,470 utterances).")
                scores = pd.read_csv(comparison).round(2)
                scores = scores[["metric", "baseline_percent", "fine_tuned_percent", "improvement_percentage_points"]]
                scores.columns = ["Metric", "Zero-shot (%)", "Fine-tuned (%)", "Improvement (pp)"]
                gr.Dataframe(value=scores, interactive=False, label="Model comparison", elem_id="comparison-table")
            for path, label in [
                (ROOT / "data" / "comparison" / "comparison.png", "Baseline vs. fine-tuned"),
                (ROOT / "data" / "whisper_lora" / "training_curve.png", "Training and validation loss"),
                (ROOT / "data" / "error_analysis" / "word_error_types.png", "Error analysis"),
            ]:
                if path.exists():
                    gr.Image(value=str(path), label=label, interactive=False, elem_classes=["result-card"])
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--cpu", action="store_true", help="Use CPU even if a GPU is available")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "demo_outputs")
    parser.add_argument("--input-dir", type=Path, default=None, help="Optional mounted audio dataset")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    input_dir = args.input_dir.resolve() if args.input_dir is not None else None
    copy_saved_results(output_dir)
    demo = build_demo(device, output_dir, input_dir)
    allowed_paths = [str(output_dir), str(SAMPLE_CLIP.parent), str(CAIRO_FONT.parent)]
    if input_dir is not None and input_dir.is_dir():
        allowed_paths.append(str(input_dir))
    demo.launch(server_name=args.host, server_port=args.port, share=False,
                allowed_paths=allowed_paths)


if __name__ == "__main__":
    main()
