"""Smoke-test the packaged demo from inside its running Docker container."""

import json
import os
from pathlib import Path

import requests
from gradio_client import Client, handle_file
from compare_models import load_results

ROOT = Path(__file__).resolve().parents[1]
SERVER = "http://127.0.0.1:7860/"
OUTPUT = Path("/out")


def main():
    assert os.geteuid() != 0, "Container must run as a non-root user."
    response = requests.get(SERVER, timeout=10)
    response.raise_for_status()
    client = Client(SERVER, verbose=False)

    mounted_sample = Path("/data/arzen_dev_sample.wav")
    if mounted_sample.is_file():
        sample = client.predict(str(mounted_sample), api_name="/load_mounted_audio")
        if isinstance(sample, dict):
            sample = sample["path"]
    else:
        sample = ROOT / "data" / "demo_samples" / "arzen_dev_sample.wav"

    transcript, captions, txt, srt, status = client.predict(handle_file(str(sample)), api_name="/transcribe")
    assert transcript.strip() and captions["data"], "No transcript or captions generated."
    assert "CPU" in status, "Inference did not run on CPU."
    assert Path(txt).read_text(encoding="utf-8").strip() == transcript.strip()
    assert "-->" in Path(srt).read_text(encoding="utf-8")

    filtered = client.predict("algorithm", api_name="/filter_captions")
    restored = client.predict("", api_name="/filter_captions")
    assert filtered["data"] and restored["data"] == captions["data"]

    assert (OUTPUT / "results" / "comparison" / "comparison.json").is_file()
    assert (OUTPUT / "results" / "whisper_lora" / "training_curve.png").is_file()
    assert (OUTPUT / "results" / "error_analysis" / "summary.json").is_file()
    assert (OUTPUT / "results" / "licenses" / "arzen.txt").is_file()
    baseline, baseline_rows = load_results(OUTPUT / "results" / "baseline" / "test")
    fine_tuned, fine_tuned_rows = load_results(OUTPUT / "results" / "whisper_lora" / "evaluation" / "test")
    assert len(baseline_rows) == len(fine_tuned_rows) == 1470
    print(f"Recomputed test WER: {baseline['metrics']['wer']:.2f}% -> {fine_tuned['metrics']['wer']:.2f}%")
    generated = sorted(OUTPUT.glob("caption_*/captions.json"), key=lambda path: path.stat().st_mtime)
    assert generated, "No caption output was written to /out."
    result = json.loads(generated[-1].read_text(encoding="utf-8"))
    assert result["device"] == "cpu" and result["segments"]

    print("HTTP health: 200")
    print(f"User ID: {os.geteuid()}")
    print(f"CPU transcription: {status}")
    print(f"Caption segments: {len(captions['data'])}")
    print("Subtitle downloads, caption search and saved evaluation results passed.")
    print(f"Saved output: {generated[-1]}")


if __name__ == "__main__":
    main()
