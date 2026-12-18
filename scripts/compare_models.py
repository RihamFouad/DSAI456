"""Compare the saved zero-shot and fine-tuned Whisper test results."""

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import compute_metrics


def load_results(folder):
    with open(folder / "metrics.json", encoding="utf-8") as file:
        results = json.load(file)
    with open(folder / "predictions.csv", encoding="utf-8", newline="") as file:
        predictions = list(csv.DictReader(file))

    if results["split"] != "test" or len(predictions) != results["utterances"]:
        raise ValueError(f"Incomplete test results in {folder}")
    metrics = compute_metrics([row["reference"] for row in predictions], [row["prediction"] for row in predictions])
    if any(not math.isclose(value, results["metrics"][key]) for key, value in metrics.items()):
        raise ValueError(f"Saved metrics do not match predictions in {folder}")
    return results, predictions


def main():
    baseline, baseline_rows = load_results(ROOT / "data" / "baseline" / "test")
    fine_tuned, fine_tuned_rows = load_results(ROOT / "data" / "whisper_lora" / "evaluation" / "test")

    # Ensure both models used the same dataset, decoding settings and references.
    settings = ["model", "revision", "split", "utterances", "seed", "language", "task",
                "num_beams", "do_sample", "max_new_tokens", "dtype", "batch_size", "audio_seconds"]
    for key in settings:
        if baseline[key] != fine_tuned[key]:
            raise ValueError(f"Evaluation settings differ: {key}")
    if len({row["id"] for row in baseline_rows}) != len(baseline_rows):
        raise ValueError("Duplicate utterance IDs in baseline predictions")
    for before, after in zip(baseline_rows, fine_tuned_rows):
        if before["id"] != after["id"] or before["reference"] != after["reference"]:
            raise ValueError("Baseline and fine-tuned test references do not match")

    metric_labels = {
        "wer": "WER",
        "cer": "CER",
        "english_token_wer": "English-token WER",
        "arabic_token_wer": "Arabic-token WER",
        "arabic_token_accuracy": "Arabic-token accuracy",
    }
    comparison = []
    for key, label in metric_labels.items():
        before = baseline["metrics"][key]
        after = fine_tuned["metrics"][key]
        improvement = after - before if key == "arabic_token_accuracy" else before - after
        comparison.append({
            "metric": label,
            "baseline_percent": before,
            "fine_tuned_percent": after,
            "improvement_percentage_points": improvement,
            "relative_improvement_percent": 100 * improvement / before if before else None,
        })

    output_dir = ROOT / "data" / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    wer_reduction = comparison[0]["relative_improvement_percent"]
    results = {
        "utterances": baseline["utterances"],
        "checkpoint": fine_tuned["checkpoint"],
        "metrics": comparison,
        "word_errors": {key: {"baseline": baseline["metrics"][key], "fine_tuned": fine_tuned["metrics"][key]}
                        for key in ["substitutions", "deletions", "insertions"]},
        "inference_seconds": {"baseline": baseline["inference_seconds"], "fine_tuned": fine_tuned["inference_seconds"]},
        "peak_gpu_memory_gb": {"baseline": baseline["peak_gpu_memory_gb"], "fine_tuned": fine_tuned["peak_gpu_memory_gb"]},
        "wer_target_relative_reduction_percent": 20,
        "wer_target_achieved": wer_reduction >= 20,
    }

    with open(output_dir / "comparison.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    with open(output_dir / "comparison.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    with open(output_dir / "paired_predictions.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "reference", "baseline_prediction", "fine_tuned_prediction", "speaker", "duration", "is_code_switched"])
        for before, after in zip(baseline_rows, fine_tuned_rows):
            writer.writerow([before["id"], before["reference"], before["prediction"], after["prediction"],
                             before["speaker"], before["duration"], before["is_code_switched"]])

    # Compare all five metrics on a single percentage scale.
    x = np.arange(len(comparison))
    fig, ax = plt.subplots(figsize=(10, 5))
    bars_before = ax.bar(x - 0.2, [row["baseline_percent"] for row in comparison], 0.4, label="Zero-shot")
    bars_after = ax.bar(x + 0.2, [row["fine_tuned_percent"] for row in comparison], 0.4, label="Fine-tuned")
    ax.bar_label(bars_before, fmt="%.1f%%", padding=3)
    ax.bar_label(bars_after, fmt="%.1f%%", padding=3)
    ax.set_xticks(x, ["WER ↓", "CER ↓", "English-token\nWER ↓", "Arabic-token\nWER ↓", "Arabic-token\naccuracy ↑"])
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Whisper Small on the official ArzEn test split")
    ax.legend()
    ax.margins(y=0.15)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=200)
    plt.close(fig)

    print(json.dumps(results, indent=2))
    print(f"Comparison saved to {output_dir}")


if __name__ == "__main__":
    main()
