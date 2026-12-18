"""Analyze word errors in the saved ArzEn test predictions."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import compute_metrics, percentage, word_alignment
from src.text_norm import ARABIC, ENGLISH, normalize_text, tag_tokens

MODELS = {"baseline": "baseline_prediction", "fine_tuned": "fine_tuned_prediction"}
OPERATIONS = ["substitutions", "deletions", "insertions"]


def aligned_errors(reference, hypothesis):
    """Return each word error and its reference and hypothesis token tags."""
    ref_words = [word for word, _ in reference]
    hyp_words = [word for word, _ in hypothesis]
    errors = []

    for i, j in word_alignment(ref_words, hyp_words):
        if i is None:
            errors.append(("insertions", ("", ""), hypothesis[j]))
        elif j is None:
            errors.append(("deletions", reference[i], ("", "")))
        elif ref_words[i] != hyp_words[j]:
            errors.append(("substitutions", reference[i], hypothesis[j]))
    return errors


def group_metrics(data):
    results = []
    groups = {"code_switching": "speech_group", "duration": "duration_group", "speaker": "speaker"}
    metrics_to_save = ["wer", "cer", "english_token_wer", "arabic_token_wer", "arabic_token_accuracy"]

    for name, column in groups.items():
        if data[column].isna().any():
            raise ValueError(f"Missing values in utterance group: {column}")
        for group_name, group in data.groupby(column, observed=True):
            result = {"group_type": name, "group": str(group_name), "utterances": len(group),
                      "reference_words": int(group["reference_words"].sum())}
            for model, prediction in MODELS.items():
                scores = compute_metrics(group["reference"].tolist(), group[prediction].tolist())
                for metric in metrics_to_save:
                    result[f"{model}_{metric}"] = scores[metric]
            result["wer_reduction_pp"] = result["baseline_wer"] - result["fine_tuned_wer"]
            results.append(result)
    return pd.DataFrame(results)


def plot_group_wer(groups, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, group_type, title in zip(axes, ["code_switching", "duration"], ["By speech type", "By clip duration"]):
        rows = groups[groups["group_type"] == group_type]
        x = np.arange(len(rows))
        before = ax.bar(x - 0.18, rows["baseline_wer"], 0.36, label="Zero-shot")
        after = ax.bar(x + 0.18, rows["fine_tuned_wer"], 0.36, label="Fine-tuned")
        ax.bar_label(before, fmt="%.1f", padding=3)
        ax.bar_label(after, fmt="%.1f", padding=3)
        ax.set_xticks(x, rows["group"])
        ax.set_title(title)
        ax.margins(y=0.15)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("WER (%)")
    axes[1].legend(loc="upper right")
    fig.suptitle("Word error rate by utterance group")
    fig.tight_layout()
    fig.savefig(output_dir / "group_wer.png", dpi=200)
    plt.close(fig)


def plot_word_errors(totals, output_dir):
    x = np.arange(len(OPERATIONS))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    before = ax.bar(x - 0.18, [totals["baseline"][op] for op in OPERATIONS], 0.36, label="Zero-shot")
    after = ax.bar(x + 0.18, [totals["fine_tuned"][op] for op in OPERATIONS], 0.36, label="Fine-tuned")
    ax.bar_label(before, padding=3)
    ax.bar_label(after, padding=3)
    ax.set_xticks(x, [op.capitalize() for op in OPERATIONS])
    ax.set_ylabel("Number of word errors")
    ax.set_title("Word error types on the ArzEn test split")
    ax.margins(y=0.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_dir / "word_error_types.png", dpi=200)
    plt.close(fig)


def main():
    comparison_dir = ROOT / "data" / "comparison"
    data = pd.read_csv(comparison_dir / "paired_predictions.csv", keep_default_na=False)
    with open(comparison_dir / "comparison.json", encoding="utf-8") as file:
        comparison = json.load(file)
    if len(data) != comparison["utterances"] or data["id"].duplicated().any():
        raise ValueError("The paired test predictions are incomplete or contain duplicate IDs.")

    language_counts = {model: Counter() for model in MODELS}
    common_errors = {model: defaultdict(Counter) for model in MODELS}
    cross_language = {model: Counter() for model in MODELS}
    utterances = []

    for row in data.to_dict("records"):
        reference = tag_tokens(normalize_text(row["reference"], remove_fillers=True))
        row["reference_words"] = len(reference)

        for model, prediction in MODELS.items():
            hypothesis = tag_tokens(normalize_text(row[prediction], remove_fillers=True))
            errors = aligned_errors(reference, hypothesis)
            counts = Counter(op for op, _, _ in errors)
            row[f"{model}_words"] = len(hypothesis)
            row[f"{model}_word_errors"] = len(errors)
            row[f"{model}_wer"] = percentage(len(errors), len(reference))
            for op in OPERATIONS:
                row[f"{model}_{op}"] = counts[op]

            for op, (ref_word, ref_lang), (hyp_word, hyp_lang) in errors:
                language = ref_lang or hyp_lang
                language_counts[model][language, op] += 1
                common_errors[model][language, op][ref_word, hyp_word] += 1
                if op == "substitutions" and ref_lang != hyp_lang:
                    cross_language[model][ref_lang, hyp_lang] += 1

        row["word_error_reduction"] = row["baseline_word_errors"] - row["fine_tuned_word_errors"]
        utterances.append(row)

    data = pd.DataFrame(utterances)
    data["speech_group"] = data["is_code_switched"].map({True: "Code-switched", False: "Non-code-switched"})
    data["duration_group"] = pd.cut(data["duration"], [0, 5, 10, float("inf")], right=False,
                                    labels=["Under 5 s", "5 to <10 s", "10 s or more"])
    groups = group_metrics(data)

    totals = {model: {op: int(data[f"{model}_{op}"].sum()) for op in OPERATIONS} for model in MODELS}
    for op in OPERATIONS:
        for model in MODELS:
            if totals[model][op] != comparison["word_errors"][op][model]:
                raise ValueError(f"Error counts do not match the evaluated results: {model}, {op}")

    output_dir = ROOT / "data" / "error_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_dir / "utterance_errors.csv", index=False, encoding="utf-8")
    groups.to_csv(output_dir / "group_metrics.csv", index=False, encoding="utf-8")

    language_rows = []
    common_rows = []
    for model in MODELS:
        for language in [ARABIC, ENGLISH]:
            language_rows.append({"model": model, "language": language,
                                  **{op: language_counts[model][language, op] for op in OPERATIONS}})
            for op in OPERATIONS:
                for (ref_word, hyp_word), count in common_errors[model][language, op].most_common(10):
                    common_rows.append({"model": model, "language": language, "operation": op,
                                        "reference_word": ref_word, "predicted_word": hyp_word, "count": count})
    pd.DataFrame(language_rows).to_csv(output_dir / "language_errors.csv", index=False, encoding="utf-8")
    pd.DataFrame(common_rows).to_csv(output_dir / "common_errors.csv", index=False, encoding="utf-8")

    # Pick readable examples from clips with at least five reference words.
    candidates = data[data["reference_words"].between(5, 18) & (data["baseline_words"] <= 30) & (data["fine_tuned_words"] <= 30)]
    examples = pd.concat([
        candidates[candidates["word_error_reduction"] > 0].nlargest(5, "word_error_reduction").assign(example_type="Most improved"),
        candidates[candidates["word_error_reduction"] < 0].nsmallest(5, "word_error_reduction").assign(example_type="Most worsened"),
        candidates.nlargest(5, "fine_tuned_wer").assign(example_type="High fine-tuned WER"),
    ])
    examples[["example_type", "id", "reference", "baseline_prediction", "fine_tuned_prediction",
              "baseline_wer", "fine_tuned_wer"]].to_csv(output_dir / "examples.csv", index=False, encoding="utf-8")

    summary = {
        "utterances": len(data),
        "reference_words": int(data["reference_words"].sum()),
        "improved_utterances": int((data["word_error_reduction"] > 0).sum()),
        "unchanged_utterances": int((data["word_error_reduction"] == 0).sum()),
        "worsened_utterances": int((data["word_error_reduction"] < 0).sum()),
        "exact_matches": {model: int((data[f"{model}_word_errors"] == 0).sum()) for model in MODELS},
        "wer_over_100": {model: int((data[f"{model}_wer"] > 100).sum()) for model in MODELS},
        "word_errors": totals,
        "cross_language_substitutions": {
            model: {"english_to_arabic": cross_language[model][ENGLISH, ARABIC],
                    "arabic_to_english": cross_language[model][ARABIC, ENGLISH]} for model in MODELS
        },
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    plot_group_wer(groups, output_dir)
    plot_word_errors(totals, output_dir)
    print(json.dumps(summary, indent=2))
    print(f"Error analysis saved to {output_dir}")


if __name__ == "__main__":
    main()
