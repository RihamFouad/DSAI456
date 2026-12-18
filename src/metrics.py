"""Evaluation metrics for Egyptian Arabic-English speech recognition."""

from src.text_norm import ARABIC, ENGLISH, normalize_text, tag_tokens


def edit_matrix(reference, hypothesis):
    """Levenshtein distance matrix for words or characters."""
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    matrix = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        matrix[i][0] = i
    for j in range(cols):
        matrix[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = int(reference[i - 1] != hypothesis[j - 1])
            matrix[i][j] = min(
                matrix[i - 1][j] + 1,         # deletion
                matrix[i][j - 1] + 1,         # insertion
                matrix[i - 1][j - 1] + cost,  # match or substitution
            )
    return matrix


def word_alignment(reference, hypothesis):
    """Return aligned word indices, using None for a missing word."""
    matrix = edit_matrix(reference, hypothesis)
    i, j = len(reference), len(hypothesis)
    alignment = []

    while i > 0 or j > 0:
        # Prefer a match or substitution when multiple alignments have the same cost.
        if i > 0 and j > 0:
            cost = int(reference[i - 1] != hypothesis[j - 1])
            if matrix[i][j] == matrix[i - 1][j - 1] + cost:
                alignment.append((i - 1, j - 1))
                i -= 1
                j -= 1
                continue

        if i > 0 and matrix[i][j] == matrix[i - 1][j] + 1:
            alignment.append((i - 1, None))
            i -= 1
        else:
            alignment.append((None, j - 1))
            j -= 1

    return alignment[::-1]


def percentage(errors, total):
    if total == 0:
        return None
    return 100 * errors / total


def compute_metrics(references, hypotheses):
    """Score paired utterances and return corpus-level percentages.

    WER and CER use the total errors divided by the total reference words or
    characters (including normalized spaces). For language-specific WER,
    substitutions and deletions count toward the reference word's language,
    while insertions count toward the inserted word's language.
    Arabic-token accuracy is the percentage of reference Arabic words matched.
    A metric is None when it has no reference words or characters to score.
    """
    if isinstance(references, str) or isinstance(hypotheses, str):
        raise ValueError("Pass a list of utterances for each argument.")
    if len(references) != len(hypotheses):
        raise ValueError("References and hypotheses must have the same length.")

    word_counts = {ARABIC: 0, ENGLISH: 0}
    word_errors = {ARABIC: 0, ENGLISH: 0}
    arabic_correct = 0
    char_count = char_errors = 0
    substitutions = deletions = insertions = 0

    for reference, hypothesis in zip(references, hypotheses):
        ref = normalize_text(reference, remove_fillers=True)
        hyp = normalize_text(hypothesis, remove_fillers=True)

        ref_tags = tag_tokens(ref)
        hyp_tags = tag_tokens(hyp)
        ref_words = [word for word, language in ref_tags]
        hyp_words = [word for word, language in hyp_tags]

        for word, language in ref_tags:
            word_counts[language] += 1

        for ref_index, hyp_index in word_alignment(ref_words, hyp_words):
            if ref_index is None:
                insertions += 1
                word_errors[hyp_tags[hyp_index][1]] += 1
            else:
                language = ref_tags[ref_index][1]
                if hyp_index is None:
                    deletions += 1
                    word_errors[language] += 1
                elif ref_words[ref_index] != hyp_words[hyp_index]:
                    substitutions += 1
                    word_errors[language] += 1
                elif language == ARABIC:
                    arabic_correct += 1

        char_count += len(ref)
        char_errors += edit_matrix(ref, hyp)[-1][-1]

    return {
        "wer": percentage(substitutions + deletions + insertions, sum(word_counts.values())),
        "cer": percentage(char_errors, char_count),
        "english_token_wer": percentage(word_errors[ENGLISH], word_counts[ENGLISH]),
        "arabic_token_wer": percentage(word_errors[ARABIC], word_counts[ARABIC]),
        "arabic_token_accuracy": percentage(arabic_correct, word_counts[ARABIC]),
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
    }
