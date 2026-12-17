#!/usr/bin/env python
"""Build Hugging Face DatasetDicts (16 kHz mono) from the ArzEn Speech Corpus.

Usage (from the repo root):
    python scripts/prepare_data.py --corpus-dir D:/ArzEn_SpeechCorpus_1.0 --out-dir data
    python scripts/prepare_data.py ... --no-audio      # manifests + stats only (fast)
    python scripts/prepare_data.py ... --resplit       # also save speaker-disjoint re-split

Outputs (all under --out-dir, which is git-ignored):
    arzen_official/            DatasetDict train/dev/test (official splits, Hamed et al. 2020)
    arzen_speaker_resplit/     only if speakers overlap or --resplit is given
    manifests/<version>/<split>.tsv   id, speaker, recording, start, end, duration, text_raw, text
    stats.json                 per-split statistics for every version

The official test split is LOCKED: its content hash is stored in configs/test_split.lock.json
(committed to git). If the corpus files ever produce a different test set, the script aborts.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from fractions import Fraction

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.text_norm import ENGLISH, is_code_switched, normalize_text, tag_tokens  # noqa: E402

TARGET_SR = 16000
SPLITS = ("train", "dev", "test")
LOCK_PATH = os.path.join(REPO_ROOT, "configs", "test_split.lock.json")


# ----------------------------------------------------------------------------- IO helpers
def is_junk(name):
    base = os.path.basename(name)
    return base.startswith("._") or base == ".DS_Store"


def read_lines(path):
    with io.open(path, encoding="utf-8") as f:
        return [l.rstrip("\r\n") for l in f if l.strip()]


def log(msg=""):
    print(msg, flush=True)


# ----------------------------------------------------------------------------- corpus loading
def load_corpus(corpus_dir):
    asr = os.path.join(corpus_dir, "ASR_files")
    rec_dir = os.path.join(corpus_dir, "recordings")
    split_dir = os.path.join(corpus_dir, "splits")
    for p in (asr, rec_dir, split_dir):
        if not os.path.isdir(p):
            sys.exit("ERROR: missing folder %s (is --corpus-dir the real corpus, not the ._ stubs?)" % p)

    texts = {}
    for l in read_lines(os.path.join(asr, "text")):
        utt, _, txt = l.partition(" ")
        texts[utt] = txt.strip()
    utt2spk = dict(l.split()[:2] for l in read_lines(os.path.join(asr, "utt2spk")))
    segments = {}
    for l in read_lines(os.path.join(asr, "segments")):
        utt, rec, beg, end = l.split()[:4]
        segments[utt] = (rec, float(beg), float(end))
    wav_scp = {}
    for l in read_lines(os.path.join(asr, "wav.scp")):
        rec, path = l.split(None, 1)
        path = path.strip().replace("RECORDING_DIR", rec_dir)
        wav_scp[rec] = os.path.normpath(path)

    rec2split = {}
    for s in SPLITS:
        for rec in read_lines(os.path.join(split_dir, s)):
            rec = rec.strip()
            if rec in rec2split:
                sys.exit("ERROR: recording %s is listed in both %s and %s" % (rec, rec2split[rec], s))
            rec2split[rec] = s

    # ---- consistency report
    if set(texts) != set(segments) or set(texts) != set(utt2spk):
        sys.exit("ERROR: text / segments / utt2spk utterance IDs differ")
    used_recs = {r for r, _, _ in segments.values()}
    for rec in sorted(set(rec2split) - set(wav_scp)):
        log("  note: split entry %s has no wav.scp entry (no data) - ignored" % rec)
    for rec in sorted(set(wav_scp) - set(rec2split)):
        n = sum(1 for r, _, _ in segments.values() if r == rec)
        log("  note: wav.scp entry %s is in no split (%d utterances)" % (rec, n))
        if n:
            sys.exit("ERROR: %d utterances belong to unsplit recording %s" % (n, rec))
    for rec in sorted(used_recs - set(wav_scp)):
        sys.exit("ERROR: segments reference unknown recording %s" % rec)
    for rec in sorted(used_recs):
        if not os.path.isfile(wav_scp[rec]) or is_junk(wav_scp[rec]):
            sys.exit("ERROR: audio file missing for %s: %s" % (rec, wav_scp[rec]))

    records = []
    for utt in sorted(texts):
        rec, beg, end = segments[utt]
        spk = utt2spk[utt]
        raw = texts[utt]
        norm = normalize_text(raw)
        records.append({
            "id": utt,
            "speaker": spk,
            "role": "interviewer" if spk.startswith("I") else "interviewee",
            "kaldi_recording_id": rec,
            "recording": os.path.splitext(os.path.basename(wav_scp[rec]))[0],
            "wav_path": wav_scp[rec],
            "start": beg,
            "end": end,
            "duration": round(end - beg, 3),
            "text_raw": raw,
            "text": norm,
            "is_code_switched": is_code_switched(norm),
            "official_split": rec2split[rec],
        })
    return records


# ----------------------------------------------------------------------------- test lock
def test_fingerprint(records):
    h = hashlib.sha256()
    test = [r for r in records if r["official_split"] == "test"]
    for r in sorted(test, key=lambda r: r["id"]):
        h.update(("%s\t%s\t%s\t%.2f\t%.2f\t%s\n" % (
            r["id"], r["speaker"], r["kaldi_recording_id"], r["start"], r["end"], r["text_raw"])
        ).encode("utf-8"))
    return {
        "sha256": h.hexdigest(),
        "n_utterances": len(test),
        "speakers": sorted({r["speaker"] for r in test}),
        "recordings": sorted({r["kaldi_recording_id"] for r in test}),
    }


def check_test_lock(records):
    fp = test_fingerprint(records)
    if os.path.isfile(LOCK_PATH):
        with io.open(LOCK_PATH, encoding="utf-8") as f:
            locked = json.load(f)
        if locked["sha256"] != fp["sha256"]:
            sys.exit("ERROR: official TEST split differs from the locked version in %s.\n"
                     "The test set must not change. Check your corpus copy." % LOCK_PATH)
        log("  test split matches lock (%s..., %d utterances)" % (fp["sha256"][:12], fp["n_utterances"]))
    else:
        os.makedirs(os.path.dirname(LOCK_PATH), exist_ok=True)
        with io.open(LOCK_PATH, "w", encoding="utf-8") as f:
            json.dump(fp, f, indent=2)
        log("  created test lock %s (%s...)" % (os.path.relpath(LOCK_PATH, REPO_ROOT), fp["sha256"][:12]))


# ----------------------------------------------------------------------------- overlap + re-split
def speakers_by_split(records, key):
    out = defaultdict(set)
    for r in records:
        out[r[key]].add(r["speaker"])
    return out


def report_overlap(records, key):
    spk = speakers_by_split(records, key)
    recs = defaultdict(set)
    for r in records:
        recs[r[key]].add(r["recording"])
    spk_overlap = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        so = sorted(spk[a] & spk[b])
        ro = sorted(recs[a] & recs[b])
        spk_overlap[(a, b)] = so
        log("  %-5s/%-5s speakers shared: %-14s audio files shared: %d%s" % (
            a, b, ",".join(so) or "none", len(ro),
            "  (same sessions, different speakers)" if ro and not so else ""))
    return any(spk_overlap.values())


def make_speaker_resplit(records, seed, dev_fraction):
    """Speaker-disjoint re-split that keeps the official TEST split locked.

    - test: exactly the official test utterances (unchanged).
    - test speakers' utterances outside test are dropped (so no speaker overlap).
    - interviewers (I*) always go to train (they appear in every session).
    - remaining interviewees are shuffled with `seed`; `dev_fraction` of them go to dev.
    """
    test_spk = {r["speaker"] for r in records if r["official_split"] == "test"}
    pool = sorted({r["speaker"] for r in records
                   if r["official_split"] != "test" and r["speaker"] not in test_spk
                   and r["role"] == "interviewee"})
    rng = random.Random(seed)
    rng.shuffle(pool)
    n_dev = max(1, int(round(len(pool) * dev_fraction)))
    dev_spk = set(pool[:n_dev])
    out, dropped = [], 0
    for r in records:
        r = dict(r)
        if r["official_split"] == "test":
            r["split"] = "test"
        elif r["speaker"] in test_spk:
            dropped += 1
            continue
        else:
            r["split"] = "dev" if r["speaker"] in dev_spk else "train"
        out.append(r)
    log("  re-split: seed=%d, %d dev speakers %s, %d utterances of test speakers dropped"
        % (seed, n_dev, sorted(dev_spk), dropped))
    return out


# ----------------------------------------------------------------------------- stats
def compute_stats(records):
    stats = {}
    for s in SPLITS:
        rs = [r for r in records if r["split"] == s]
        n_tok = n_en = 0
        for r in rs:
            tags = tag_tokens(r["text"])
            n_tok += len(tags)
            n_en += sum(1 for _, l in tags if l == ENGLISH)
        stats[s] = {
            "hours": round(sum(r["duration"] for r in rs) / 3600, 3),
            "utterances": len(rs),
            "speakers": len({r["speaker"] for r in rs}),
            "interviewees": len({r["speaker"] for r in rs if r["role"] == "interviewee"}),
            "tokens": n_tok,
            "english_token_pct": round(100.0 * n_en / n_tok, 2) if n_tok else 0.0,
            "code_switched_utt_pct": round(100.0 * sum(r["is_code_switched"] for r in rs) / len(rs), 2) if rs else 0.0,
            "empty_text_utterances": sum(1 for r in rs if not r["text"]),
            "max_duration_s": max((r["duration"] for r in rs), default=0.0),
        }
    return stats


def print_stats(name, stats):
    log("\n== %s" % name)
    log("  %-6s %7s %6s %5s %6s %8s %7s %6s" % ("split", "hours", "utts", "spk", "intvw", "%EN tok", "%CS utt", "empty"))
    for s in SPLITS:
        x = stats[s]
        log("  %-6s %7.2f %6d %5d %6d %8.2f %7.2f %6d" % (
            s, x["hours"], x["utterances"], x["speakers"], x["interviewees"],
            x["english_token_pct"], x["code_switched_utt_pct"], x["empty_text_utterances"]))


# ----------------------------------------------------------------------------- manifests
MANIFEST_COLS = ["id", "speaker", "role", "recording", "kaldi_recording_id",
                 "start", "end", "duration", "text_raw", "text"]


def write_manifests(records, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for s in SPLITS:
        with io.open(os.path.join(out_dir, s + ".tsv"), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL)
            w.writerow(MANIFEST_COLS)
            for r in records:
                if r["split"] == s:
                    w.writerow([r[c] for c in MANIFEST_COLS])


# ----------------------------------------------------------------------------- audio
def load_segment(path, start, end, _info_cache={}):
    import numpy as np
    import soundfile as sf

    if path not in _info_cache:
        _info_cache[path] = sf.info(path)
    info = _info_cache[path]
    sr = info.samplerate
    i0 = max(0, int(round(start * sr)))
    i1 = min(info.frames, int(round(end * sr)))
    audio, _ = sf.read(path, start=i0, stop=i1, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)                                   # -> mono
    if sr != TARGET_SR:                                          # -> 16 kHz
        from scipy.signal import resample_poly
        frac = Fraction(TARGET_SR, sr)
        audio = resample_poly(audio, frac.numerator, frac.denominator).astype(np.float32)
    return audio


def _generate(records):
    for r in records:
        yield {
            "id": r["id"],
            "audio": {"array": load_segment(r["wav_path"], r["start"], r["end"]),
                      "sampling_rate": TARGET_SR},
            "text": r["text"],
            "text_raw": r["text_raw"],
            "speaker": r["speaker"],
            "role": r["role"],
            "recording": r["recording"],
            "kaldi_recording_id": r["kaldi_recording_id"],
            "start": r["start"],
            "end": r["end"],
            "duration": r["duration"],
            "is_code_switched": r["is_code_switched"],
        }


def build_base_dataset(records, cache_dir):
    from datasets import Audio, Dataset, Features, Value

    features = Features({
        "id": Value("string"),
        "audio": Audio(sampling_rate=TARGET_SR),
        "text": Value("string"),
        "text_raw": Value("string"),
        "speaker": Value("string"),
        "role": Value("string"),
        "recording": Value("string"),
        "kaldi_recording_id": Value("string"),
        "start": Value("float32"),
        "end": Value("float32"),
        "duration": Value("float32"),
        "is_code_switched": Value("bool"),
    })
    log("\nReading %d audio segments ..." % len(records))
    return Dataset.from_generator(_generate, features=features,
                                  gen_kwargs={"records": records}, cache_dir=cache_dir)


def save_version(base, base_index, records, out_path):
    from datasets import DatasetDict

    dd = DatasetDict({
        s: base.select([base_index[r["id"]] for r in records if r["split"] == s])
        for s in SPLITS
    })
    if os.path.isdir(out_path):
        shutil.rmtree(out_path)
    dd.save_to_disk(out_path)
    log("  saved %s  %s" % (os.path.relpath(out_path, REPO_ROOT),
                            {s: len(dd[s]) for s in SPLITS}))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-dir", default=os.path.join(REPO_ROOT, "ArzEn_SpeechCorpus_1.0"))
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "data"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resplit", action="store_true",
                    help="save a speaker-disjoint re-split even if official splits do not overlap")
    ap.add_argument("--resplit-dev-fraction", type=float, default=1 / 9,
                    help="fraction of non-test interviewees sent to dev (1/9 ~ 80:10 train:dev)")
    ap.add_argument("--no-audio", action="store_true", help="write manifests and stats only")
    args = ap.parse_args()

    log("Corpus: %s" % args.corpus_dir)
    records = load_corpus(args.corpus_dir)
    log("  %d utterances, %d speakers, %d audio files" % (
        len(records), len({r["speaker"] for r in records}), len({r["recording"] for r in records})))

    log("\nTest-split lock")
    check_test_lock(records)

    for r in records:
        r["split"] = r["official_split"]
    versions = {"arzen_official": records}

    log("\nOverlap check (official splits)")
    overlap = report_overlap(records, "split")
    if overlap or args.resplit:
        log("\nSpeaker-disjoint re-split (%s)" % ("speakers overlap" if overlap else "--resplit"))
        resplit = make_speaker_resplit(records, args.seed, args.resplit_dev_fraction)
        report_overlap(resplit, "split")
        versions["arzen_speaker_resplit"] = resplit
    else:
        log("  -> official splits are speaker-disjoint; no re-split needed (use --resplit to force)")

    all_stats = {}
    for name, recs in versions.items():
        all_stats[name] = compute_stats(recs)
        print_stats(name, all_stats[name])
        write_manifests(recs, os.path.join(args.out_dir, "manifests", name))

    os.makedirs(args.out_dir, exist_ok=True)
    with io.open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "versions": all_stats}, f, indent=2)
    log("\nWrote manifests and %s" % os.path.relpath(os.path.join(args.out_dir, "stats.json"), REPO_ROOT))

    if args.no_audio:
        return

    cache_dir = os.path.join(args.out_dir, ".hf_build_cache")
    base = build_base_dataset(records, cache_dir)
    base_index = {uid: i for i, uid in enumerate(base["id"])}
    for name, recs in versions.items():
        save_version(base, base_index, recs, os.path.join(args.out_dir, name))
    del base
    shutil.rmtree(cache_dir, ignore_errors=True)
    log("\nDone.")


if __name__ == "__main__":
    main()
