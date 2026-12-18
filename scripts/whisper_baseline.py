"""Evaluate pretrained or LoRA fine-tuned Whisper Small on ArzEn using a GPU."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import WhisperForConditionalGeneration, WhisperProcessor, __version__ as transformers_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import compute_metrics

MODEL_ID = "openai/whisper-small"
MODEL_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
MODEL_DIR = ROOT / "data" / "models" / "whisper-small"
ADAPTER_DIR = ROOT / "data" / "whisper_lora" / "adapter"
SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Use a small subset for debugging")
    parser.add_argument("--fine-tuned", action="store_true", help="Load the trained LoRA adapter")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install the CUDA version of PyTorch.")

    torch.manual_seed(SEED)
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu}", flush=True)

    dataset = load_from_disk(str(ROOT / "data" / "arzen_official"))[args.split]
    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))

    # Use locally downloaded weights if available, otherwise download the pinned model.
    model_source = str(MODEL_DIR) if (MODEL_DIR / "model.safetensors").exists() else MODEL_ID
    model_options = {"revision": MODEL_REVISION, "cache_dir": str(ROOT / "data" / "model_cache")}
    processor = WhisperProcessor.from_pretrained(model_source, **model_options)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_source, torch_dtype=torch.float16, use_safetensors=True, **model_options
    ).to("cuda")
    model.eval()
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    if args.fine_tuned:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(ADAPTER_DIR), local_files_only=True)
        model.eval()
        print(f"Loaded LoRA adapter: {ADAPTER_DIR}", flush=True)

    output_name = args.split
    if args.limit is not None:
        output_name = f"{args.split}_sample_{len(dataset)}"
    model_output_dir = ROOT / "data" / ("whisper_lora/evaluation" if args.fine_tuned else "baseline")
    output_dir = model_output_dir / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    references = []
    hypotheses = []
    duration = 0
    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()
    print(f"Transcribing {len(dataset)} {args.split} utterances...", flush=True)

    with open(output_dir / "predictions.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "reference", "prediction", "speaker", "duration", "is_code_switched"])

        for start in range(0, len(dataset), args.batch_size):
            end = min(start + args.batch_size, len(dataset))
            batch = dataset[start:end]
            audio = [sample["array"] for sample in batch["audio"]]
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)

            with torch.inference_mode():
                tokens = model.generate(
                    inputs.input_features.to(device="cuda", dtype=torch.float16),
                    attention_mask=inputs.attention_mask.to("cuda"),
                    language="ar",
                    task="transcribe",
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=256,
                    return_timestamps=False,
                )

            predictions = processor.batch_decode(tokens, skip_special_tokens=True)
            references.extend(batch["text_raw"])
            hypotheses.extend(predictions)
            duration += sum(batch["duration"])

            for index, prediction in enumerate(predictions):
                writer.writerow([
                    batch["id"][index], batch["text_raw"][index], prediction,
                    batch["speaker"][index], batch["duration"][index], batch["is_code_switched"][index],
                ])
            file.flush()

            if start == 0 or end == len(dataset) or (start // args.batch_size + 1) % 10 == 0:
                elapsed = time.perf_counter() - start_time
                print(f"  {end}/{len(dataset)} utterances ({elapsed:.1f}s)", flush=True)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    metrics = compute_metrics(references, hypotheses)
    results = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "split": args.split,
        "utterances": len(references),
        "seed": SEED,
        "language": "ar",
        "task": "transcribe",
        "num_beams": 1,
        "do_sample": False,
        "max_new_tokens": 256,
        "dtype": "float16",
        "gpu": gpu,
        "torch_version": torch.__version__,
        "transformers_version": transformers_version,
        "cuda_version": torch.version.cuda,
        "batch_size": args.batch_size,
        "audio_seconds": round(duration, 3),
        "inference_seconds": round(elapsed, 3),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "metrics": metrics,
    }
    if args.fine_tuned:
        results["adapter"] = ADAPTER_DIR.relative_to(ROOT).as_posix()
        with open(ADAPTER_DIR.parent / "trainer_state.json", encoding="utf-8") as file:
            state = json.load(file)
        results["checkpoint"] = Path(state["best_model_checkpoint"].replace("\\", "/")).name

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)
    print(f"Results saved to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
