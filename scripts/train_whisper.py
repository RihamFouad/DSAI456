"""Fine-tune Whisper Small on ArzEn with LoRA."""

import argparse
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor, set_seed

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "openai/whisper-small"
MODEL_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
MODEL_DIR = ROOT / "data" / "models" / "whisper-small"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU.")

    set_seed(42)
    torch.set_num_threads(4)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    output_dir = ROOT / "data" / ("whisper_lora_smoke" if args.smoke_test else "whisper_lora")
    model_source = str(MODEL_DIR) if (MODEL_DIR / "model.safetensors").exists() else MODEL_ID
    model_options = {"revision": MODEL_REVISION, "cache_dir": str(ROOT / "data" / "model_cache")}

    processor = WhisperProcessor.from_pretrained(model_source, language="ar", task="transcribe", **model_options)
    processor.tokenizer.set_prefix_tokens(language="ar", task="transcribe")

    dataset = load_from_disk(str(ROOT / "data" / "arzen_official"))
    train = dataset["train"].filter(lambda text: text != "", input_columns=["text"])
    dev = dataset["dev"].filter(lambda text: text != "", input_columns=["text"])
    if args.smoke_test:
        train = train.select(range(32))
        dev = dev.select(range(8))

    def prepare_batch(batch):
        audio = [sample["array"] for sample in batch["audio"]]
        features = processor.feature_extractor(audio, sampling_rate=16000).input_features
        labels = processor.tokenizer(batch["text"]).input_ids
        return {"input_features": features, "labels": labels}

    # Precompute audio features once so later epochs can reuse them.
    train = train.map(prepare_batch, batched=True, batch_size=16, writer_batch_size=32,
                      remove_columns=train.column_names, keep_in_memory=args.smoke_test)
    dev = dev.map(prepare_batch, batched=True, batch_size=16, writer_batch_size=32,
                  remove_columns=dev.column_names, keep_in_memory=args.smoke_test)
    train = train.with_format("numpy")
    dev = dev.with_format("numpy")
    print(f"Training: {len(train)} utterances, validation: {len(dev)} utterances", flush=True)

    model = WhisperForConditionalGeneration.from_pretrained(
        model_source, torch_dtype=torch.float16, use_safetensors=True, low_cpu_mem_usage=True, **model_options
    )
    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = "ar"
    model.generation_config.task = "transcribe"
    decoder_start_token_id = model.config.decoder_start_token_id

    lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    def collate(samples):
        audio = [{"input_features": sample["input_features"]} for sample in samples]
        batch = processor.feature_extractor.pad(audio, return_tensors="pt")
        labels = processor.tokenizer.pad([{"input_ids": sample["labels"]} for sample in samples], return_tensors="pt")
        # Padding does not contribute to the training loss.
        labels = labels.input_ids.masked_fill(labels.attention_mask.ne(1), -100)
        if (labels[:, 0] == decoder_start_token_id).all():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        max_steps=2 if args.smoke_test else -1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=1e-4,
        warmup_ratio=0.1,
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=1 if args.smoke_test else 10,
        disable_tqdm=True,
        label_names=["labels"],
        remove_unused_columns=False,
        prediction_loss_only=True,
        report_to="none",
        seed=42,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=dev,
        data_collator=collate,
        processing_class=processor,
    )

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=args.resume or None)
    adapter_dir = output_dir / "adapter"
    model.peft_config["default"].base_model_name_or_path = MODEL_ID
    model.peft_config["default"].revision = MODEL_REVISION
    trainer.save_model(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    result.metrics["best_dev_loss"] = trainer.state.best_metric
    result.metrics["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
    result.metrics["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    trainer.log_metrics("train", result.metrics)
    trainer.save_metrics("train", result.metrics)
    trainer.save_state()
    print(f"Best LoRA adapter saved to {adapter_dir}", flush=True)


if __name__ == "__main__":
    main()
