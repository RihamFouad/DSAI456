# Whisper Small LoRA fine-tuning

## Dataset and model

The model starts from the same multilingual `openai/whisper-small` checkpoint used for the
[zero-shot baseline](../README.md#zero-shot-whisper-baseline). The pinned model revision is
`973afd24965f72e36ca33b3055d56a652f456b4d`.

| Split | Utterances | Use |
|---|---:|---|
| Training | 3,340 | Fine-tuning after filtering four empty normalized transcripts |
| Validation | 1,402 | Checkpoint selection by validation loss |
| Test | 1,470 | Reserved for final model evaluation |

Training uses 16 kHz mono audio and the normalized `text` column produced by the existing data
pipeline. The Whisper processor converts audio to log-Mel features and tokenizes the transcripts
with Arabic transcription prefixes. English words remain in Latin script as in the reference.

## Zero-shot baseline reference

The pretrained model was evaluated on all 1,470 test utterances before training. It used FP16,
Arabic transcription mode, greedy decoding, batch size 32, and the project's shared normalization
and evaluation metrics.

| Metric | Zero-shot Whisper Small |
|---|---:|
| WER | 98.71% |
| CER | 71.91% |
| English-token WER | 97.12% |
| Arabic-token WER | 99.01% |
| Arabic-token accuracy | 26.03% |

Inference took 423.729 seconds (7.06 minutes), with 2.719 GB peak allocated GPU memory.
The detailed results and transcripts are in `data/baseline/test/metrics.json` and
`data/baseline/test/predictions.csv`. See [evaluation_results.md](evaluation_results.md) for the
held-out comparison with the fine-tuned model.

## Training configuration

| Setting | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM) |
| PyTorch / CUDA | 2.7.1+cu128 / 12.8 |
| Transformers / PEFT / Accelerate | 4.52.4 / 0.15.2 / 1.7.0 |
| Random seed | 42 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| LoRA target modules | `q_proj`, `v_proj` |
| Trainable parameters | 1,769,472 of 243,504,384 (0.73%) |
| Training epochs | 3 |
| Training / validation batch size | 16 / 16 |
| Gradient accumulation | 1 step |
| Effective training batch size | 16 |
| Learning rate | 0.0001 |
| Optimizer | AdamW |
| Learning rate schedule | Linear decay, 10% warmup |
| Mixed precision | FP16 |
| Gradient checkpointing | Enabled |
| Evaluation and checkpoint saves | At the end of every epoch |
| Best checkpoint | Lowest validation loss |

## Reproduce

From the project root, with the prepared dataset and CUDA environment installed:

```powershell
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/train_whisper.py --smoke-test
.venv/Scripts/python scripts/train_whisper.py --batch-size 16 --gradient-accumulation 1
.venv/Scripts/python scripts/plot_training.py
```

The smoke test runs two optimizer steps on a small portion of the training and validation
datasets. To resume an interrupted full run from its most recent saved checkpoint, use the
same training command with `--resume`.

## Full training results

The full run completed on the RTX 4050 Laptop GPU with 627 optimizer steps over all three epochs.

| Epoch | Optimizer step | Validation loss | Validation runtime (s) |
|---|---:|---:|---:|
| 1 | 209 | 0.8185 | 62.15 |
| 2 | 418 | 0.7567 | 55.40 |
| 3 | 627 | **0.7404** | 56.04 |

| Result | Value |
|---|---|
| Best checkpoint | `checkpoint-627` (epoch 3) |
| Mean training loss | 0.6648 |
| Last logged training loss (step 620) | 0.4561 |
| Best validation loss | 0.7404 |
| Training runtime, including validation and checkpoint saves | 27 minutes 8 seconds |
| Peak allocated GPU memory | 3.071 GB |
| Saved LoRA adapter weights | 7.10 MB |

The final adapter weights were verified to match the selected checkpoint exactly. Validation
loss decreased across all three epochs. The selected adapter achieved 46.04% WER and 22.26%
English-token WER on the locked test split. See [evaluation_results.md](evaluation_results.md)
for the full test results and comparison.

![Training and validation loss](../data/whisper_lora/training_curve.png)

## Saved training outputs

All generated outputs are stored in `data/whisper_lora/`.

- `adapter/adapter_model.safetensors` and `adapter/adapter_config.json` contain the selected LoRA weights and configuration.
- `adapter/` also contains the Whisper processor and training arguments.
- `checkpoint-*` contain Trainer checkpoints. Up to two checkpoints are retained, including the best checkpoint.
- `trainer_state.json` records training loss, validation loss, learning rate, optimizer step and best-checkpoint selection.
- `train_results.json` records training runtime, training loss, the best validation loss and peak allocated GPU memory.
- `training_curve.png` plots training and validation loss using the recorded Trainer history.

Load the original pinned Whisper Small model together with the saved adapter for inference.
