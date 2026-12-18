"""Save the Whisper LoRA training and validation loss curves."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
output_dir = ROOT / "data" / "whisper_lora"
with open(output_dir / "trainer_state.json", encoding="utf-8") as file:
    history = json.load(file)["log_history"]

train = [entry for entry in history if "loss" in entry]
validation = [entry for entry in history if "eval_loss" in entry]

plt.figure(figsize=(8, 5))
plt.plot([entry["step"] for entry in train], [entry["loss"] for entry in train], label="Training loss")
plt.plot([entry["step"] for entry in validation], [entry["eval_loss"] for entry in validation], "o-", label="Validation loss")
plt.xlabel("Optimizer step")
plt.ylabel("Loss")
plt.title("Whisper Small LoRA fine-tuning")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(output_dir / "training_curve.png", dpi=200)
plt.close()
print(f"Saved {output_dir / 'training_curve.png'}")
