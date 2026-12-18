"""Save a short code-switched validation audio clip for the local demo."""

from pathlib import Path

import soundfile as sf
from datasets import load_from_disk

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ID = "S13-C03-R13_022249-023188"
output_dir = ROOT / "data" / "demo_samples"
output_dir.mkdir(parents=True, exist_ok=True)

dev = load_from_disk(str(ROOT / "data" / "arzen_official"))["dev"]
sample = dev[dev["id"].index(SAMPLE_ID)]
sf.write(output_dir / "arzen_dev_sample.wav", sample["audio"]["array"], sample["audio"]["sampling_rate"])
(output_dir / "reference.txt").write_text(
    f"ArzEn Speech Corpus (Hamed et al., LREC 2020), CC BY-SA 4.0\n{SAMPLE_ID}\n{sample['text_raw']}\n",
    encoding="utf-8",
)
print(f"Saved ArzEn validation sample to {output_dir}")
