# Data and model attribution

## ArzEn Speech Corpus

Hamed, Injy, Ngoc Thang Vu, and Slim Abdennadher (2020). *ArzEn: A Speech Corpus for
Code-Switched Egyptian Arabic-English*. LREC 2020. https://aclanthology.org/2020.lrec-1.523/

The original ArzEn release v1.0 includes [arzen.txt](arzen.txt), which states CC BY-SA 4.0.
The dataset source is http://arzen.camel-lab.com/. The license text is available at
https://creativecommons.org/licenses/by-sa/4.0/legalcode.

The packaged sample is validation utterance `S13-C03-R13_022249-023188`, extracted and
resampled to 16 kHz mono. Saved reference transcripts, aligned prediction files and
corpus-derived examples and analyses are distributed under CC BY-SA 4.0 with the original
corpus attribution. No raw recording corpus or consented lecture recordings are included.

## Whisper Small

The base model is `openai/whisper-small`, revision `973afd24965f72e36ca33b3055d56a652f456b4d`.
The [pinned Hugging Face model repository](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d)
identifies Apache 2.0 as its license. See [apache-2.0.txt](apache-2.0.txt).
The [original OpenAI Whisper project](https://github.com/openai/whisper) releases its code and
model weights under MIT. See [whisper-mit.txt](whisper-mit.txt).

The project trains a separate LoRA adapter on the ArzEn training split. It is provided for the
private course submission alongside the original base-model weights and the research results.

## Fonts

Cairo and Syne are bundled with their SIL Open Font License texts in `scripts/fonts/`.
