---
language: vi
tags:
- automatic-speech-recognition
- gipformer
---

# Gipformer 1.5 fine-tuned for ZCA LifeMate

Private model for local Vietnamese ASR. Fine-tuned from
[`g-group-ai-lab/gipformer1.5-68M-rnnt`](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt)
using only the LifeMate train split. The 1,545 supplied train examples were
split deterministically into 1,399 train and 146 validation examples (seed
2026). Public and private test sets were not used for training or selection.

The Gipformer encoder was frozen. The decoder, joiner, and two projection
modules were trained for two epochs. The epoch 2 checkpoint had the lowest
validation WER. Greedy decoding was used for evaluation; WER and CER below are
the means of per-example error rates, with uppercase and punctuation-free
normalization.

| Model | Validation WER | Validation CER |
| --- | ---: | ---: |
| Base | 16.62% | 12.07% |
| Fine-tuned, epoch 1 | 14.46% | 10.83% |
| Fine-tuned, epoch 2 | 14.00% | 10.67% |

Training run: [Kaggle version 1](https://www.kaggle.com/code/phuoctien/fineturning-zca?scriptVersionId=367211132).

## Local inference

Download this private repository with your Hugging Face account. It contains
`best.pt`, `bpe.model`, `tokens.txt`, and `infer.py`, plus exported ONNX
encoder, decoder, and joiner files in fp32 and int8. For the existing ZCA
application, place the downloaded directory at
`artifacts/gipformer-zca-lifemate` under the project root. The project
uses that directory by default; its `GipformerASR` loader uses the int8
ONNX files. The ONNX files
were exported with icefall's non-streaming Zipformer exporter and loaded
successfully with sherpa-onnx on CPU. On the same 146 validation examples,
with the same text normalization as above, the original int8 ONNX model had
17.00% WER and 12.01% CER, the fine-tuned int8 ONNX model had 15.67% WER and
12.01% CER, and the fine-tuned fp32 ONNX model had 14.38% WER and 10.94% CER.
Use `quantize="fp32"` with `GipformerASR` when accuracy matters more than
model size and CPU speed.

For standalone PyTorch inference, install PyTorch, torchaudio, sentencepiece,
and a k2 wheel compatible with your PyTorch and CUDA or CPU environment.
Clone [icefall](https://github.com/k2-fsa/icefall) and install its recipe
dependencies. Then run:

```bash
python infer.py /path/to/audio.wav --model-dir /path/to/this/repo --icefall /path/to/icefall --device cpu
```

The audio may be resampled to 16 kHz.

Keep the competition model and derived artifacts private in accordance with
the data access restrictions supplied with the challenge materials.
