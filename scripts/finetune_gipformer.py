"""Fine-tune the Gipformer transducer decoder/joiner with a frozen encoder."""

import argparse
import json
import random
import sys
import unicodedata
from pathlib import Path

from evaluation.error_analysis import categorize_asr_errors


def asr_text(text: str) -> str:
    """Match the uppercase, punctuation-free Gipformer BPE vocabulary."""
    text = unicodedata.normalize("NFC", text).upper()
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split())


def main():
    parser = argparse.ArgumentParser()
    for name in ("icefall", "model-dir", "train", "valid", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("epochs and max-steps must be positive")
    recipe = args.icefall / "egs/librispeech/ASR"
    sys.path[:0] = [str(recipe / "zipformer"), str(recipe), str(args.icefall)]
    import k2
    import sentencepiece as spm
    import torch
    import torchaudio
    from beam_search import greedy_search_batch
    from train import add_model_arguments, get_model, get_params

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run")
    torch.manual_seed(2026)
    model_args = argparse.ArgumentParser(add_help=False)
    add_model_arguments(model_args)
    params = get_params()
    params.update(vars(model_args.parse_args([])))
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.model_dir / "bpe.model"))
    table = k2.SymbolTable.from_file(str(args.model_dir / "tokens.txt"))
    params.update(blank_id=table["<blk>"], unk_id=table["<unk>"],
                  vocab_size=sum(not symbol.startswith("#") for symbol in table.symbols), context_size=2,
                  use_transducer=True, use_ctc=False, use_attention_decoder=False)
    model = get_model(params)
    checkpoint = torch.load(args.model_dir / "model.pt", map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(checkpoint.get("model", checkpoint), strict=False)
    print(f"checkpoint missing={len(incompatible.missing_keys)} unexpected={len(incompatible.unexpected_keys)}", flush=True)
    del checkpoint
    device = torch.device("cuda")
    model.to(device).requires_grad_(False)
    for module in (model.decoder, model.joiner, model.simple_am_proj, model.simple_lm_proj):
        module.requires_grad_(True)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    train = [json.loads(line) for line in args.train.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid = [json.loads(line) for line in args.valid.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not train or not valid or {row["id"] for row in train} & {row["id"] for row in valid}:
        raise ValueError("Train and validation must be nonempty and disjoint")

    def audio_path(value):
        path = Path(value)
        if path.is_file():
            return path
        if len(value) >= 3 and value[1] == ":":
            return Path("/mnt") / value[0].lower() / value[3:].replace("\\", "/")
        return path

    def features(row):
        waveform, rate = torchaudio.load(str(audio_path(row["audio"])))
        waveform = waveform.mean(dim=0, keepdim=True)
        if rate != 16000:
            waveform = torchaudio.functional.resample(waveform, rate, 16000)
        matrix = torchaudio.compliance.kaldi.fbank(
            waveform, sample_frequency=16000, num_mel_bins=80, high_freq=-400,
            dither=0, snip_edges=False,
        )
        return matrix.unsqueeze(0).to(device), torch.tensor([matrix.shape[0]], device=device)

    @torch.no_grad()
    def evaluate():
        metrics = []
        for row in valid:
            x, lengths = features(row)
            enc, enc_lengths = model.forward_encoder(x, lengths)
            ids = greedy_search_batch(model, enc, enc_lengths)[0]
            metrics.append(categorize_asr_errors(asr_text(tokenizer.decode(ids)), asr_text(row["text"])))
        return {key: sum(getattr(m, key) for m in metrics) / len(metrics) for key in ("wer", "cer")}

    args.output.mkdir(parents=True, exist_ok=True)
    smoke = args.max_steps is not None
    best = float("inf")
    if not smoke:
        print("baseline", evaluate(), flush=True)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.encoder.eval()
        model.encoder_embed.eval()
        random.Random(2026 + epoch).shuffle(train)
        for row in train:
            x, lengths = features(row)
            text = asr_text(row["text"])
            y = k2.RaggedTensor([tokenizer.encode(text)]).to(device)
            optimizer.zero_grad(set_to_none=True)
            simple, pruned, *_ = model(x, lengths, y)
            loss = (0.5 * simple + pruned) / lengths.sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at {row['id']}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step == 1 or step % 50 == 0:
                print(f"epoch={epoch} step={step} loss={loss.item():.5f} peak_vram_mib={torch.cuda.max_memory_allocated()/2**20:.0f}", flush=True)
            if smoke and step >= args.max_steps:
                return
        metrics = evaluate()
        print(f"epoch={epoch} validation={metrics}", flush=True)
        if metrics["wer"] < best:
            best = metrics["wer"]
            temporary = args.output / "best.pt.tmp"
            torch.save({"model": model.state_dict(), "epoch": epoch, "validation": metrics}, temporary)
            temporary.replace(args.output / "best.pt")


if __name__ == "__main__":
    main()
