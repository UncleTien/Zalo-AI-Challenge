"""Run the fine-tuned Gipformer checkpoint on one local audio file."""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--icefall", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    recipe = args.icefall / "egs/librispeech/ASR"
    sys.path[:0] = [str(recipe / "zipformer"), str(recipe), str(args.icefall)]
    import k2
    import sentencepiece as spm
    import torch
    import torchaudio
    from beam_search import greedy_search_batch
    from train import add_model_arguments, get_model, get_params

    model_args = argparse.ArgumentParser(add_help=False)
    add_model_arguments(model_args)
    params = get_params()
    params.update(vars(model_args.parse_args([])))
    table = k2.SymbolTable.from_file(str(args.model_dir / "tokens.txt"))
    params.update(
        blank_id=table["<blk>"],
        unk_id=table["<unk>"],
        vocab_size=sum(not symbol.startswith("#") for symbol in table.symbols),
        context_size=2,
        use_transducer=True,
        use_ctc=False,
        use_attention_decoder=False,
    )
    model = get_model(params)
    checkpoint = torch.load(args.model_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()

    wave, rate = torchaudio.load(str(args.audio))
    wave = wave.mean(dim=0, keepdim=True)
    if rate != 16000:
        wave = torchaudio.functional.resample(wave, rate, 16000)
    features = torchaudio.compliance.kaldi.fbank(
        wave, sample_frequency=16000, num_mel_bins=80,
        high_freq=-400, dither=0, snip_edges=False,
    )
    with torch.no_grad():
        encoder, lengths = model.forward_encoder(
            features.unsqueeze(0).to(device),
            torch.tensor([features.shape[0]], device=device),
        )
        ids = greedy_search_batch(model, encoder, lengths)[0]
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.model_dir / "bpe.model"))
    print(tokenizer.decode(ids))


if __name__ == "__main__":
    main()
