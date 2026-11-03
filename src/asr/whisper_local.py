"""Optional offline Whisper second-pass for Vietnamese ASR.

The checkpoint must already exist locally. No network access is performed by
this module, which keeps the competition inference path offline-compatible.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.asr.gipformer_onnx import GipformerASR, normalize_transcript

LOGGER = logging.getLogger(__name__)


class WhisperLocalASR:
    """Run a local Transformers Whisper checkpoint only."""

    def __init__(self, model_dir: str | Path, device: str = "cpu", dtype: str = "float32") -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Whisper model directory not found: {self.model_dir}")
        try:
            import torch
            from transformers import AutoProcessor, WhisperForConditionalGeneration
        except ImportError as exc:  # pragma: no cover - dependency gate
            raise RuntimeError("torch and transformers are required for local Whisper") from exc
        self._torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
        load_dtype = getattr(torch, dtype) if dtype in {"float16", "float32", "bfloat16"} else torch.float32
        self.model = WhisperForConditionalGeneration.from_pretrained(
            self.model_dir,
            local_files_only=True,
            torch_dtype=load_dtype,
        ).to(device).eval()
        try:
            self.forced_decoder_ids = self.processor.get_decoder_prompt_ids(language="vi", task="transcribe")
        except (AttributeError, TypeError):
            self.forced_decoder_ids = None

    def transcribe(self, audio: Any, sample_rate: int = 16_000) -> str:
        if audio is None or len(audio) == 0:
            return ""
        inputs = self.processor(audio, sampling_rate=sample_rate, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self._torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                forced_decoder_ids=self.forced_decoder_ids,
                max_new_tokens=256,
            )
        text = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
        return normalize_transcript(text)

    def transcribe_file(self, wav_path: str | Path) -> str:
        import soundfile as sf

        audio, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sample_rate != 16_000:
            import librosa

            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16_000)
        return self.transcribe(audio, 16_000)


class HybridASR:
    """Use Whisper when configured, with Gipformer as an offline fallback."""

    def __init__(self, gipformer: GipformerASR, whisper: WhisperLocalASR | None = None) -> None:
        self.gipformer = gipformer
        self.whisper = whisper

    def transcribe_file(self, wav_path: str | Path) -> str:
        if self.whisper is not None:
            text = self.whisper.transcribe_file(wav_path)
            if text:
                return text
        return self.gipformer.transcribe_file(wav_path)
