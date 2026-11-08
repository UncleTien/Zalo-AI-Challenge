"""Local Gipformer 1.5 ONNX ASR wrapper.

The official Gipformer ONNX layout is an offline transducer consisting of
``encoder(.int8).onnx``, ``decoder(.int8).onnx``, ``joiner(.int8).onnx`` and
``tokens.txt``. ``sherpa_onnx`` provides the deterministic transducer decoder
while keeping all model execution local.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

from src.asr.preprocessor import AudioPreprocessor


LOGGER = logging.getLogger(__name__)
_MARKUP_RE = re.compile(r"<[^>]+>|```|[*_~#]")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_transcript(text: str) -> str:
    """Normalize model text without changing Vietnamese words or numbers."""

    text = unicodedata.normalize("NFC", text or "")
    text = _MARKUP_RE.sub("", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


class GipformerASR:
    """Deterministic local Gipformer transducer inference."""

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "cpu",
        quantize: str = "int8",
        num_threads: int = 4,
        decoding_method: str = "greedy_search",
        max_active_paths: int = 4,
        preprocessor: AudioPreprocessor | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if quantize not in {"int8", "fp32"}:
            raise ValueError("quantize must be 'int8' or 'fp32'")
        self.model_dir = Path(model_dir)
        self.device = device
        self.quantize = quantize
        self.num_threads = num_threads
        if decoding_method not in {"greedy_search", "modified_beam_search"}:
            raise ValueError("decoding_method must be greedy_search or modified_beam_search")
        if max_active_paths <= 0:
            raise ValueError("max_active_paths must be positive")
        self.decoding_method = decoding_method
        self.max_active_paths = max_active_paths
        self.logger = logger or LOGGER
        self.preprocessor = preprocessor or AudioPreprocessor(logger=self.logger)
        self.recognizer = self._load_recognizer()
        self._warm_up()

    def _model_paths(self) -> dict[str, Path]:
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Gipformer model directory not found: {self.model_dir}")
        suffix = ".int8.onnx" if self.quantize == "int8" else ".onnx"
        paths = {
            "encoder": self.model_dir / f"encoder{suffix}",
            "decoder": self.model_dir / f"decoder{suffix}",
            "joiner": self.model_dir / f"joiner{suffix}",
            "tokens": self.model_dir / "tokens.txt",
        }
        missing = [str(path.name) for path in paths.values() if not path.is_file()]
        if missing and self.quantize == "int8":
            # A local package may contain only fp32 assets. Never download or
            # silently change model directories; use fp32 only as a local fallback.
            fallback = {
                "encoder": self.model_dir / "encoder.onnx",
                "decoder": self.model_dir / "decoder.onnx",
                "joiner": self.model_dir / "joiner.onnx",
                "tokens": self.model_dir / "tokens.txt",
            }
            if all(path.is_file() for path in fallback.values()):
                self.logger.warning("INT8 Gipformer assets unavailable; falling back to local fp32 assets")
                paths = fallback
                missing = []
        if missing:
            raise FileNotFoundError(
                f"Missing Gipformer assets in {self.model_dir}: {', '.join(missing)}"
            )
        return paths

    def _load_recognizer(self) -> Any:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise RuntimeError(
                "sherpa-onnx is required for Gipformer ONNX inference; install requirements.lock"
            ) from exc

        paths = self._model_paths()
        # sherpa-onnx uses the bundled ONNX Runtime backend. Greedy decoding is
        # deterministic and avoids beam-search variability.
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(paths["encoder"]),
            decoder=str(paths["decoder"]),
            joiner=str(paths["joiner"]),
            tokens=str(paths["tokens"]),
            num_threads=self.num_threads,
            sample_rate=self.preprocessor.sample_rate,
            feature_dim=80,
            decoding_method=self.decoding_method,
            max_active_paths=self.max_active_paths,
        )

    def _warm_up(self) -> None:
        if np is None:
            return
        try:
            self._decode(np.zeros(self.preprocessor.sample_rate // 10, dtype=np.float32))
        except Exception as exc:
            raise RuntimeError(f"Gipformer warm-up failed: {exc}") from exc

    def _decode(self, audio: Any) -> str:
        stream = self.recognizer.create_stream()
        stream.accept_waveform(self.preprocessor.sample_rate, audio)
        self.recognizer.decode_streams([stream])
        return normalize_transcript(stream.result.text)

    def transcribe(self, audio: Any) -> str:
        """Transcribe an in-memory waveform; return empty text on runtime error."""

        if audio is None or len(audio) == 0:
            return ""
        try:
            if np is None:
                raise RuntimeError("numpy is required for Gipformer inference")
            samples = np.asarray(audio, dtype=np.float32).reshape(-1)
            if samples.size == 0 or not np.isfinite(samples).all() or np.allclose(samples, 0.0, atol=1e-8):
                self.logger.warning("Audio is empty, non-finite, or silent; returning empty transcript")
                return ""
            return self._decode(samples)
        except Exception as exc:
            self.logger.error("Gipformer inference failed: %s", exc)
            return ""

    def transcribe_file(self, wav_path: str | Path) -> str:
        """Preprocess and transcribe one local audio file."""

        audio = self.preprocessor.load_and_normalize(wav_path)
        return self.transcribe(audio)


class HistoryBuilder:
    """Build transcript history without replaying historical tool calls.

    ``build`` returns only the previous conversation turns. The current user
    transcript is exposed as ``last_transcript`` because the later
    ``ContextBuilder`` receives current transcript and history separately.
    Transcripts are cached only in memory for the lifetime of this builder.
    """

    _REFERENCE_MARKERS = (
        "đó",
        "đấy",
        "này",
        "kia",
        "vừa nói",
        "lúc nãy",
        "hôm trước",
        "như đã nói",
        "nó",
        "người đó",
    )

    def __init__(
        self,
        asr: GipformerASR,
        audio_root: str | Path | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.asr = asr
        self.audio_root = Path(audio_root) if audio_root is not None else None
        self.logger = logger or LOGGER
        self._transcript_cache: dict[str, str] = {}
        self.last_transcript = ""
        self.last_transcript_history: list[dict] = []

    def _audio_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute() or self.audio_root is None:
            return path
        return self.audio_root / path

    def _transcribe_cached(self, value: str | Path) -> str:
        path = self._audio_path(value)
        key = str(path)
        if key not in self._transcript_cache:
            self._transcript_cache[key] = self.asr.transcribe_file(path)
        return self._transcript_cache[key]

    def _current_transcript(self, item: dict, use_gold: bool) -> str:
        if use_gold and isinstance(item.get("audio_text"), str):
            return item["audio_text"].strip()
        audio = item.get("audio")
        if not audio:
            self.logger.error("Sample %s has no current audio path", item.get("id"))
            return ""
        return self._transcribe_cached(audio)

    def _history_needs_audio(self, item: dict, use_gold: bool) -> bool:
        if use_gold:
            return False
        current = self.last_transcript.casefold()
        return any(marker in current for marker in self._REFERENCE_MARKERS)

    def build(self, item: dict, use_gold: bool = False, *, current_transcript: str | None = None) -> list[dict]:
        """Build previous turns and transcribe the current user turn.

        User history with ``audio_text`` uses that text only in ``use_gold``
        mode. In full-ASR mode, history audio is transcribed lazily only when
        the current request contains a likely reference to it. Assistant
        ``tool_calls`` and ``tool_results`` are retained as context metadata,
        never executed again.
        """

        self.last_transcript = self._current_transcript(item, use_gold)
        needs_audio = self._history_needs_audio(item, use_gold)
        if current_transcript is not None:
            # Train ablation: preserve the same history selection as the audio run.
            self.last_transcript = current_transcript
        turns: list[dict] = []
        for raw_turn in item.get("history", []) or []:
            if not isinstance(raw_turn, dict):
                continue
            role = raw_turn.get("role")
            if role == "user":
                text = raw_turn.get("audio_text") if use_gold else None
                if use_gold and text == "":
                    self.logger.warning("Empty gold audio_text in history for sample=%s", item.get("id"))
                    text = None
                if not isinstance(text, str) and needs_audio and raw_turn.get("audio"):
                    text = self._transcribe_cached(raw_turn["audio"])
                if not isinstance(text, str):
                    text = "[audio history omitted]"
                turns.append({"role": "user", "content": text})
            elif role == "assistant":
                turn = {"role": "assistant", "content": raw_turn.get("text") or ""}
                if raw_turn.get("tool_calls"):
                    turn["tool_calls"] = raw_turn["tool_calls"]
                if raw_turn.get("tool_results"):
                    turn["tool_results"] = raw_turn["tool_results"]
                turns.append(turn)

        self.last_transcript_history = turns
        return turns
