"""In-memory audio loading and normalization for the ASR module."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

try:  # Optional at import time; installed by requirements.lock in production.
    import numpy as np
except ImportError:  # pragma: no cover - exercised only in a dependency-free env
    np = None  # type: ignore[assignment]


LOGGER = logging.getLogger(__name__)


class AudioPreprocessor:
    """Load audio as mono float32 at the configured sample rate."""

    def __init__(
        self,
        sample_rate: int = 16_000,
        max_duration_sec: float = 60.0,
        logger: logging.Logger | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if max_duration_sec <= 0:
            raise ValueError("max_duration_sec must be positive")
        self.sample_rate = sample_rate
        self.max_duration_sec = max_duration_sec
        self.logger = logger or LOGGER

    def _empty(self) -> Any:
        return np.array([], dtype=np.float32) if np is not None else []

    def load_and_normalize(self, wav_path: str | Path) -> Any:
        """Return a mono float32 waveform, or an empty array on read failure.

        Decoding, channel mixing, resampling and clipping happen in memory; no
        processed audio file is written to disk.
        """

        try:
            import soundfile as sf

            if np is None:
                raise RuntimeError("numpy is required for audio preprocessing")

            path = Path(wav_path)
            samples, source_rate = sf.read(path, dtype="float32", always_2d=True)
            if samples.size == 0:
                return np.array([], dtype=np.float32)

            mono = samples.mean(axis=1, dtype=np.float32)
            max_source_samples = int(self.max_duration_sec * source_rate)
            if len(mono) > max_source_samples:
                self.logger.warning(
                    "Audio exceeds duration limit; truncating path=%s duration_sec=%.3f limit_sec=%.3f",
                    path,
                    len(mono) / source_rate,
                    self.max_duration_sec,
                )
                mono = mono[:max_source_samples]

            if source_rate != self.sample_rate:
                import librosa

                mono = librosa.resample(
                    mono,
                    orig_sr=source_rate,
                    target_sr=self.sample_rate,
                    res_type="kaiser_best",
                )

            max_target_samples = int(self.max_duration_sec * self.sample_rate)
            return np.asarray(mono[:max_target_samples], dtype=np.float32)
        except Exception as exc:
            self.logger.error("Unable to load audio path=%s error=%s", wav_path, exc)
            return self._empty()
