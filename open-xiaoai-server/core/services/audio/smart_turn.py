"""Local acoustic End-of-Turn detector powered by Pipecat Smart Turn v3.2 ONNX (~8.3 MB).

Zero PyTorch / transformers dependencies: implements OpenAI Whisper's exact
80-mel Slaney log-mel spectrogram in pure NumPy and runs ONNX Runtime on CPU
(~29 ms per call on Apple Silicon / ~40 ms on Intel N100).

Returns a completion probability in [0.0, 1.0]:
  - >= 0.72 : user clearly finished speaking -> end turn early (~195 ms)
  - 0.40..0.72 : borderline -> normal silence wait + optional single-branch prefill
  - < 0.40 : mid-thought pause -> extend silence patience so user isn't cut off
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Optional

import numpy as np

from core.utils.logger import logger

SAMPLE_RATE = 16000
MAX_SECONDS = 8
MAX_SAMPLES = SAMPLE_RATE * MAX_SECONDS
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
N_FRAMES = 800

_DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent / "models" / "smart-turn-v3.2-cpu.onnx"
)


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray:
    """Slaney mel scale (matches librosa / WhisperFeatureExtractor default)."""
    freq_arr = np.asarray(freq, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        freq_arr >= min_log_hz,
        min_log_mel + np.log(np.maximum(freq_arr, 1e-10) / min_log_hz) / logstep,
        (freq_arr - f_min) / f_sp,
    )


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        mels >= min_log_mel,
        min_log_hz * np.exp(logstep * (mels - min_log_mel)),
        f_min + f_sp * mels,
    )


def _build_whisper_mel_filters() -> np.ndarray:
    """Build [N_MELS, N_FFT // 2 + 1] Slaney-area-normalized mel filterbank."""
    n_freqs = N_FFT // 2 + 1
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, n_freqs)
    mel_min = float(_hz_to_mel_slaney(0.0))
    mel_max = float(_hz_to_mel_slaney(SAMPLE_RATE / 2.0))
    mel_pts = np.linspace(mel_min, mel_max, N_MELS + 2)
    hz_pts = _mel_to_hz_slaney(mel_pts)

    filters = np.zeros((N_MELS, n_freqs), dtype=np.float64)
    for i in range(N_MELS):
        left, center, right = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        lower = (fft_freqs - left) / max(center - left, 1e-10)
        upper = (right - fft_freqs) / max(right - center, 1e-10)
        filters[i] = np.maximum(0.0, np.minimum(lower, upper))
        enorm = 2.0 / max(right - left, 1e-10)
        filters[i] *= enorm
    return filters.astype(np.float32)


_MEL_FILTERS: Optional[np.ndarray] = None
_HANN_WINDOW: Optional[np.ndarray] = None


def extract_whisper_log_mel(audio_f32: np.ndarray) -> np.ndarray:
    """Convert 16kHz mono float32 audio into Whisper [1, 80, 800] log-mel features.

    Matches Pipecat Smart Turn v3.2 (`_whisper_features.py` / HuggingFace
    `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)`):
    - Truncate to last 8s or left-pad with zeros so speech sits at the right edge.
    - Zero-mean unit-variance waveform normalization (`do_normalize=True`) so
      far-field quiet speech does not collapse into silence features.
    - Reflect-padded float64 periodic Hann STFT (n_fft=400, hop_length=160) -> 800 frames.
    - Slaney 80-bin mel filterbank + log10 dynamic-range clamp + (x + 4) / 4.
    """
    global _MEL_FILTERS, _HANN_WINDOW
    if _MEL_FILTERS is None:
        _MEL_FILTERS = _build_whisper_mel_filters().astype(np.float64)
    if _HANN_WINDOW is None:
        _HANN_WINDOW = np.hanning(N_FFT + 1)[:-1].astype(np.float64)

    wav = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
    if wav.size > MAX_SAMPLES:
        wav = wav[-MAX_SAMPLES:]
    elif wav.size < MAX_SAMPLES:
        padded = np.zeros(MAX_SAMPLES, dtype=np.float32)
        padded[MAX_SAMPLES - wav.size :] = wav
        wav = padded

    # Critical: match WhisperFeatureExtractor(do_normalize=True) used by Smart Turn v3 training.
    wav = (wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)

    pad = N_FFT // 2
    wav_padded = np.pad(wav.astype(np.float64), (pad, pad), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(wav_padded, N_FFT)[::HOP_LENGTH]
    spec = np.fft.rfft(frames * _HANN_WINDOW, axis=-1)
    magnitudes = (np.abs(spec) ** 2).T  # [201, 801]
    mel_spec = np.maximum(1e-10, _MEL_FILTERS @ magnitudes)  # [80, 801]
    log_spec = np.log10(mel_spec)[:, :N_FRAMES]  # drop trailing frame -> [80, 800]
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[np.newaxis, :, :].astype(np.float32)


class SmartTurnDetector:
    """Thread-safe singleton wrapper around Pipecat Smart Turn v3.2 CPU ONNX."""

    _session = None
    _input_name: str = "input_features"
    _init_attempted: bool = False
    _lock = threading.Lock()

    @classmethod
    def _model_path(cls) -> Path:
        override = os.environ.get("SMART_TURN_MODEL_PATH", "").strip()
        if override:
            return Path(override)
        return _DEFAULT_MODEL_PATH

    @classmethod
    def is_enabled(cls) -> bool:
        return os.environ.get("SMART_TURN_ENABLED", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )

    @classmethod
    def _ensure_loaded(cls) -> bool:
        if not cls.is_enabled():
            return False
        if cls._session is not None:
            return True
        with cls._lock:
            if cls._session is not None:
                return True
            if cls._init_attempted:
                return False
            cls._init_attempted = True
            path = cls._model_path()
            if not path.is_file():
                logger.info(
                    f"[SmartTurn] ONNX model not found at {path}; falling back to Silero VAD silence timer"
                )
                return False
            try:
                import onnxruntime as ort

                so = ort.SessionOptions()
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                so.inter_op_num_threads = 1
                so.intra_op_num_threads = min(4, max(1, os.cpu_count() or 2))
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                cls._session = ort.InferenceSession(
                    str(path),
                    sess_options=so,
                    providers=["CPUExecutionProvider"],
                )
                cls._input_name = cls._session.get_inputs()[0].name
                logger.info(f"[SmartTurn] 🎯 Loaded Pipecat Smart Turn v3 ONNX: {path.name}")
                return True
            except Exception as exc:
                logger.warning(f"[SmartTurn] Failed to load ONNX model ({exc}); using VAD fallback")
                cls._session = None
                return False

    @classmethod
    def is_available(cls) -> bool:
        return cls._ensure_loaded()

    @classmethod
    def predict_pcm(cls, pcm_16k_int16: bytes) -> Optional[float]:
        """Predict turn-completion probability [0.0, 1.0] from 16kHz mono int16 PCM."""
        if not pcm_16k_int16 or len(pcm_16k_int16) < 1600:
            return None
        if not cls._ensure_loaded() or cls._session is None:
            return None
        try:
            audio_f32 = np.frombuffer(pcm_16k_int16, dtype=np.int16).astype(np.float32) / 32768.0
            features = extract_whisper_log_mel(audio_f32)
            with cls._lock:
                outputs = cls._session.run(None, {cls._input_name: features})
            prob = float(np.asarray(outputs[0]).reshape(-1)[0])
            return max(0.0, min(1.0, prob))
        except Exception as exc:
            logger.debug(f"[SmartTurn] Inference failed: {exc}")
            return None
