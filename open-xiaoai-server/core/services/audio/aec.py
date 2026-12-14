"""OH2P hardware-reference Acoustic Echo Cancellation (AEC) via SpeexDSP.

Designed for Xiaomi Smart Speaker Pro (OH2P, firmware 1.62.2):
- ``oh2p_2ch``: interleaved 2-channel S16_LE ``[mic, ref]`` @ 16 kHz produced by
  Fork #1 ``open-xiaoai-client`` (where ``mic = ch0 >> 12``, ``ref = ch3 >> 16``).
- ``oh2p_raw_4ch``: raw interleaved 4-channel S32_LE ``[ch0, ch1, ch2, ch3]``
  @ 16 kHz directly from ALSA ``Capture`` (channels 0..2 are mics; channel 3 is
  the hardware playback reference including TTS, music, and AirPlay 2).
- ``mono``: passthrough (no AEC, preserves upstream 1ch S16_LE compatibility).

All DSP runs strictly in local RAM with zero cloud audio transmission.
"""

from __future__ import annotations

import ctypes as C
import ctypes.util
import math
import os
import threading
from typing import Optional

import numpy as np

from core.utils.logger import logger

RATE = 16000
FRAME = 160  # 10ms @ 16kHz
DEFAULT_FILTER_LENGTH = 640  # 40ms tail: measured +1.3ms lag on OH2P 1.62.41 (14.17 dB ERLE vs 4.31 dB at 3200)
SPEEX_ECHO_SET_SAMPLING_RATE = 24
SPEEX_PREPROCESS_SET_ECHO_SUPPRESS = 20
SPEEX_PREPROCESS_SET_ECHO_SUPPRESS_ACTIVE = 22
SPEEX_PREPROCESS_SET_ECHO_STATE = 24


def _load_speexdsp_library() -> C.CDLL:
    """Locate and load libspeexdsp across Linux (amd64/arm64) and macOS."""
    candidates = [
        "libspeexdsp.so.1",
        "libspeexdsp.so",
        "libspeexdsp.1.dylib",
        "libspeexdsp.dylib",
        "/opt/homebrew/lib/libspeexdsp.dylib",
        "/usr/local/lib/libspeexdsp.dylib",
    ]
    found = ctypes.util.find_library("speexdsp")
    if found and found not in candidates:
        candidates.insert(0, found)

    last_err: Optional[Exception] = None
    for name in candidates:
        try:
            return C.CDLL(name)
        except OSError as exc:
            last_err = exc
    raise RuntimeError(
        f"Unable to load libspeexdsp (tried {candidates}): {last_err}"
    )


class SpeexEchoCanceller:
    """Thin ctypes wrapper over libspeexdsp's synchronous echo canceller."""

    def __init__(
        self,
        sample_rate: int = RATE,
        frame_size: int = FRAME,
        filter_length: int = DEFAULT_FILTER_LENGTH,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.frame_size = int(frame_size)
        self.filter_length = int(filter_length)
        self._lib = _load_speexdsp_library()

        lib = self._lib
        lib.speex_echo_state_init.argtypes = [C.c_int, C.c_int]
        lib.speex_echo_state_init.restype = C.c_void_p
        lib.speex_echo_state_destroy.argtypes = [C.c_void_p]
        lib.speex_echo_state_destroy.restype = None
        lib.speex_echo_state_reset.argtypes = [C.c_void_p]
        lib.speex_echo_state_reset.restype = None
        lib.speex_echo_ctl.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
        lib.speex_echo_ctl.restype = C.c_int
        lib.speex_echo_cancellation.argtypes = [
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
            C.c_void_p,
        ]
        lib.speex_echo_cancellation.restype = None
        lib.speex_preprocess_state_init.argtypes = [C.c_int, C.c_int]
        lib.speex_preprocess_state_init.restype = C.c_void_p
        lib.speex_preprocess_state_destroy.argtypes = [C.c_void_p]
        lib.speex_preprocess_state_destroy.restype = None
        lib.speex_preprocess_ctl.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
        lib.speex_preprocess_ctl.restype = C.c_int
        lib.speex_preprocess_run.argtypes = [C.c_void_p, C.c_void_p]
        lib.speex_preprocess_run.restype = C.c_int

        self._preprocess = None
        self._state = lib.speex_echo_state_init(
            self.frame_size, self.filter_length
        )
        if not self._state:
            raise RuntimeError("speex_echo_state_init failed")

        rate = C.c_int(self.sample_rate)
        if (
            lib.speex_echo_ctl(
                self._state, SPEEX_ECHO_SET_SAMPLING_RATE, C.byref(rate)
            )
            != 0
        ):
            self.close()
            raise RuntimeError("speex_echo_ctl(SET_SAMPLING_RATE) failed")

        # Attach SpeexDSP native residual echo suppressor to kill non-linear
        # speaker echo during TTS/AirPlay playback while keeping double-talk
        # speech audible for real-time barge-in.
        self._preprocess = lib.speex_preprocess_state_init(
            self.frame_size, self.sample_rate
        )
        if self._preprocess:
            lib.speex_preprocess_ctl(
                self._preprocess, SPEEX_PREPROCESS_SET_ECHO_STATE, self._state
            )
            echo_sup = C.c_int(-60)
            echo_sup_active = C.c_int(-40)
            lib.speex_preprocess_ctl(
                self._preprocess,
                SPEEX_PREPROCESS_SET_ECHO_SUPPRESS,
                C.byref(echo_sup),
            )
            lib.speex_preprocess_ctl(
                self._preprocess,
                SPEEX_PREPROCESS_SET_ECHO_SUPPRESS_ACTIVE,
                C.byref(echo_sup_active),
            )

    def process_frame(
        self, mic: np.ndarray, reference: np.ndarray
    ) -> np.ndarray:
        """Cancel echo (linear AEC + residual echo suppression) on one frame."""
        mic_c = np.ascontiguousarray(mic, dtype=np.int16)
        ref_c = np.ascontiguousarray(reference, dtype=np.int16)
        if mic_c.shape != (self.frame_size,) or ref_c.shape != (
            self.frame_size,
        ):
            raise ValueError(
                f"Expected frame shape ({self.frame_size},), "
                f"got mic={mic_c.shape}, ref={ref_c.shape}"
            )
        if not self._state:
            raise RuntimeError("SpeexEchoCanceller is closed")

        output = np.empty(self.frame_size, dtype=np.int16)
        self._lib.speex_echo_cancellation(
            self._state,
            mic_c.ctypes.data,
            ref_c.ctypes.data,
            output.ctypes.data,
        )
        if self._preprocess:
            self._lib.speex_preprocess_run(self._preprocess, output.ctypes.data)
        return output

    def reset(self) -> None:
        if self._state:
            self._lib.speex_echo_state_reset(self._state)

    def close(self) -> None:
        if getattr(self, "_preprocess", None):
            self._lib.speex_preprocess_state_destroy(self._preprocess)
            self._preprocess = None
        if getattr(self, "_state", None):
            self._lib.speex_echo_state_destroy(self._state)
            self._state = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class WebRtcAec3Canceller:
    """Google WebRTC AEC3 (+ HPF + NS) backed by pure-Rust ``sonora`` PyO3 binding."""

    def __init__(
        self,
        sample_rate: int = RATE,
        frame_size: int = FRAME,
        enable_ns: bool = True,
        enable_hpf: bool = True,
        ns_level: str = "moderate",
        stream_delay_ms: int = 1,
        ref_scale: float = 3.5,
    ) -> None:
        import open_xiaoai_server

        if not hasattr(open_xiaoai_server, "WebRtcAec3"):
            raise RuntimeError("open_xiaoai_server.WebRtcAec3 not available")
        self.sample_rate = int(sample_rate)
        self.frame_size = int(frame_size)
        self.ref_scale = max(0.25, min(16.0, float(ref_scale)))
        self._aec3 = open_xiaoai_server.WebRtcAec3(
            sample_rate=self.sample_rate,
            enable_ns=bool(enable_ns),
            enable_hpf=bool(enable_hpf),
            ns_level=str(ns_level),
            stream_delay_ms=int(stream_delay_ms),
        )

    def process_block(
        self, mic: np.ndarray, reference: np.ndarray
    ) -> np.ndarray:
        mic_c = np.ascontiguousarray(mic, dtype="<i2")
        if abs(self.ref_scale - 1.0) > 1e-3:
            ref_c = np.clip(
                np.rint(reference.astype(np.float32) * self.ref_scale),
                -32768,
                32767,
            ).astype("<i2")
        else:
            ref_c = np.ascontiguousarray(reference, dtype="<i2")
        out_bytes = self._aec3.process_block(mic_c.tobytes(), ref_c.tobytes())
        return np.frombuffer(out_bytes, dtype="<i2")

    def process_frame(
        self, mic: np.ndarray, reference: np.ndarray
    ) -> np.ndarray:
        return self.process_block(mic, reference)

    def reset(self) -> None:
        self._aec3.reset()

    def close(self) -> None:
        pass


class AudioInputAECProcessor:
    """Thread-safe pre-GlobalStream AEC stage with residual frame buffering + AGC."""

    VALID_MODES = {"mono", "oh2p_2ch", "oh2p_raw_4ch"}

    def __init__(
        self,
        mode: str = "mono",
        sample_rate: int = RATE,
        frame_size: int = FRAME,
        filter_length: int = DEFAULT_FILTER_LENGTH,
        max_gain: float = 16.0,
        target_peak: float = 30000.0,
        mic_shift: int = 12,
        ref_shift: int = 16,
        engine: str | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.sample_rate = int(sample_rate)
        self.frame_size = int(frame_size)
        self.filter_length = int(filter_length)
        self.max_gain = max(1.0, float(max_gain))
        self.target_peak = max(1000.0, min(32767.0, float(target_peak)))
        self.mic_shift = int(mic_shift)
        self.ref_shift = int(ref_shift)
        self._requested_engine = (
            (engine or os.environ.get("AEC_ENGINE", "aec3")).strip().lower() or "aec3"
        )
        self.engine_name: str = "none"

        self._mode = "mono"
        self._echo: Optional[object] = None
        self._residual = bytearray()
        self.gain: float = self.max_gain
        self.frames_processed: int = 0
        self.clipped_mic_samples: int = 0
        self._fallback_warned: bool = False
        self._playback_hangover_frames: int = 0
        self._playback_hangover_limit: int = 30  # 300ms @ 10ms/frame prevents inter-clause AGC surge

        self.configure(mode=mode)

    @staticmethod
    def normalize_mode(mode: str | None) -> str:
        raw = str(mode or "mono").strip().lower()
        if raw in ("oh2p_2ch", "2ch", "aec_2ch"):
            return "oh2p_2ch"
        if raw in ("oh2p_raw_4ch", "raw_4ch", "4ch"):
            return "oh2p_raw_4ch"
        return "mono"

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def enabled(self) -> bool:
        return self._mode != "mono" and self._echo is not None

    def configure(
        self,
        mode: str | None = None,
        filter_length: int | None = None,
        max_gain: float | None = None,
    ) -> None:
        """Apply runtime configuration safely (idempotent when unchanged)."""
        next_mode = self.normalize_mode(mode if mode is not None else self._mode)
        next_filter = (
            int(filter_length) if filter_length is not None else self.filter_length
        )
        next_max_gain = (
            max(1.0, float(max_gain)) if max_gain is not None else self.max_gain
        )

        with self._lock:
            needs_reinit = (
                next_mode != self._mode
                or next_filter != self.filter_length
                or (next_mode != "mono" and self._echo is None)
            )
            self.max_gain = next_max_gain
            self.gain = min(self.gain, self.max_gain)
            self.filter_length = next_filter
            self._mode = next_mode
            self._residual.clear()

            if not needs_reinit:
                return

            if self._echo is not None:
                self._echo.close()
                self._echo = None

            if next_mode == "mono":
                self.engine_name = "none"
                logger.info("[AEC] Disabled (mono passthrough mode)")
                return

            ns_level = os.environ.get("AEC3_NS_LEVEL", "moderate").strip().lower() or "moderate"
            enable_ns = os.environ.get("AEC3_ENABLE_NS", "1").strip().lower() not in ("0", "false", "no", "off")
            delay_ms = int(os.environ.get("AEC3_STREAM_DELAY_MS", "1") or "1")
            ref_scale = float(os.environ.get("AEC3_REF_SCALE", "3.5") or "3.5")

            if self._requested_engine in ("aec3", "webrtc", "webrtc_aec3", "auto"):
                try:
                    self._echo = WebRtcAec3Canceller(
                        sample_rate=self.sample_rate,
                        frame_size=self.frame_size,
                        enable_ns=enable_ns,
                        enable_hpf=True,
                        ns_level=ns_level,
                        stream_delay_ms=delay_ms,
                        ref_scale=ref_scale,
                    )
                    self.engine_name = "webrtc_aec3"
                    self.gain = self.max_gain
                    self._fallback_warned = False
                    logger.info(
                        f"[AEC] Enabled WebRTC AEC3 (Rust sonora): mode={next_mode}, "
                        f"rate={self.sample_rate}, frame={self.frame_size}, "
                        f"ns={enable_ns}({ns_level}), delay={delay_ms}ms, "
                        f"ref_scale={ref_scale}, max_gain={self.max_gain}"
                    )
                    return
                except Exception as exc:
                    logger.warning(
                        f"[AEC] WebRTC AEC3 unavailable ({exc}); falling back to SpeexDSP"
                    )

            try:
                self._echo = SpeexEchoCanceller(
                    sample_rate=self.sample_rate,
                    frame_size=self.frame_size,
                    filter_length=self.filter_length,
                )
                self.engine_name = "speexdsp"
                self.gain = self.max_gain
                self._fallback_warned = False
                logger.info(
                    f"[AEC] Enabled SpeexDSP AEC: mode={next_mode}, "
                    f"rate={self.sample_rate}, frame={self.frame_size}, "
                    f"filter_length={self.filter_length}, max_gain={self.max_gain}"
                )
            except Exception as exc:
                self._echo = None
                self.engine_name = "none"
                if not self._fallback_warned:
                    self._fallback_warned = True
                    logger.error(
                        f"[AEC] Failed to initialize libspeexdsp ({exc}); "
                        "falling back to raw mic channel extraction without AEC"
                    )

    def reset(self) -> None:
        """Reset echo filter state and discard partial buffered frames."""
        with self._lock:
            self._residual.clear()
            self.gain = self.max_gain
            self._playback_hangover_frames = 0
            if self._echo is not None:
                self._echo.reset()

    def close(self) -> None:
        with self._lock:
            self._residual.clear()
            if self._echo is not None:
                self._echo.close()
                self._echo = None

    def process(self, raw: bytes) -> bytes:
        """Transform incoming audio bytes into clean mono 16kHz S16_LE PCM."""
        if not raw:
            return b""

        with self._lock:
            if self._mode == "mono":
                return raw

            bytes_per_frame = 4 if self._mode == "oh2p_2ch" else 16
            block_bytes = self.frame_size * bytes_per_frame

            self._residual.extend(raw)
            usable_len = (len(self._residual) // block_bytes) * block_bytes
            if usable_len == 0:
                return b""

            chunk = bytes(self._residual[:usable_len])
            del self._residual[:usable_len]

            if self._mode == "oh2p_2ch":
                pair = np.frombuffer(chunk, dtype="<i2").reshape(-1, 2)
                mic = pair[:, 0]
                reference = pair[:, 1]
            else:
                channels = np.frombuffer(chunk, dtype="<i4").reshape(-1, 4)
                scaled_mic = channels[:, 0].astype(np.int64) >> self.mic_shift
                self.clipped_mic_samples += int(
                    np.count_nonzero(
                        (scaled_mic > 32767) | (scaled_mic < -32768)
                    )
                )
                mic = np.clip(scaled_mic, -32768, 32767).astype(np.int16)
                reference = (channels[:, 3] >> self.ref_shift).astype(np.int16)

            if self._echo is None:
                # Degraded fallback: return extracted mic channel without crashing.
                return np.ascontiguousarray(mic, dtype="<i2").tobytes()

            if hasattr(self._echo, "process_block"):
                cleaned = self._echo.process_block(mic, reference).astype(np.float32)
            else:
                cleaned = np.concatenate(
                    [
                        self._echo.process_frame(
                            mic[i : i + self.frame_size],
                            reference[i : i + self.frame_size],
                        )
                        for i in range(0, len(mic), self.frame_size)
                    ]
                ).astype(np.float32)

            # Prevent AGC from boosting tiny residual speaker echo back up by
            # +24 dB during active TTS / AirPlay playback AND short inter-clause pauses.
            # On OH2P 1.62.41, ch3>>16 quiet floor is ~0.7 RMS while active playback is ~200-1000+.
            block_frames = max(1, len(mic) // self.frame_size)
            ref_rms = float(np.sqrt(np.mean(reference.astype(np.float32) ** 2)))
            if ref_rms >= 40.0:
                self._playback_hangover_frames = self._playback_hangover_limit
            elif self._playback_hangover_frames > 0:
                self._playback_hangover_frames = max(
                    0, self._playback_hangover_frames - block_frames
                )
            playback_active = self._playback_hangover_frames > 0
            effective_max_gain = (
                min(self.max_gain, 1.5) if playback_active else self.max_gain
            )

            peak = max(float(np.max(np.abs(cleaned))), 1.0)
            target = min(effective_max_gain, self.target_peak / peak)
            recovery = 1.0 - math.exp(-len(mic) / float(self.sample_rate))
            self.gain = (
                target
                if target < self.gain
                else self.gain + (target - self.gain) * recovery
            )
            if playback_active and self.gain > effective_max_gain:
                self.gain = effective_max_gain
            self.frames_processed += len(mic) // self.frame_size

            out = np.clip(
                np.rint(cleaned * self.gain), -32768, 32767
            ).astype("<i2")
            return out.tobytes()

    def stats(self) -> dict[str, object]:
        with self._lock:
            return {
                "mode": self._mode,
                "enabled": self._echo is not None and self._mode != "mono",
                "frames_processed": self.frames_processed,
                "clipped_mic_samples": self.clipped_mic_samples,
                "gain": round(self.gain, 3),
            }


def resolve_aec_mode_from_env_or_config(config_manager) -> tuple[str, int, float]:
    """Resolve (mode, filter_length, max_gain) with env var taking precedence."""
    aec_cfg = config_manager.get_app_config("audio_input.aec", {}) or {}
    env_mode = os.environ.get("AUDIO_INPUT_AEC_MODE", "").strip()
    if env_mode:
        mode = env_mode
    elif aec_cfg.get("enabled"):
        mode = str(aec_cfg.get("mode", "oh2p_2ch") or "oh2p_2ch")
    else:
        mode = str(aec_cfg.get("mode", "mono") or "mono")

    try:
        filter_length = int(aec_cfg.get("filter_length", DEFAULT_FILTER_LENGTH))
    except (TypeError, ValueError):
        filter_length = DEFAULT_FILTER_LENGTH

    try:
        max_gain = float(aec_cfg.get("max_gain", 16.0))
    except (TypeError, ValueError):
        max_gain = 16.0

    return mode, filter_length, max_gain
