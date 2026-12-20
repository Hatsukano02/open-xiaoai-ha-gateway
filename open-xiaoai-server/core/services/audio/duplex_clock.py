"""Unified audio frame clock & lossless overlap capture for the Gateway Duplex Runtime.

Aligns input microphone capture (32ms / 512 samples @ 16kHz), FloorController barge-in,
and ReplyProgress played-audio truncation onto a single monotonic ``frame_id`` timeline:
  - Eliminates clock drift between wall-clock ``time.monotonic()`` and PCM audio frames.
  - Preserves a rolling 640ms (20-frame) 16kHz PCM overlap buffer so if the user begins
    speaking during the trailing ~300ms tail of TTS playback (after grace window, before
    full barge-in commit), those exact opening frames transfer losslessly into the next
    listening turn instead of being dropped during stream handoff.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time


@dataclass(frozen=True)
class ClockedAudioFrame:
    frame_id: int
    pcm: bytes
    is_voiced: bool


class DuplexFrameClock:
    """Thread-safe single audio frame clock shared between playback and input monitor."""

    def __init__(
        self,
        *,
        frame_ms: int = 32,
        input_sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        overlap_ring_frames: int = 20,  # 20 * 32ms = 640ms lossless overlap capture
    ) -> None:
        self.frame_ms = max(10, int(frame_ms))
        self.frame_seconds = self.frame_ms / 1000.0
        self.input_sample_rate = max(8000, int(input_sample_rate))
        self.output_bytes_per_sec = max(1, int(output_sample_rate)) * 2  # 16-bit mono PCM

        self._lock = threading.Lock()
        self._frame_id: int = 0
        self._ring: deque[ClockedAudioFrame] = deque(maxlen=max(8, int(overlap_ring_frames)))
        self._playback_start_frame: int | None = None
        self._playback_start_mono: float | None = None
        self._pushed_reply_bytes: int = 0
        self._pushed_filler_bytes: int = 0

    @property
    def frame_id(self) -> int:
        with self._lock:
            return self._frame_id

    @property
    def playback_started(self) -> bool:
        with self._lock:
            return self._playback_start_mono is not None

    def mark_playback_started(self) -> bool:
        """Latch playback start on both frame clock and monotonic clock.

        Returns True on the first call (rising edge), False if already started.
        """
        with self._lock:
            if self._playback_start_mono is not None:
                return False
            self._playback_start_frame = self._frame_id
            self._playback_start_mono = time.monotonic()
            return True

    def tick_input_frame(self, pcm: bytes, *, is_voiced: bool = False) -> int:
        """Advance the unified frame clock by one 32ms microphone frame."""
        with self._lock:
            self._frame_id += 1
            fid = self._frame_id
            self._ring.append(ClockedAudioFrame(frame_id=fid, pcm=pcm, is_voiced=bool(is_voiced)))
            return fid

    def add_reply_bytes(self, byte_count: int) -> None:
        if byte_count > 0:
            with self._lock:
                self._pushed_reply_bytes += int(byte_count)

    def add_filler_bytes(self, byte_count: int) -> None:
        if byte_count > 0:
            with self._lock:
                self._pushed_filler_bytes += int(byte_count)

    def elapsed_since_playback_start(self) -> float:
        """Return elapsed seconds since playback start, preferring audio frame clock when ticking."""
        with self._lock:
            if self._playback_start_mono is None:
                return 0.0
            mono_elapsed = max(0.0, time.monotonic() - self._playback_start_mono)
            if self._playback_start_frame is not None and self._frame_id > self._playback_start_frame:
                frame_elapsed = (self._frame_id - self._playback_start_frame) * self.frame_seconds
                # Guard against paused mic ticks (if mic thread stopped early, monotonic stays accurate)
                if abs(frame_elapsed - mono_elapsed) <= 0.35:
                    return frame_elapsed
            return mono_elapsed

    def extract_tail_overlap_pcm(
        self,
        *,
        window_ms: int = 480,
        min_voiced_frames: int = 2,
        pre_roll_frames: int = 3,
    ) -> bytes | None:
        """Return lossless opening PCM if the user started speaking in the trailing playback window.

        Avoids clipping the first ~300ms of user speech when they talk right over the end
        of a reply (before FloorController reaches full barge-in commit).
        """
        with self._lock:
            if not self._ring or self._playback_start_frame is None:
                return None
            frames = list(self._ring)

        window_frames = max(4, int(round(window_ms / self.frame_ms)))
        tail = frames[-window_frames:]
        voiced_indices = [i for i, f in enumerate(tail) if f.is_voiced]
        if len(voiced_indices) < max(1, int(min_voiced_frames)):
            return None
        # Only treat as tail-overlap if voiced activity reaches near the end of playback
        if (len(tail) - 1 - voiced_indices[-1]) > 5:
            return None
        start_idx = max(0, voiced_indices[0] - max(0, int(pre_roll_frames)))
        return b"".join(f.pcm for f in tail[start_idx:])
