"""Disk-backed LRU PCM cache for low-latency offline-capable TTS playback.

Short reusable phrases (e.g. "来了", "再见", "已打开客厅灯", "音量已调大") are
cached as raw 16-bit mono PCM keyed by ``sha256(provider|speaker|rate|text)``.
Cache hits play in 0ms with zero Doubao API cost and continue working offline.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Optional

from core.utils.logger import logger

DEFAULT_MAX_CHARS = 48
DEFAULT_MAX_BYTES = 64 * 1024 * 1024  # 64 MB


class TTSCache:
    """Thread-safe disk LRU cache for synthesized TTS PCM buffers."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        enabled: bool = True,
        max_chars: int = DEFAULT_MAX_CHARS,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> None:
        self._lock = threading.Lock()
        self.enabled = bool(enabled)
        self.max_chars = max(1, int(max_chars))
        self.max_bytes = max(1024 * 1024, int(max_bytes))

        resolved_dir = (
            cache_dir
            or os.environ.get("TTS_CACHE_DIR", "").strip()
            or "./tts_cache"
        )
        self.cache_dir = Path(resolved_dir)
        self.hits = 0
        self.misses = 0

    def is_cacheable(self, text: str) -> bool:
        stripped = (text or "").strip()
        return self.enabled and bool(stripped) and len(stripped) <= self.max_chars

    @staticmethod
    def build_key(
        text: str,
        speaker: str,
        sample_rate: int = 24000,
        provider: str = "doubao",
    ) -> str:
        canonical = f"{provider}|{speaker}|{int(sample_rate)}|{(text or '').strip()}"
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]

    def path_for(
        self,
        text: str,
        speaker: str,
        sample_rate: int = 24000,
        provider: str = "doubao",
    ) -> Path:
        key = self.build_key(text, speaker, sample_rate=sample_rate, provider=provider)
        return self.cache_dir / f"{key}.pcm"

    def get(
        self,
        text: str,
        speaker: str,
        sample_rate: int = 24000,
        provider: str = "doubao",
    ) -> Optional[bytes]:
        if not self.is_cacheable(text):
            return None

        path = self.path_for(text, speaker, sample_rate=sample_rate, provider=provider)
        with self._lock:
            if not path.is_file():
                self.misses += 1
                return None
            try:
                data = path.read_bytes()
                if not data:
                    self.misses += 1
                    return None
                os.utime(path, None)  # refresh LRU timestamp
                self.hits += 1
                return data
            except OSError as exc:
                logger.debug(f"[TTSCache] Read error for {path}: {exc}")
                self.misses += 1
                return None

    def put(
        self,
        text: str,
        speaker: str,
        pcm: bytes,
        sample_rate: int = 24000,
        provider: str = "doubao",
    ) -> Optional[Path]:
        if not pcm or not self.is_cacheable(text):
            return None

        path = self.path_for(text, speaker, sample_rate=sample_rate, provider=provider)
        with self._lock:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".pcm.tmp.{os.getpid()}")
                tmp.write_bytes(pcm)
                os.replace(tmp, path)
                self._evict_if_needed_locked()
                return path
            except OSError as exc:
                logger.warning(f"[TTSCache] Write error for {path}: {exc}")
                return None

    def prepare_cache_path(
        self,
        text: str,
        speaker: str,
        sample_rate: int = 24000,
        provider: str = "doubao",
    ) -> Optional[str]:
        """Return target path for Rust-side atomic write, or None if not cacheable."""
        if not self.is_cacheable(text):
            return None
        with self._lock:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                self._evict_if_needed_locked()
            except OSError as exc:
                logger.debug(f"[TTSCache] Dir init error: {exc}")
                return None
        return str(
            self.path_for(text, speaker, sample_rate=sample_rate, provider=provider)
        )

    def _evict_if_needed_locked(self) -> None:
        if not self.cache_dir.is_dir():
            return
        entries: list[tuple[float, int, Path]] = []
        total_size = 0
        for p in self.cache_dir.glob("*.pcm"):
            try:
                st = p.stat()
            except OSError:
                continue
            entries.append((st.st_mtime, st.st_size, p))
            total_size += st.st_size

        if total_size <= self.max_bytes:
            return

        # Evict oldest mtime files first until under 85% watermark
        entries.sort(key=lambda item: item[0])
        target_bytes = int(self.max_bytes * 0.85)
        for _mtime, size, path in entries:
            if total_size <= target_bytes:
                break
            try:
                path.unlink(missing_ok=True)
                total_size -= size
            except OSError:
                continue
