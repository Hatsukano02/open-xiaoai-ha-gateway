"""
TTS (Text-to-Speech) Services
Supports Doubao TTS with disk-backed LRU PCM caching.
"""

from .cache import TTSCache
from .doubao import DoubaoTTS

__all__ = ["DoubaoTTS", "TTSCache"]
