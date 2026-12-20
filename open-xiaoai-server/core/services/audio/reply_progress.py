"""Played-audio progress tracker for exact barge-in context truncation.

When streaming TTS synthesizes faster than 1x real-time playback, the TTS queue may
already hold several future clauses while the speaker has only physically played the
first second. ``ReplyProgress`` tracks pushed PCM duration alongside sent text clauses
and slices the exact spoken prefix heard by the user at the moment of interruption.
"""

from __future__ import annotations

import re

_SPOKEN_WEIGHT_RE = re.compile(r"[^\s，。！？、；：,.!?;:~～…—\-（）()《》“”\"']")


def _spoken_weight(text: str) -> int:
    """Approximate spoken-duration weight (CJK chars + Latin words/chars)."""
    if not text:
        return 0
    return max(1, len(_SPOKEN_WEIGHT_RE.findall(text)))


def _slice_sentence(sentence: str, fraction: float) -> str:
    """Slice ``sentence`` cleanly to ``fraction`` (0..1) without splitting ASCII words."""
    if not sentence or fraction <= 0.0:
        return ""
    if fraction >= 1.0:
        return sentence
    limit = max(1, int(round(len(sentence) * fraction)))
    if limit >= len(sentence):
        return sentence
    # Avoid cutting through the middle of an ASCII word/number when possible
    if sentence[limit - 1].isascii() and sentence[limit - 1].isalnum() and sentence[limit].isascii() and sentence[limit].isalnum():
        back = limit - 1
        while back > 0 and sentence[back - 1].isascii() and sentence[back - 1].isalnum():
            back -= 1
        if back > 0:
            limit = back
    return sentence[:limit].rstrip()


class ReplyProgress:
    """Tracks streamed clauses + PCM duration to recover the actually-heard text on barge-in."""

    def __init__(self, sample_rate: int = 24000, default_chars_per_sec: float = 4.8) -> None:
        self.bytes_per_second = max(1, int(sample_rate)) * 2  # 16-bit mono PCM
        self.default_chars_per_sec = max(1.0, float(default_chars_per_sec))
        self.sentences: list[str] = []
        self.sentence_ends: list[float] = []
        self.pushed_seconds: float = 0.0
        self.filler_seconds: float = 0.0

    def add_sentence(self, text: str) -> None:
        clean = (text or "").strip()
        if clean:
            self.sentences.append(clean)

    def add_filler_bytes(self, byte_count: int) -> None:
        """Track pre-cached filler PCM separately so it offsets reply timing without polluting history."""
        if byte_count > 0:
            self.filler_seconds += byte_count / self.bytes_per_second

    def add_audio_bytes(self, byte_count: int) -> None:
        if byte_count > 0:
            self.pushed_seconds += byte_count / self.bytes_per_second

    def end_sentence(self) -> None:
        """Mark the exact cumulative audio duration at the end of the latest sentence."""
        if len(self.sentence_ends) < len(self.sentences):
            self.sentence_ends.append(self.pushed_seconds)

    def _effective_sentence_ends(self) -> list[float]:
        """Return cumulative end timestamps (seconds) for every tracked sentence.

        Uses exact ``sentence_ends`` when per-sentence audio boundaries are recorded
        (HTTP TTS / cached fillers), and distributes remaining ``pushed_seconds`` (or
        speech-rate estimated duration) across unclosed sentences in continuous WS mode.
        """
        n = len(self.sentences)
        if n == 0:
            return []
        if len(self.sentence_ends) >= n:
            return list(self.sentence_ends[:n])

        ends = list(self.sentence_ends)
        base_s = ends[-1] if ends else 0.0
        rem_sentences = self.sentences[len(ends) :]
        weights = [_spoken_weight(s) for s in rem_sentences]
        total_w = max(1, sum(weights))
        rem_audio = self.pushed_seconds - base_s
        if rem_audio <= 0.05:
            rem_audio = total_w / self.default_chars_per_sec

        acc = base_s
        for w in weights:
            acc += rem_audio * (w / total_w)
            ends.append(acc)
        return ends

    def spoken_text(self, played_seconds: float) -> str:
        """Return the exact prefix of ``sentences`` physically played by ``played_seconds``."""
        reply_played = max(0.0, float(played_seconds) - self.filler_seconds)
        if not self.sentences or reply_played <= 0.0:
            return ""
        ends = self._effective_sentence_ends()
        effective_played = min(reply_played, self.pushed_seconds) if self.pushed_seconds > 0 else reply_played
        spoken: list[str] = []
        start = 0.0
        for sentence, end in zip(self.sentences, ends):
            if effective_played >= end and end > start:
                spoken.append(sentence)
            elif effective_played > start and end > start:
                part = _slice_sentence(sentence, (effective_played - start) / (end - start))
                if part:
                    spoken.append(part)
                break
            else:
                break
            start = end
        return "".join(spoken)
