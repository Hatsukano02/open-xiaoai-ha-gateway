"""First-principles 3-state conversational FloorController for full-duplex semantic barge-in.

Replaces naive acoustic VAD hard-cutting with human-like turn-taking arbitration:
  1. SPEAKING       : Assistant holds the floor; playback runs at gain 1.0.
  2. ATTENTIVE_DUCK : Sustained voiced VAD onset (~160-192ms) smoothly ducks speaker
                      playback by -10 dB (gain 0.32) while buffering audio and running
                      fast rolling local Paraformer semantic checks (~20ms CPU, 0ms net).
  3. Resolution     :
       - FLOOR_TRANSFER (commit): substantive speech (>=2 non-backchannel chars) or
         explicit stop word ('停', '等等', '不对', '别说了') -> immediately abort TTS
         and hand full pre-rolled PCM buffer to Doubao Streaming ASR 2.0.
       - RECOVER (resume SPEAKING at gain 1.0): non-speech distractors (cough, breath,
         chair scrape, table knock, '呃', '咳咳') or friendly backchannels ('嗯',
         '哈哈对对对', '哦好嘞') -> restore full playback volume seamlessly.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import re
from typing import Callable


HARD_STOP_WORDS: tuple[str, ...] = (
    "停", "等等", "等一下", "别说了", "闭嘴", "打住",
    "不对", "不是", "算了别说", "换个", "停一下",
)

_PUNCT_RE = re.compile(r"[\s，。！？、,.!?;；:：…—~\-「」『』“”\"'（）()]+")

# Single-unit friendly backchannels and non-verbal vocal fillers (zh + en interjections)
_BACKCHANNEL_UNIT = (
    r"(?:嗯+|哦+|啊+|呃+|额+|咳+|对+|好+|哈+|嘻+|行+|"
    r"是吗|是嘛|真的吗|真的假的|好嘞|行嘞|好哒|好的|好呀|好吧|好啊|"
    r"懂了|了解|明白|知道了|收到|没问题|不错|是的是的|对对对|"
    r"ok|okay|yeah|yep|uh-huh|aha|oh+|uh+|um+|ah+|er+|hm+|mhm)[呀啊嘛吧呢哦啦嘞哒]*"
)

_BACKCHANNEL_RE = re.compile(
    rf"^(?:{_BACKCHANNEL_UNIT}){{1,3}}$",
    re.IGNORECASE,
)

# Pure non-verbal vocal sounds (cough / hesitation) that should never steal the floor
_NONVERBAL_RE = re.compile(r"^[呃额啊哦嗯咳呵哈哼唔噢唉]+$")
_ASCII_ONLY_RE = re.compile(r"^[A-Za-z0-9']+$")


def clean_semantic_text(text: str) -> str:
    return _PUNCT_RE.sub("", (text or "").strip())


def is_backchannel_utterance(text: str) -> bool:
    """Return True if a mid-playback utterance is a friendly continuer/backchannel or vocal filler."""
    cleaned = clean_semantic_text(text)
    if not cleaned or len(cleaned) > 8:
        return False
    if any(w in cleaned for w in HARD_STOP_WORDS):
        return False
    return bool(_BACKCHANNEL_RE.match(cleaned) or _NONVERBAL_RE.match(cleaned))


def classify_semantic_act(text: str, is_final: bool = False) -> str:
    """Classify recognized partial/final text into an interactional floor act.

    Returns one of:
      - 'hard_stop'   : urgent floor grab ('停', '等等', '别说了', '不对') -> immediate commit
      - 'floor_take'  : substantive semantic utterance -> commit
      - 'backchannel' : friendly continuer ('嗯', '哈哈对对对', '哦好嘞', 'oh') -> keep speaking / recover
      - 'none'        : empty or still too ambiguous on partial -> wait for next check / silence
    """
    cleaned = clean_semantic_text(text)
    if not cleaned:
        return "none"
    if any(w in cleaned for w in HARD_STOP_WORDS):
        return "hard_stop"
    if is_backchannel_utterance(cleaned):
        return "backchannel"
    # Pure ASCII short interjections (e.g. Paraformer trilingual 'oh'/'uh'/'ha') require >=4 chars or >=2 words
    if _ASCII_ONLY_RE.match(cleaned):
        return "floor_take" if len(cleaned) >= 4 else "none"
    # On live mid-speech partials, require >=3 non-backchannel chars to avoid 2-char laughter mishears;
    # on finalized silence (e.g. concise 2-char command like '关灯'), >=2 chars commits cleanly.
    if len(cleaned) >= 3 or (is_final and len(cleaned) >= 2):
        return "floor_take"
    return "none"


@dataclass
class FloorDecision:
    action: str  # "none" | "duck" | "recover" | "commit"
    state: str   # "SPEAKING" | "ATTENTIVE_DUCK" | "FLOOR_TRANSFER"
    reason: str = ""
    text: str = ""
    prefix_pcm: bytes | None = None
    dur_ms: int = 0
    gain: float = 1.0


class FloorController:
    """3-state semantic floor-control state machine operating on 32ms 16kHz PCM frames."""

    SPEAKING = "SPEAKING"
    ATTENTIVE_DUCK = "ATTENTIVE_DUCK"
    FLOOR_TRANSFER = "FLOOR_TRANSFER"

    def __init__(
        self,
        *,
        transcribe_fn: Callable[[bytes, int], str],
        vad_threshold: float = 0.45,
        min_rms: float = 220.0,
        duck_frames: int = 5,            # 5 * 32ms = 160ms onset -> smooth -10 dB duck
        asr_interval_frames: int = 8,    # rolling Paraformer check every 256ms (~20ms CPU)
        silence_recover_frames: int = 10,  # 320ms silence -> final check & recover/commit
        max_duck_frames: int = 45,       # 1440ms ceiling so continuous non-speech noise recovers
        pre_roll_frames: int = 12,       # 384ms pre-roll preserved for Doubao ASR 2.0 handoff
        duck_gain: float = 0.32,         # -10 dB attentive duck
        sample_rate: int = 16000,
    ):
        self._transcribe = transcribe_fn
        self.vad_threshold = vad_threshold
        self.min_rms = min_rms
        self.duck_frames = max(4, duck_frames)
        self.asr_interval_frames = max(4, asr_interval_frames)
        self.silence_recover_frames = max(5, silence_recover_frames)
        self.max_duck_frames = max(20, max_duck_frames)
        self.duck_gain = duck_gain
        self.sample_rate = sample_rate

        self.state: str = self.SPEAKING
        self._pre_buf: deque[bytes] = deque(maxlen=max(pre_roll_frames, self.duck_frames + 4))
        self._duck_pcm: list[bytes] = []
        self._vad_hits: int = 0
        self._duck_total_frames: int = 0
        self._silence_hits: int = 0
        self._frames_since_asr: int = 0
        self._last_text: str = ""

    def reset_to_speaking(self) -> None:
        self.state = self.SPEAKING
        self._duck_pcm.clear()
        self._vad_hits = 0
        self._duck_total_frames = 0
        self._silence_hits = 0
        self._frames_since_asr = 0
        self._last_text = ""

    def _safe_transcribe(self, pcm: bytes) -> str:
        try:
            return (self._transcribe(pcm, self.sample_rate) or "").strip()
        except Exception:
            return ""

    def feed_frame(self, frame: bytes, vad_prob: float, rms: float) -> FloorDecision:
        """Process one 32ms (512 samples / 1024 bytes) 16kHz PCM frame."""
        if self.state == self.FLOOR_TRANSFER:
            return FloorDecision(action="none", state=self.FLOOR_TRANSFER, gain=0.0)

        self._pre_buf.append(frame)
        is_voiced = rms >= self.min_rms and vad_prob >= self.vad_threshold

        if self.state == self.SPEAKING:
            if is_voiced:
                self._vad_hits += 1
                if self._vad_hits >= self.duck_frames:
                    self.state = self.ATTENTIVE_DUCK
                    self._duck_pcm = list(self._pre_buf)
                    self._duck_total_frames = self._vad_hits
                    self._silence_hits = 0
                    self._frames_since_asr = 0
                    self._last_text = ""
                    return FloorDecision(
                        action="duck",
                        state=self.ATTENTIVE_DUCK,
                        reason="vad_onset",
                        dur_ms=self._duck_total_frames * 32,
                        gain=self.duck_gain,
                    )
            else:
                self._vad_hits = 0
            return FloorDecision(action="none", state=self.SPEAKING, gain=1.0)

        # ---- State: ATTENTIVE_DUCK ----
        self._duck_pcm.append(frame)
        self._duck_total_frames += 1
        self._frames_since_asr += 1
        if is_voiced:
            self._silence_hits = 0
        else:
            self._silence_hits += 1

        reached_silence = self._silence_hits >= self.silence_recover_frames
        reached_ceiling = self._duck_total_frames >= self.max_duck_frames
        should_check = (
            self._frames_since_asr >= self.asr_interval_frames
            or reached_silence
            or reached_ceiling
        )
        if not should_check:
            return FloorDecision(action="none", state=self.ATTENTIVE_DUCK, gain=self.duck_gain)

        self._frames_since_asr = 0
        pcm_snapshot = b"".join(self._duck_pcm)
        txt = self._safe_transcribe(pcm_snapshot)
        if txt:
            self._last_text = txt

        act = classify_semantic_act(txt, is_final=(reached_silence or reached_ceiling))
        dur_ms = self._duck_total_frames * 32

        if act in ("hard_stop", "floor_take"):
            self.state = self.FLOOR_TRANSFER
            return FloorDecision(
                action="commit",
                state=self.FLOOR_TRANSFER,
                reason=act,
                text=txt,
                prefix_pcm=pcm_snapshot,
                dur_ms=dur_ms,
                gain=0.0,
            )

        if reached_silence or reached_ceiling:
            reason = (
                "recovered_backchannel"
                if (self._last_text and is_backchannel_utterance(self._last_text))
                else ("recovered_noise_ceiling" if reached_ceiling else "recovered_nonspeech")
            )
            last_txt = self._last_text
            self.reset_to_speaking()
            return FloorDecision(
                action="recover",
                state=self.SPEAKING,
                reason=reason,
                text=last_txt,
                dur_ms=dur_ms,
                gain=1.0,
            )

        return FloorDecision(action="none", state=self.ATTENTIVE_DUCK, text=txt, dur_ms=dur_ms, gain=self.duck_gain)
