"""Home Assistant continuous conversation controller.

After a custom wake word triggers wakeup, this module drives either:
  - local VAD -> ASR -> HA Assist -> TTS
  - XiaoAI native ASR -> HA Assist -> TTS

The selected input path runs independently of the XiaoAI session state.

Key design decisions:
  - Uses per-session asyncio.Future objects so it never conflicts with the
    KWS wakeup flow.
  - TTS playback is blocking (awaited), so the next listening round
    only starts after the response has finished playing.
"""

import asyncio
from collections import deque
import inspect
import os
import re
import struct
import threading
import time
import wave

import numpy as np
import open_xiaoai_server

from core.ref import get_speaker, get_vad
from core.utils.config import ConfigManager
from core.ha import HAManager

_SOUNDS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assets", "sounds",
)


def _resolve_sound_path(env_key: str, stem: str) -> str | None:
    override = os.environ.get(env_key, "").strip()
    if override:
        if override.lower() in ("none", "off", "0", "false"):
            return None
        return override if os.path.isfile(override) else None
    for ext in (".wav", ".mp3", ".pcm"):
        candidate = os.path.join(_SOUNDS_DIR, f"{stem}{ext}")
        if os.path.isfile(candidate):
            return candidate
    return None


def _load_sound_pcm(path: str | None) -> bytes | None:
    """Load a notification sound (.wav / .mp3 / .pcm) as 24kHz mono int16 PCM."""
    if not path or not os.path.isfile(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".pcm":
            with open(path, "rb") as f:
                return _trim_pcm_trailing_silence(f.read())
        if ext == ".wav":
            with wave.open(path, "rb") as wf:
                if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 24000:
                    return wf.readframes(wf.getnframes())
            with open(path, "rb") as f:
                pcm = open_xiaoai_server.decode_audio(f.read(), format="wav", sample_rate=24000)
            return _trim_pcm_trailing_silence(pcm)
        with open(path, "rb") as f:
            pcm = open_xiaoai_server.decode_audio(f.read(), format=ext.lstrip(".") or "mp3", sample_rate=24000)
        return _trim_pcm_trailing_silence(pcm)
    except Exception:
        return None

def _trim_pcm_trailing_silence(
    pcm: bytes | None,
    sample_rate: int = 24000,
    threshold: int = 300,
    tail_ms: int = 80,
) -> bytes | None:
    """Trim dead trailing silence from decoded int16 mono PCM sound effects."""
    if not pcm or len(pcm) < 4:
        return pcm
    sample_count = len(pcm) // 2
    samples = struct.unpack(f"<{sample_count}h", pcm[: sample_count * 2])
    last_active = -1
    for idx in range(sample_count - 1, -1, -1):
        if abs(samples[idx]) > threshold:
            last_active = idx
            break
    if last_active < 0:
        return pcm
    tail_samples = int(sample_rate * tail_ms / 1000)
    end_sample = min(sample_count, last_active + 1 + tail_samples)
    return pcm[: end_sample * 2]


def _load_notify_sound() -> bytes | None:
    """Load listening-ready notification sound as 24kHz mono int16 PCM."""
    return _load_sound_pcm(_resolve_sound_path("NOTIFY_SOUND_PATH", "tts_notify"))


def _load_send_sound() -> bytes | None:
    """Load send confirmation sound as 24kHz mono int16 PCM."""
    return _load_sound_pcm(_resolve_sound_path("SEND_SOUND_PATH", "send_notify"))

_NOTIFY_PCM = _load_notify_sound()
_SEND_PCM = _load_send_sound()
from core.utils.logger import logger
from core.services.audio.duplex_clock import DuplexFrameClock
from core.services.audio.floor_controller import FloorController, is_backchannel_utterance
from core.services.audio.reply_progress import ReplyProgress


def _get_live_room_atmosphere() -> dict:
    """Return authoritative room atmosphere from Hub WorldState (zero dead tools cache)."""
    from core.services.external_hub import ExternalHubClient

    if ExternalHubClient.is_configured():
        atmo = ExternalHubClient.get_cached_atmosphere()
        if atmo:
            return atmo
    from datetime import datetime

    hour = datetime.now().hour
    is_late_night = hour >= 23 or hour < 6
    return {
        "hour": hour,
        "is_late_night": is_late_night,
        "is_quiet_night": is_late_night,
    }


def _measure_speech_rms(speech_bytes: bytes | None) -> float | None:
    if not speech_bytes or len(speech_bytes) < 640:
        return None
    try:
        arr = np.frombuffer(speech_bytes, dtype=np.int16).astype(np.float32)
        if arr.size == 0:
            return None
        return float(np.sqrt(np.mean(arr * arr)))
    except Exception:
        return None


def _compute_utterance_prosody(
    speech_bytes: bytes | None,
    text: str,
    atmosphere: dict | None = None,
    *,
    aec_gain: float = 1.0,
    conv_gain: float = 1.0,
) -> dict | None:
    """Physical acoustic entrainment envelope (`soft_voice` / `quiet_night`).

    First-principles design:
      - Separates physical acoustic envelope (`volume`, `speed`) from semantic emotion (`instructions`).
      - Compensates for upstream AEC AGC + conversation gain when measuring true user vocal softness.
      - Never stacks `[whispering]` with heavy volume attenuation; uses audible, natural `[soft], [gentle]`.
      - Never maps loud/fast speech to cheerfulness (users often speak loudly when urgent or frustrated).
    """
    if os.environ.get("PROSODIC_ENTRAINMENT_ENABLED", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    rms = _measure_speech_rms(speech_bytes)
    if rms is None:
        return None

    eff_aec_gain = max(1.0, float(aec_gain or 1.0))
    eff_conv_gain = max(1.0, float(conv_gain or 1.0))
    physical_rms = rms / (eff_aec_gain * eff_conv_gain)

    atmo = atmosphere or {}
    is_quiet_night = bool(atmo.get("is_quiet_night"))
    is_late_night = bool(atmo.get("is_late_night"))

    is_soft_voice = (
        rms < 420.0
        or (eff_aec_gain >= 10.0 and physical_rms < 180.0)
        or (is_late_night and rms < 700.0)
    )
    if is_soft_voice:
        return {
            "mode": "soft_voice",
            "speed": 0.95,
            "volume": 0.85,
            "instructions": ["[soft]", "[gentle]"],
            "acoustic_soft": True,
            "user_rms": round(rms, 1),
            "physical_rms": round(physical_rms, 1),
            "aec_gain": round(eff_aec_gain, 2),
        }
    if is_quiet_night:
        return {
            "mode": "quiet_night",
            "speed": 0.96,
            "volume": 0.90,
            "instructions": ["[soft]", "[gentle]"],
            "acoustic_soft": True,
            "user_rms": round(rms, 1),
            "physical_rms": round(physical_rms, 1),
            "aec_gain": round(eff_aec_gain, 2),
        }
    return None


class SessionProsodyTracker:
    """Continuous per-conversation prosody envelope & emotional continuity state machine.

    Prevents jarring turn-to-turn acoustic discontinuities (e.g., snapping from soft night voice
    to full-volume bright voice mid-conversation on a light toggle or closing '好的/拜拜'), while
    preserving full semantic emotional expressiveness (e.g. playful 'cheerful' banter).
    """

    def __init__(
        self,
        *,
        ema_alpha: float = 0.50,
        max_vol_step: float = 0.06,
        max_speed_step: float = 0.03,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.max_vol_step = max_vol_step
        self.max_speed_step = max_speed_step
        self.volume: float = 1.0
        self.speed: float = 1.0
        self.gentle_carry_turns: int = 0
        self.has_prev_turn: bool = False

    def reset(self) -> None:
        self.volume = 1.0
        self.speed = 1.0
        self.gentle_carry_turns = 0
        self.has_prev_turn = False

    def _smooth_step(self, current: float, target: float, max_step: float) -> float:
        delta = (target - current) * self.ema_alpha
        if delta > max_step:
            delta = max_step
        elif delta < -max_step:
            delta = -max_step
        val = current + delta
        if abs(target - val) < 0.01:
            return target
        return round(val, 2)

    def begin_turn(
        self,
        speech_bytes: bytes | None,
        text: str,
        atmosphere: dict | None = None,
        *,
        aec_gain: float = 1.0,
        conv_gain: float = 1.0,
    ) -> dict | None:
        raw = _compute_utterance_prosody(
            speech_bytes,
            text,
            atmosphere,
            aec_gain=aec_gain,
            conv_gain=conv_gain,
        )
        acoustic_soft = bool(raw and raw.get("acoustic_soft"))
        target_vol = float(raw["volume"]) if raw else 1.0
        target_speed = float(raw["speed"]) if raw else 1.0

        if self.has_prev_turn:
            vol = self._smooth_step(self.volume, target_vol, self.max_vol_step)
            spd = self._smooth_step(self.speed, target_speed, self.max_speed_step)
        else:
            vol = round(target_vol, 2)
            spd = round(target_speed, 2)

        carry_gentle = (not acoustic_soft) and self.gentle_carry_turns > 0
        if not acoustic_soft and not carry_gentle and abs(vol - 1.0) < 0.015 and abs(spd - 1.0) < 0.01:
            return None

        mode = str(raw["mode"]) if raw else "continuity"
        default_ins = ["[soft]", "[gentle]"] if (acoustic_soft or carry_gentle) else None
        out: dict = {
            "mode": mode,
            "speed": spd,
            "volume": vol,
            "acoustic_soft": acoustic_soft,
            "carry_gentle": carry_gentle,
        }
        if default_ins:
            out["instructions"] = default_ins
        if raw:
            out["user_rms"] = raw.get("user_rms")
            out["physical_rms"] = raw.get("physical_rms")
            out["aec_gain"] = raw.get("aec_gain")
        else:
            rms = _measure_speech_rms(speech_bytes)
            if rms is not None:
                out["user_rms"] = round(rms, 1)
        return out

    def apply_semantic_mood(
        self,
        cur_prosody: dict | None,
        mood: str,
        instructions: list[str],
    ) -> dict | None:
        """Layer Hub JEV semantic mood onto the smoothed acoustic envelope without abrupt snaps."""
        norm_mood = (mood or "warm").strip().lower()
        cur = dict(cur_prosody or {})
        acoustic_soft = bool(cur.get("acoustic_soft")) or cur.get("mode") in (
            "quiet_night",
            "soft_voice",
            "soft_whisper",
        )
        carry_gentle = bool(cur.get("carry_gentle")) or (self.gentle_carry_turns > 0)

        if norm_mood == "cheerful":
            if acoustic_soft:
                # Quiet room / soft voice: keep friendly warmth without jarring loudness jump
                target_ins = ["[warm]", "[relaxed]"]
                cur["semantic_mood"] = "warm"
            else:
                target_ins = list(instructions)
                cur["semantic_mood"] = "cheerful"
        elif norm_mood == "gentle":
            target_ins = list(instructions)
            cur["semantic_mood"] = "gentle"
        else:
            # Neutral baseline ('warm'): smoothly retain gentle color when in soft/carry state
            if acoustic_soft or carry_gentle:
                target_ins = list(cur.get("instructions") or ["[soft]", "[gentle]"])
                cur["semantic_mood"] = "gentle_carry"
            else:
                target_ins = list(instructions)
                cur["semantic_mood"] = "warm"

        cur.setdefault("mode", f"jev_{norm_mood}")
        cur["instructions"] = target_ins
        return cur

    def commit_turn(self, final_prosody: dict | None) -> None:
        """Persist this turn's actual played envelope & emotional state for next-turn continuity."""
        self.has_prev_turn = True
        p = final_prosody or {}
        self.volume = round(float(p.get("volume", 1.0)), 2)
        self.speed = round(float(p.get("speed", 1.0)), 2)

        acoustic_soft = bool(p.get("acoustic_soft")) or p.get("mode") in (
            "quiet_night",
            "soft_voice",
            "soft_whisper",
        )
        sem_mood = str(p.get("semantic_mood") or "").strip().lower()
        ins = list(p.get("instructions") or [])
        played_gentle = any(t in ins for t in ("[soft]", "[gentle]"))

        if acoustic_soft or sem_mood == "gentle":
            self.gentle_carry_turns = 1
        elif sem_mood == "cheerful":
            self.gentle_carry_turns = 0
        elif played_gentle and sem_mood == "gentle_carry":
            # Gentle carry used for this closing/bridge turn; decay smoothly on the next turn
            self.gentle_carry_turns = max(0, self.gentle_carry_turns - 1)
        elif played_gentle and not sem_mood:
            self.gentle_carry_turns = 1
        else:
            self.gentle_carry_turns = 0


class HAAssistConversationController:
    """Manages multi-turn conversation with a Home Assistant agent."""

    LOCAL_ASR_INPUT = "local_asr"
    XIAOAI_ASR_INPUT = "xiaoai_asr"
    XIAOAI_ASR_TIMEOUT = "__timeout__"
    CONFIG_PREFIX = "ha"
    BACKEND_NAME = "Home Assistant"
    LOG_MODULE = "HA Conv"
    WAKEUP_SOURCE = "ha"
    MANAGER = HAManager

    def __init__(self, initial_text: str | None = None):
        self.config = ConfigManager.instance()
        if self.MANAGER is None:
            raise RuntimeError("MANAGER must be set by subclass")
        self.backend = self.MANAGER
        self.active = False

        # Per-session asyncio.Future used to receive VAD events
        self._vad_future: asyncio.Future | None = None
        # Per-session asyncio.Future used to receive XiaoAI native ASR results
        self._xiaoai_asr_future: asyncio.Future | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        # Playback token for the current TTS session
        self._playback_token: int | None = None
        # Optional One-Shot utterance captured right after wake word
        self._pending_initial_text: str | None = initial_text
        # Optional interrupting speech prefix captured during TTS barge-in
        self._pending_speech_prefix: bytes | None = None
        # Event signalled when mid-TTS KWS barge-in interrupts current playback
        self._kws_barge_in_event: asyncio.Event | None = None
        # Single-branch speculative prefill bundle (adopted if user doesn't resume speaking)
        self._spec_bundle: dict | None = None
        # Monotonic generation incremented whenever user starts or resumes speaking
        self._speech_generation: int = 0
        # Optional one-shot idle timeout override (e.g. shorter 8s window after proactive prompt)
        self._next_turn_timeout: int | None = None
        # Monotonic timestamp of the user's last voiced audio frame for true perceived-silence alignment
        self._last_speech_end_monotonic: float = 0.0
        # Continuous per-conversation prosody envelope & emotional continuity tracker
        self._prosody_tracker = SessionProsodyTracker()
        # Median AEC AGC gain samples captured during voiced frames of the current turn
        self._turn_aec_gains: list[float] = []
        # Strong-reference registry for fire-and-forget async tasks (prevents Python 3.12 GC drop)
        self._bg_tasks: set[asyncio.Task] = set()

    def _spawn_bg(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)

        def _done(t: asyncio.Task) -> None:
            self._bg_tasks.discard(t)
            if not t.cancelled():
                try:
                    t.exception()
                except Exception:
                    pass

        task.add_done_callback(_done)
        return task

    def enqueue_initial_text(self, text: str) -> None:
        """Queue a one-shot utterance captured immediately after KWS barge-in."""
        if text:
            self._pending_initial_text = text

    async def interrupt_tts(self) -> None:
        """Immediately halt ongoing TTS playback (called on mid-TTS KWS barge-in)."""
        if self._playback_token is not None:
            open_xiaoai_server.stop_tts_playback(self._playback_token)
        try:
            await open_xiaoai_server.stop_playing()
        except Exception:
            pass
        if self._kws_barge_in_event is not None:
            self._kws_barge_in_event.set()

    def _barge_in_mode(self) -> str:
        raw = str(self.config.get_app_config("barge_in.mode", "kws") or "kws").strip().lower()
        return raw if raw in ("kws", "vad") else "kws"

    def _barge_in_enabled(self) -> bool:
        """Enable real-time barge-in only when hardware AEC & barge_in are both on."""
        aec_enabled = bool(self.config.get_app_config("audio_input.aec.enabled", False))
        barge_in_on = bool(self.config.get_app_config("barge_in.enabled", True))
        return aec_enabled and barge_in_on and not self.uses_xiaoai_asr()

    # ---- config helpers ----

    def _cfg(self, key: str, default=None):
        return self.config.get_app_config(f"{self.CONFIG_PREFIX}.{key}", default)

    @property
    def exit_keywords(self) -> list[str]:
        return self._cfg("exit_keywords", ["退出", "停止", "再见"])

    @property
    def timeout(self) -> int:
        return int(self.config.get_app_config("wakeup.timeout", 20))

    @property
    def input_mode(self) -> str:
        mode = self._cfg("input_mode", self.LOCAL_ASR_INPUT)
        if not isinstance(mode, str):
            return self.LOCAL_ASR_INPUT
        normalized = mode.strip().lower()
        if normalized in {self.LOCAL_ASR_INPUT, self.XIAOAI_ASR_INPUT}:
            return normalized
        logger.warning(
            f"Unknown {self.CONFIG_PREFIX}.input_mode={mode!r}, fallback to {self.LOCAL_ASR_INPUT}",
            module=self.LOG_MODULE,
        )
        return self.LOCAL_ASR_INPUT

    def uses_xiaoai_asr(self) -> bool:
        return self.input_mode == self.XIAOAI_ASR_INPUT

    # ---- public API ----

    def is_active(self) -> bool:
        return self.active

    async def start(self):
        """Enter Home Assistant conversation mode."""
        if self.active:
            logger.warning(f"[{self.LOG_MODULE}] Already active, ignoring start()")
            return
        self.active = True
        self._loop = asyncio.get_running_loop()
        self._prosody_tracker.reset()

        logger.info(f"🎙️ 进入 {self.BACKEND_NAME} 连续对话模式", module=self.LOG_MODULE)

        try:
            await self._conversation_loop()
        except Exception as exc:
            import traceback
            logger.error(
                f"Conversation loop error: {type(exc).__name__}: {exc}\n"
                f"{traceback.format_exc()}",
                module=self.LOG_MODULE,
            )
        finally:
            self.stop()

    async def start_proactive(
        self,
        text: str,
        *,
        mode: str = "start_conversation",
        open_followup_mic: bool = True,
        followup_timeout: int = 8,
        tts_instructions: list[str] | None = None,
        on_playback_started=None,
    ) -> dict:
        """Unified full-duplex proactive speech entry (aligned with HA assist_satellite primitives).

        - mode="announce" (or open_followup_mic=False): one-way playback WITH live FloorController
          semantic barge-in; exits cleanly if uninterrupted, or seamlessly transitions into
          multi-turn dialogue if the user interrupts mid-playback.
        - mode="start_conversation" (with open_followup_mic=True): plays proactive message with
          full-duplex barge-in and immediately opens a wake-word-free follow-up listening window
          (default 8s idle timeout) upon completion.
        """
        clean = (text or "").strip()
        if not clean:
            return {"ok": False, "reason": "empty_text"}
        if self.active:
            logger.warning(f"[{self.LOG_MODULE}] Already active, ignoring start_proactive()")
            return {"ok": False, "reason": "already_active"}

        self.active = True
        self._loop = asyncio.get_running_loop()
        norm_mode = "announce" if (str(mode or "").strip().lower() == "announce" or not open_followup_mic) else "start_conversation"
        logger.info(
            f"📣 进入主动语音会话 (mode={norm_mode}, followup_timeout={followup_timeout}s): {clean[:60]}",
            module=self.LOG_MODULE,
        )

        interrupted = False
        entered_followup = False
        try:
            barge_in = self._barge_in_enabled()
            if not barge_in:
                await self._stop_recording()

            sentence_queue: asyncio.Queue = asyncio.Queue()
            sentence_queue.put_nowait(clean)
            sentence_queue.put_nowait(None)

            proactive_prosody = (
                {"mode": "jev_proactive", "instructions": list(tts_instructions)}
                if tts_instructions
                else None
            )
            interrupted = await self._play_tts_stream(
                sentence_queue,
                prosody=proactive_prosody,
                on_playback_started=on_playback_started,
            )
            if not self.active:
                return {"ok": True, "mode": norm_mode, "interrupted": interrupted, "entered_followup": False}

            if interrupted:
                logger.info(
                    "🗣️ 主动播报被语义打断，无缝切入连续对话",
                    module=self.LOG_MODULE,
                )
                entered_followup = True
                await self._conversation_loop(skip_initial_cue=True)
            elif norm_mode == "start_conversation":
                self._next_turn_timeout = max(3, int(followup_timeout or 8))
                logger.info(
                    f"👂 主动播报完成，免唤醒开麦等待回复 ({self._next_turn_timeout}s)",
                    module=self.LOG_MODULE,
                )
                entered_followup = True
                if not barge_in:
                    await self._start_recording()
                await self._conversation_loop(skip_initial_cue=True)
            else:
                if not barge_in:
                    await self._start_recording()
            return {"ok": True, "mode": norm_mode, "interrupted": interrupted, "entered_followup": entered_followup}
        except Exception as exc:
            import traceback
            logger.error(
                f"Proactive conversation error: {type(exc).__name__}: {exc}\n"
                f"{traceback.format_exc()}",
                module=self.LOG_MODULE,
            )
            return {"ok": False, "reason": str(exc)}
        finally:
            self.stop()

    def stop(self):
        """Exit conversation mode and clean up."""
        if not self.active:
            return
        self.active = False
        self._cancel_vad_future()
        self._cancel_xiaoai_asr_future()
        if self._playback_token is not None:
            open_xiaoai_server.stop_tts_playback(self._playback_token)
            self._playback_token = None
        if self.uses_xiaoai_asr():
            speaker = get_speaker()
            if speaker and self._loop:
                try:
                    asyncio.run_coroutine_threadsafe(
                        speaker.wake_up(awake=False),
                        self._loop,
                    )
                except Exception as exc:
                    logger.debug(
                        f"Failed to stop XiaoAI native listening: {exc}",
                        module=self.LOG_MODULE,
                    )
        logger.info(f"👋 退出 {self.BACKEND_NAME} 连续对话模式", module=self.LOG_MODULE)

    # ---- conversation loop ----

    async def _conversation_loop(self, *, skip_initial_cue: bool = False):
        """Run VAD -> ASR -> backend -> TTS turns until exit."""

        barge_in_init = self._barge_in_enabled()
        if skip_initial_cue or self._pending_initial_text or self._pending_speech_prefix:
            # One-shot wakeup, proactive follow-up, or barge-in continuation: skip initial beep.
            if not barge_in_init:
                await self._start_recording()
        elif _NOTIFY_PCM:
            await self._stop_recording()
            logger.debug("Recording stopped", module=self.LOG_MODULE)
            await self._play_notify()
            await self._start_recording()
            logger.debug("Ready to listen", module=self.LOG_MODULE)
        else:
            # In continuous AEC barge-in mode, arecord is ALREADY streaming continuously;
            # calling start_recording() here needlessly kills & respawns arecord on OH2P,
            # dropping the first ~0.5-1s of user speech.
            if not barge_in_init:
                await self._start_recording()
            logger.debug("Ready to listen (silent cue)", module=self.LOG_MODULE)

        while self.active:
            if self.uses_xiaoai_asr():
                result = await self._run_one_turn_with_xiaoai_asr()
            else:
                result = await self._run_one_turn_with_local_asr()
            if result in ("exit", "silent_exit", "timeout"):
                if self.uses_xiaoai_asr():
                    await self._stop_xiaoai_native_listening()
                await self._call_after_wakeup(
                    reason="exit" if result == "exit" else "timeout"
                )
                # Fire-and-forget async memory distillation / host hub session_end (0ms UX cost)
                try:
                    sess_key = getattr(self.backend, "_session_key", None) or "default"
                    if getattr(self.backend, "_l2_mode", "") == "external_hub":
                        from core.services.external_hub import ExternalHubClient

                        self._spawn_bg(ExternalHubClient.notify_session_end(sess_key))
                    else:
                        from core.services.llm.ocg import OCGClient

                        self._spawn_bg(OCGClient.distill_session(sess_key))
                except Exception:
                    pass
                break
            elif result == "error":
                break

    async def _run_one_turn_with_local_asr(self) -> str:
        """Execute a single conversation turn.

        Returns:
            "continue" - turn completed, loop to next
            "exit"     - user said an exit keyword
            "timeout"  - no speech detected within timeout
            "error"    - unrecoverable error
        """
        vad = get_vad()
        if not vad:
            logger.error("VAD not available", module=self.LOG_MODULE)
            return "error"

        # 1. Obtain user utterance (One-Shot initial text OR live VAD + ASR)
        speech_bytes: bytes | None = None
        adopted_spec: dict | None = None
        upstream_ms: float = 0.0
        self._last_speech_end_monotonic = 0.0
        if self._pending_initial_text:
            text = self._pending_initial_text
            self._pending_initial_text = None
            logger.user_speech(text, module=self.LOG_MODULE)
        else:
            prefix = self._pending_speech_prefix
            self._pending_speech_prefix = None

            from core.services.audio.asr.doubao_stream import DoubaoStreamingASR

            session_key = getattr(self.backend, "_session_key", None) or "default"
            if getattr(self.backend, "_l2_mode", "") == "external_hub":
                from core.services.external_hub import ExternalHubClient

                dialog_ctx = await ExternalHubClient.get_recent_dialog_context(session_key, limit=4)
            else:
                from core.services.llm.ocg import OCGClient

                dialog_ctx = OCGClient.get_recent_dialog_context(session_key, limit=4)
            asr_session = DoubaoStreamingASR.create_session(dialog_ctx=dialog_ctx)
            asr_started_ref = [False]

            speech_bytes = await self._wait_for_speech(
                vad,
                initial_prefix=prefix,
                asr_session=asr_session,
                asr_started_ref=asr_started_ref,
            )
            if speech_bytes is None:
                if asr_session is not None:
                    await asr_session.abort()
                await self._discard_speculative_bundle()
                return "timeout"

            logger.debug(
                f"Got speech buffer: {len(speech_bytes)} bytes",
                module=self.LOG_MODULE,
            )

            # Adopt single-branch speculative prefill ONLY if generation matches AND no
            # new speech arrived after the snapshot (eliminates stale half-utterance race).
            if self._spec_bundle is not None:
                cand = self._spec_bundle
                self._spec_bundle = None
                pcm_delta = len(speech_bytes) - int(cand.get("pcm_len", 0))
                if (
                    cand.get("generation") == self._speech_generation
                    and 0 <= pcm_delta <= 22000
                ):
                    adopted_spec = cand
                    text = adopted_spec["text"]
                    if asr_session is not None:
                        await asr_session.abort()
                    logger.info(
                        f"🚀 命中单分支微抢跑 (提前 {int((time.monotonic() - adopted_spec['started_at']) * 1000)}ms)",
                        module=self.LOG_MODULE,
                    )
                    logger.user_speech(text, module=self.LOG_MODULE)
                else:
                    await self._cancel_spec_bundle(cand)
            if adopted_spec is None:
                # 2. Primary ASR: Doubao Seed-ASR 2.0 streaming (direct CN WS,
                #    auto-fallback to local Sherpa-ONNX Paraformer on error/offline).
                text: str | None = None
                if asr_session is not None:
                    if not asr_started_ref[0]:
                        asr_session.start()
                        asr_session.feed_pcm(speech_bytes)
                    text = await asr_session.finish(timeout=8.0)

                if text is None:
                    from core.services.audio.asr import ASRService

                    text = await asyncio.to_thread(ASRService.asr, speech_bytes, 16000)

                if not text:
                    logger.debug("ASR empty, retrying", module=self.LOG_MODULE)
                    return "continue"
                if self._last_speech_end_monotonic > 0.0:
                    upstream_ms = max(
                        0.0,
                        min(4000.0, (time.monotonic() - self._last_speech_end_monotonic) * 1000.0),
                    )
                logger.user_speech(text, module=self.LOG_MODULE)

        # Compute smooth session-continuous acoustic envelope from user voice + Hub WorldState
        if adopted_spec is not None:
            turn_prosody = adopted_spec["prosody"]
        else:
            turn_aec_gain = 1.0
            if self._turn_aec_gains:
                gains_sorted = sorted(self._turn_aec_gains)
                turn_aec_gain = float(gains_sorted[len(gains_sorted) // 2])
            conv_gain = float(getattr(vad, "conversation_gain", 1.0) or 1.0)
            turn_prosody = self._prosody_tracker.begin_turn(
                speech_bytes,
                text,
                _get_live_room_atmosphere(),
                aec_gain=turn_aec_gain,
                conv_gain=conv_gain,
            )
        if turn_prosody:
            logger.info(
                f"🎵 声学趋同: mode={turn_prosody['mode']}, "
                f"rms={turn_prosody.get('user_rms')}, phys={turn_prosody.get('physical_rms')}, "
                f"speed={turn_prosody['speed']}, vol={turn_prosody['volume']}",
                module=self.LOG_MODULE,
            )

        # 3. Check exit keywords
        for kw in self.exit_keywords:
            if kw in text:
                if adopted_spec is not None:
                    await self._cancel_spec_bundle(adopted_spec)
                logger.info(f"Exit keyword: {kw}", module=self.LOG_MODULE)
                return "exit"

        barge_in = self._barge_in_enabled()

        # 3.5 L0 audio-floor interrupt interception (when Hub is active, volume flows through Hub ControlPlane)
        if bool(self.config.get_app_config("l0.enabled", True)):
            from core.services.external_hub import ExternalHubClient
            from core.services.l0_router import execute_l0_action, match_l0_command

            l0_action = match_l0_command(
                text,
                include_volume=not ExternalHubClient.is_configured(),
            )
            if l0_action is not None:
                if adopted_spec is not None:
                    await self._cancel_spec_bundle(adopted_spec)
                l0_reply = await execute_l0_action(l0_action, get_speaker())
                if l0_reply:
                    if not barge_in:
                        await self._stop_recording()
                    await self._play_tts(l0_reply)
                    await self._play_notify()
                    if not barge_in:
                        await self._start_recording()
                return "continue"

        # 4. Send to L1 (HA local intent) -> L2 (OCG streaming LLM / HA Agent).
        #    When OCG streams clauses via `on_sentence`, Doubao TTS starts speaking
        #    on the very first clause while later clauses are still generating!
        if adopted_spec is not None:
            sentence_queue = adopted_spec["sentence_queue"]
            first_chunk_ready = adopted_spec["first_chunk_ready"]
            streamed_flag = adopted_spec["streamed_flag"]
            llm_task = adopted_spec["llm_task"]
            turn_state = adopted_spec
        else:
            sentence_queue = asyncio.Queue()
            first_chunk_ready = asyncio.Event()
            streamed_flag = [False]
            turn_state: dict = {"prosody": turn_prosody, "bidi_session": None}

            def _on_sentence(chunk) -> None:
                if isinstance(chunk, str):
                    cleaned = chunk.strip()
                    if not cleaned:
                        return
                    streamed_flag[0] = True
                    sentence_queue.put_nowait(cleaned)
                    first_chunk_ready.set()
                    return
                if chunk is not None:
                    streamed_flag[0] = True
                    sentence_queue.put_nowait(chunk)
                    first_chunk_ready.set()

            sig_params = inspect.signature(self.backend.send_with_status).parameters
            supports_streaming = (
                "on_sentence" in sig_params
                and not self.uses_xiaoai_asr()
                and self.backend.get_tts_speaker_for_session_key()
                != getattr(self.backend, "XIAOAI_TTS_SPEAKER", "xiaoai")
            )
            supports_mood = "on_mood" in sig_params
            supports_upstream = "upstream_ms" in sig_params
            on_mood_cb = self._make_mood_updater(turn_state, streamed_flag, supports_streaming)

            async def _run_backend():
                try:
                    kw: dict = {}
                    if supports_streaming:
                        kw["on_sentence"] = _on_sentence
                    if supports_streaming and supports_mood:
                        kw["on_mood"] = on_mood_cb
                    if supports_upstream and upstream_ms > 0.0:
                        kw["upstream_ms"] = upstream_ms
                    return await self.backend.send_with_status(text, **kw)
                finally:
                    sentence_queue.put_nowait(None)
                    first_chunk_ready.set()

            llm_task = asyncio.create_task(_run_backend())
            # Pre-warm Doubao TTS 3.0 bidirectional WebSocket IN PARALLEL with LLM TTFT!
            if supports_streaming and hasattr(self.backend, "build_bidi_tts_session"):
                bs = self.backend.build_bidi_tts_session(prosody=turn_state["prosody"])
                if bs is not None:
                    bs.start_warmup()
                    turn_state["bidi_session"] = bs

        if not barge_in:
            await self._stop_recording()
        await self._play_send_sound(wait=False)

        # Wait until EITHER the 1st streamed clause arrives OR the backend finishes (e.g. L1 hit / error)
        await first_chunk_ready.wait()
        bidi_session = turn_state.get("bidi_session")
        turn_prosody = turn_state.get("prosody")

        if streamed_flag[0]:
            spoken_chunks: list[str] = []
            reply_progress = ReplyProgress(sample_rate=24000)
            interrupted = await self._play_tts_stream(
                sentence_queue,
                producer_task=llm_task,
                bidi_session=bidi_session,
                prosody=turn_prosody,
                spoken_chunks=spoken_chunks,
                reply_progress=reply_progress,
            )
            continue_conv = True
            if not llm_task.done():
                if interrupted:
                    llm_task.cancel()
                try:
                    _resp, continue_conv = await llm_task
                except (asyncio.CancelledError, Exception):
                    continue_conv = True
            else:
                try:
                    _resp, continue_conv = llm_task.result()
                except (asyncio.CancelledError, Exception):
                    continue_conv = True
            if interrupted:
                try:
                    heard_text = "".join(spoken_chunks)
                    sess_key = getattr(self.backend, "_session_key", None) or "default"
                    if getattr(self.backend, "_l2_mode", "") == "external_hub":
                        from core.services.external_hub import ExternalHubClient

                        self._spawn_bg(
                            ExternalHubClient.record_interrupted_turn(
                                sess_key, text, heard_text
                            )
                        )
                    else:
                        from core.services.llm.ocg import OCGClient

                        OCGClient.record_interrupted_turn(
                            sess_key,
                            text,
                            heard_text,
                        )
                except Exception:
                    pass
            self._prosody_tracker.commit_turn(turn_prosody)
            if not interrupted and not continue_conv:
                if not barge_in:
                    await self._start_recording()
                logger.info(
                    "🌙 对话自然结束，回复后静默收麦",
                    module=self.LOG_MODULE,
                )
                return "silent_exit"
            if not interrupted:
                await self._play_notify()
            if not barge_in:
                await self._start_recording()
            logger.debug("Ready to listen", module=self.LOG_MODULE)
            logger.debug(
                f"HA continue_conversation={continue_conv}",
                module=self.LOG_MODULE,
            )
            return "continue"

        if bidi_session is not None:
            await bidi_session.abort()

        response, continue_conv = await llm_task
        if response is None:
            await self._handle_empty_response()
            if not barge_in:
                await self._start_recording()
            return "continue"

        # First-class non-speaking TurnAction (SILENCE / LISTEN / BACKCHANNEL):
        # zero TTS, zero error chime, keep floor open seamlessly.
        turn_act = str(getattr(self.backend, "last_turn_action", "speak") or "speak").strip().lower()
        if not str(response).strip() and turn_act in ("silence", "listen", "backchannel"):
            ext_t = getattr(self.backend, "last_extend_timeout_s", None)
            if turn_act == "listen" and ext_t:
                self._next_turn_timeout = max(3, int(ext_t))
            logger.info(
                f"🤫 Duplex TurnAction={turn_act.upper()} (0 audio, keep listening"
                f"{f', timeout={self._next_turn_timeout}s' if turn_act == 'listen' and ext_t else ''})",
                module=self.LOG_MODULE,
            )
            if not barge_in:
                await self._start_recording()
            return "continue"

        # 5. Non-streamed reply (e.g. L1 local intent hit or XiaoAI TTS) → Play TTS.
        if (
            self.uses_xiaoai_asr()
            or self.backend.get_tts_speaker_for_session_key()
            == getattr(self.backend, "XIAOAI_TTS_SPEAKER", "xiaoai")
        ):
            await self._stop_xiaoai_native_listening()

        interrupted = await self._play_tts(str(response), prosody=turn_prosody)
        self._prosody_tracker.commit_turn(turn_prosody)
        if not interrupted and not continue_conv:
            if not barge_in:
                await self._start_recording()
            logger.info(
                "🌙 对话自然结束，回复后静默收麦",
                module=self.LOG_MODULE,
            )
            return "silent_exit"
        if not interrupted:
            await self._play_notify()
        if not barge_in:
            await self._start_recording()
        logger.debug("Ready to listen", module=self.LOG_MODULE)

        # Keep listening after every reply so the user can ask the next
        # question without re-waking. The conversation ends on an exit
        # keyword, a silence timeout, or a "小爱同学" interrupt.
        logger.debug(
            f"HA continue_conversation={continue_conv}",
            module=self.LOG_MODULE,
        )
        return "continue"

    async def _run_one_turn_with_xiaoai_asr(self) -> str:
        """Execute a single conversation turn using XiaoAI native ASR."""
        text = await self._wait_for_xiaoai_asr_text()
        if text is None:
            logger.debug("XiaoAI native ASR turn timed out", module=self.LOG_MODULE)
            return "timeout"

        for kw in self.exit_keywords:
            if kw in text:
                logger.info(f"Exit keyword: {kw}", module=self.LOG_MODULE)
                return "exit"

        # rule_prompt is appended inside send_with_status().
        response, continue_conv = await self.backend.send_with_status(text)
        if response is None:
            await self._handle_empty_response()
            return "continue"

        await self._stop_recording()
        # Stop XiaoAI native listening so the on-device TTS channel is free.
        # The next round restores listening via _wait_for_xiaoai_asr_text().
        await self._stop_xiaoai_native_listening()
        await self._play_tts(str(response))
        await self._play_notify()
        await self._start_recording()
        logger.debug("Ready for next XiaoAI native ASR round", module=self.LOG_MODULE)

        # Keep listening after every reply so the user can ask the next
        # question without re-waking. The conversation ends on an exit
        # keyword, a silence timeout, or a "小爱同学" interrupt.
        logger.debug(
            f"HA continue_conversation={continue_conv}",
            module=self.LOG_MODULE,
        )
        return "continue"

    # ---- VAD integration ----

    async def _handle_empty_response(self) -> None:
        """HA 没有给出回复时，按失败原因给出不同提示。

        - ``request_failed``：请求根本没送到 HA（超时 / 连不上 / agent_id
          配置错误），指令一定没有执行，所以提示"连不上"而不是"再说一遍"。
        - ``no_speech``：HA 返回 200 但没有语音文本（例如云端模型已经执行
          了动作却没说话）。这种情况**不能**自动重发，否则开关类指令会被
          执行两次。
        """
        speaker = get_speaker()
        if getattr(self.backend, "last_error_kind", None) == "request_failed":
            logger.error(
                f"{self.BACKEND_NAME} 请求失败，本条指令未送达 "
                "（详见上面的 HA 错误日志）",
                module=self.LOG_MODULE,
            )
            await self._play_tts("刚刚信号断了一下，你再说一遍呀")
            return

        logger.warning(
            f"No response from {self.BACKEND_NAME} "
            "(指令可能已执行，请确认设备状态后再让用户重说)",
            module=self.LOG_MODULE,
        )
        await self._play_tts("刚刚没反应过来，你再说一遍呀")

    async def _cancel_spec_bundle(self, bundle: dict | None) -> None:
        if not bundle:
            return
        task = bundle.get("llm_task")
        if task is not None and not task.done():
            task.cancel()
        bidi = bundle.get("bidi_session")
        if bidi is not None:
            try:
                await bidi.abort()
            except Exception:
                pass

    async def _discard_speculative_bundle(self) -> None:
        bundle = self._spec_bundle
        self._spec_bundle = None
        if bundle is not None:
            await self._cancel_spec_bundle(bundle)

    def _launch_speculative_prefill(self, pcm_snapshot: bytes, generation: int) -> None:
        """Single-branch conservative OCG prefill (max 1 in-flight request, generation-guarded)."""
        if os.environ.get("SPECULATIVE_PREFILL_ENABLED", "1").strip().lower() in (
            "0",
            "false",
            "no",
            "off",
        ):
            return
        if (
            self._spec_bundle is not None
            or self._loop is None
            or generation != self._speech_generation
        ):
            return
        try:
            from core.ha import looks_like_home_intent
            from core.services.audio.asr import ASRService
            from core.services.audio.asr.doubao_stream import doubao_asr_enabled
            from core.services.l0_router import match_l0_command

            # When Doubao Streaming ASR 2.0 is primary, skip local-Paraformer speculative
            # prefill so lower-accuracy local ASR text never races into OCG.
            if doubao_asr_enabled():
                return

            text = ASRService.asr(pcm_snapshot, sample_rate=16000)
            if generation != self._speech_generation:
                return
            if not text or len(text) < 2:
                return
            if any(kw in text for kw in self.exit_keywords):
                return
            if match_l0_command(text) is not None or looks_like_home_intent(text):
                # Never speculatively execute side-effecting device or speaker commands
                return
            prosody = _compute_utterance_prosody(
                pcm_snapshot, text, _get_live_room_atmosphere()
            )
        except Exception:
            return

        def _start_on_loop():
            if (
                self._spec_bundle is not None
                or not self.active
                or generation != self._speech_generation
            ):
                return
            sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
            first_chunk_ready = asyncio.Event()
            streamed_flag = [False]

            def _on_sentence(chunk) -> None:
                if isinstance(chunk, str):
                    cleaned = chunk.strip()
                    if not cleaned:
                        return
                    streamed_flag[0] = True
                    sentence_queue.put_nowait(cleaned)
                    first_chunk_ready.set()
                    return
                if chunk is not None:
                    streamed_flag[0] = True
                    sentence_queue.put_nowait(chunk)
                    first_chunk_ready.set()

            sig_params = inspect.signature(self.backend.send_with_status).parameters
            supports_streaming = (
                "on_sentence" in sig_params
                and not self.uses_xiaoai_asr()
                and self.backend.get_tts_speaker_for_session_key()
                != getattr(self.backend, "XIAOAI_TTS_SPEAKER", "xiaoai")
            )
            supports_mood = "on_mood" in sig_params
            spec_bundle: dict = {
                "text": text,
                "prosody": prosody,
                "sentence_queue": sentence_queue,
                "first_chunk_ready": first_chunk_ready,
                "streamed_flag": streamed_flag,
                "llm_task": None,
                "bidi_session": None,
                "started_at": time.monotonic(),
                "generation": generation,
                "pcm_len": len(pcm_snapshot),
            }
            on_mood_cb = self._make_mood_updater(spec_bundle, streamed_flag, supports_streaming)

            async def _run_backend():
                try:
                    if supports_streaming and supports_mood:
                        return await self.backend.send_with_status(
                            text, on_sentence=_on_sentence, on_mood=on_mood_cb
                        )
                    if supports_streaming:
                        return await self.backend.send_with_status(
                            text, on_sentence=_on_sentence
                        )
                    return await self.backend.send_with_status(text)
                finally:
                    sentence_queue.put_nowait(None)
                    first_chunk_ready.set()

            spec_bundle["llm_task"] = asyncio.create_task(_run_backend())
            if supports_streaming and hasattr(self.backend, "build_bidi_tts_session"):
                bs = self.backend.build_bidi_tts_session(prosody=spec_bundle["prosody"])
                if bs is not None:
                    bs.start_warmup()
                    spec_bundle["bidi_session"] = bs

            self._spec_bundle = spec_bundle

        self._loop.call_soon_threadsafe(_start_on_loop)

    async def _wait_for_speech(
        self,
        vad,
        initial_prefix: bytes | None = None,
        asr_session=None,
        asr_started_ref: list[bool] | None = None,
    ) -> bytes | None:
        """Use VAD to detect speech and collect the complete utterance.

        The mic is re-opened right after the reply/notify sound, so a short
        settle window absorbs any residual speaker echo before real speech
        capture starts. Speech that begins during the settle window is NOT
        dropped: it is buffered and handed over to capture, so a quick
        follow-up question is heard from its first word.

        Follows the same two-step pattern as the KWS wakeup session:
          1. settle ("silence" target) → absorb echo, keep early speech
          2. resume("speech") → wait for on_speech (voice detected)
          3. resume("silence") → keep recording → wait for on_silence

        The audio stream is tapped between step 2 and 3 to capture the
        full utterance that the VAD does not provide by itself.

        Returns:
            PCM bytes of captured speech, or None on timeout.
        """
        from core.wakeup_session import EventManager

        settle = max(0.0, float(self._cfg("listen_settle_seconds", 0.3) or 0))
        override_timeout = getattr(self, "_next_turn_timeout", None)
        self._next_turn_timeout = None
        idle_timeout = max(1.0, float(override_timeout if override_timeout is not None else self.timeout))
        # Active speech safety ceiling defaults to 300s (5 min): plenty for multi-minute
        # monologues while still bounding runaway continuous room noise (0 = unbounded).
        max_speech_seconds = float(self._cfg("max_speech_seconds", 300.0) or 0.0)

        self._vad_future = self._loop.create_future()
        speech_started_event = asyncio.Event()
        recording_frames: list[bytes] = []
        self._turn_aec_gains = []
        is_recording = False
        # Silence events during the settle window are expected (room echo
        # fading) and must not be treated as the end of an utterance.
        armed = settle <= 0

        original_on_speech = EventManager.on_speech
        original_on_silence = EventManager.on_silence

        def _push_asr_chunk(pcm_chunk: bytes) -> None:
            if asr_session is None or not pcm_chunk or self._loop is None:
                return

            def _enqueue() -> None:
                if asr_started_ref is not None and not asr_started_ref[0]:
                    asr_started_ref[0] = True
                    asr_session.start()
                elif asr_started_ref is None:
                    asr_session.start()
                asr_session.feed_pcm(pcm_chunk)

            self._loop.call_soon_threadsafe(_enqueue)

        def _on_speech_hook(speech_buffer: bytes):
            """Voice detected — save initial buffer, start recording, wait for silence."""
            nonlocal is_recording, armed
            armed = True
            self._last_speech_end_monotonic = time.monotonic()
            recording_frames.append(speech_buffer)
            is_recording = True
            if self._loop is not None:
                self._loop.call_soon_threadsafe(speech_started_event.set)
            _push_asr_chunk(speech_buffer)
            logger.debug(
                f"VAD speech detected, buffer size: {len(speech_buffer)}",
                module=self.LOG_MODULE,
            )
            # Now wait for silence to know user stopped speaking
            vad.resume("silence")

        def _on_silence_hook():
            """Silence detected — stop recording and resolve (only when armed)."""
            nonlocal is_recording
            if not armed:
                return
            is_recording = False
            logger.debug("VAD detected silence, stop recording", module=self.LOG_MODULE)
            if self._vad_future and not self._vad_future.done():
                self._loop.call_soon_threadsafe(
                    self._vad_future.set_result, b"".join(recording_frames)
                )

        # Tap into VAD's audio stream to record frames while waiting for silence,
        # and run Pipecat Smart Turn v3.2 (~29ms ONNX) for dynamic 3-zone EoT!
        self._speech_generation += 1
        _orig_handle_speech = vad._handle_speech_frame
        _orig_handle_silence = vad._handle_silence_frame
        trailing_silence_frames = 0
        smart_turn_checked = False
        extra_patience_used = 0
        smart_turn_trigger_frames = 10  # 320ms @ 32ms/frame (avoids cutting mid-sentence breaths)
        smart_turn_ready = False
        try:
            from core.services.audio.smart_turn import SmartTurnDetector

            smart_turn_ready = SmartTurnDetector.is_available()
        except Exception:
            smart_turn_ready = False

        def _evaluate_smart_turn(pcm_snapshot: bytes, eval_gen: int) -> None:
            nonlocal is_recording, extra_patience_used, trailing_silence_frames, smart_turn_checked
            try:
                from core.services.audio.smart_turn import SmartTurnDetector

                prob = SmartTurnDetector.predict_pcm(pcm_snapshot)
                if (
                    prob is None
                    or not is_recording
                    or eval_gen != self._speech_generation
                    or trailing_silence_frames < smart_turn_trigger_frames
                ):
                    return
                if prob >= 0.80:
                    logger.info(
                        f"⚡ SmartTurn 判定说完 (prob={prob:.2f})",
                        module=self.LOG_MODULE,
                    )
                    is_recording = False
                    vad.pause()
                    if self._vad_future and not self._vad_future.done():
                        self._loop.call_soon_threadsafe(
                            self._vad_future.set_result, b"".join(recording_frames)
                        )
                elif prob >= 0.50:
                    logger.debug(
                        f"🚀 SmartTurn 边界态触发单分支微抢跑 (prob={prob:.2f})",
                        module=self.LOG_MODULE,
                    )
                    self._launch_speculative_prefill(pcm_snapshot, eval_gen)
                elif extra_patience_used < 2:
                    extra_patience_used += 1
                    # Properly reset VAD sample counter (NOT silence_frames list!)
                    # so user can pause mid-thought up to ~1.2s without getting cut off.
                    if hasattr(vad, "silence_count"):
                        vad.silence_count = 0
                    trailing_silence_frames = 0
                    smart_turn_checked = False
                    logger.info(
                        f"🧠 SmartTurn 检测到思考停顿 (prob={prob:.2f})，自动延长等待 ({extra_patience_used}/2)",
                        module=self.LOG_MODULE,
                    )
            except Exception as exc:
                logger.debug(f"SmartTurn eval skipped: {exc}", module=self.LOG_MODULE)

        def _recording_speech_frame(frames):
            nonlocal trailing_silence_frames, smart_turn_checked, extra_patience_used
            if is_recording:
                self._last_speech_end_monotonic = time.monotonic()
                try:
                    from core.xiaoai import XiaoAI

                    aec = getattr(XiaoAI, "aec", None)
                    if aec is not None and getattr(aec, "_mode", "mono") != "mono":
                        self._turn_aec_gains.append(float(getattr(aec, "gain", 1.0) or 1.0))
                except Exception:
                    pass
                raw = bytes(frames)
                recording_frames.append(raw)
                _push_asr_chunk(raw)
                if trailing_silence_frames > 0 or extra_patience_used > 0:
                    self._speech_generation += 1
                    trailing_silence_frames = 0
                    smart_turn_checked = False
                    extra_patience_used = 0
                    if self._spec_bundle is not None and self._loop is not None:
                        asyncio.run_coroutine_threadsafe(
                            self._discard_speculative_bundle(), self._loop
                        )
            _orig_handle_speech(frames)

        def _recording_silence_frame(frames):
            nonlocal trailing_silence_frames, smart_turn_checked
            if is_recording:
                raw = bytes(frames)
                recording_frames.append(raw)
                _push_asr_chunk(raw)
                trailing_silence_frames += 1
                if (
                    smart_turn_ready
                    and not smart_turn_checked
                    and trailing_silence_frames == smart_turn_trigger_frames
                ):
                    # SmartTurn v3.2 only inspects the trailing 8s; slice frames for O(1) cost
                    # even during multi-minute monologues.
                    pcm_snapshot = b"".join(recording_frames[-260:])
                    if len(pcm_snapshot) >= 15360:  # >= 480ms audio
                        smart_turn_checked = True
                        eval_gen = self._speech_generation
                        threading.Thread(
                            target=_evaluate_smart_turn,
                            args=(pcm_snapshot, eval_gen),
                            name="smart-turn-eval",
                            daemon=True,
                        ).start()
            _orig_handle_silence(frames)

        EventManager.on_speech = _on_speech_hook
        EventManager.on_silence = _on_silence_hook
        vad._handle_speech_frame = _recording_speech_frame
        vad._handle_silence_frame = _recording_silence_frame

        async def _await_recording_completion() -> bytes | None:
            """Wait naturally for EoT (unbounded by default; optional cap flushes instead of discarding)."""
            if max_speech_seconds <= 0:
                return await self._vad_future
            try:
                return await asyncio.wait_for(self._vad_future, timeout=max_speech_seconds)
            except asyncio.TimeoutError:
                vad.pause()
                captured = b"".join(recording_frames)
                if captured:
                    logger.info(
                        f"⏱️ 单轮讲话达到配置上限 {max_speech_seconds:.0f}s，提交已录音频识别 ({len(captured)} bytes)",
                        module=self.LOG_MODULE,
                    )
                    return captured
                return None

        try:
            if initial_prefix:
                # Continuing directly from a barge-in interruption: user is
                # already speaking, so immediately record with the full active
                # speech budget (never killed by idle_timeout!).
                armed = True
                is_recording = True
                speech_started_event.set()
                recording_frames.append(initial_prefix)
                _push_asr_chunk(initial_prefix)
                vad.resume("silence")
                return await _await_recording_completion()

            if settle > 0:
                # Phase 1: settle. Run the VAD in "silence" target so any
                # residual echo is absorbed without firing on_speech.
                vad.resume("silence")
                await asyncio.sleep(settle)
                # VAD buffers speech frames as a flat list of byte values
                # (speech_frames.extend(frames) with frames being bytes).
                settle_speech = bytes(vad.speech_frames)
                min_speech_bytes = (
                    2 * vad.sample_rate * vad.min_speech_duration // 1000
                )
                if len(settle_speech) >= min_speech_bytes:
                    # The user already started talking during the settle
                    # window — hand the buffered speech straight to capture
                    # instead of starting a fresh listening phase, so the
                    # first words are preserved.
                    armed = True
                    is_recording = True
                    speech_started_event.set()
                    recording_frames.append(settle_speech)
                    _push_asr_chunk(settle_speech)
                    vad.resume("silence")
                    return await _await_recording_completion()
                # Phase 2: normal speech capture (fresh start, stale audio
                # cleared by resume()).
                vad.resume("speech")
            else:
                vad.resume("speech")

            # Phase A: Idle listen wait (counts ONLY while waiting for user to start speaking).
            # Race against _vad_future in case a very brief utterance already resolved both hooks.
            start_waiter = asyncio.create_task(speech_started_event.wait())
            done, _pending = await asyncio.wait(
                {start_waiter, self._vad_future},
                timeout=idle_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not start_waiter.done():
                start_waiter.cancel()
                try:
                    await start_waiter
                except asyncio.CancelledError:
                    pass
            if not done:
                logger.info(
                    f"⏳ 连续对话空闲等待超时 ({idle_timeout:.0f}s 无开口)，准备收麦",
                    module=self.LOG_MODULE,
                )
                vad.pause()
                return None
            if self._vad_future.done():
                return self._vad_future.result()

            # Phase B: User is actively speaking — grant full active recording budget
            # independent of idle_timeout so long explanations/lists are never dropped!
            return await _await_recording_completion()

        except asyncio.TimeoutError:
            logger.info("⏳ VAD 等待超时，无语音输入", module=self.LOG_MODULE)
            vad.pause()
            return None

        finally:
            vad.pause()
            EventManager.on_speech = original_on_speech
            EventManager.on_silence = original_on_silence
            vad._handle_speech_frame = _orig_handle_speech
            vad._handle_silence_frame = _orig_handle_silence
            self._vad_future = None

    def _cancel_vad_future(self):
        """Cancel any pending VAD future."""
        if self._vad_future and not self._vad_future.done():
            self._loop.call_soon_threadsafe(self._vad_future.cancel)
        self._vad_future = None

    async def _wait_for_xiaoai_asr_text(self) -> str | None:
        """Wake XiaoAI and wait for a final native ASR result."""
        speaker = get_speaker()
        if not speaker:
            logger.error("Speaker not available", module=self.LOG_MODULE)
            return None

        deadline = self._loop.time() + self.timeout
        while self.active:
            remaining = deadline - self._loop.time()
            if remaining <= 0:
                logger.info("XiaoAI native ASR hit outer wait timeout", module=self.LOG_MODULE)
                return None

            self._xiaoai_asr_future = self._loop.create_future()
            try:
                wait_seconds = max(0.1, remaining)
                logger.debug(
                    f"Triggering XiaoAI native ASR, waiting up to {wait_seconds:.1f}s",
                    module=self.LOG_MODULE,
                )
                await speaker.wake_up(awake=True, silent=True)
                result = await asyncio.wait_for(
                    self._xiaoai_asr_future,
                    timeout=wait_seconds,
                )
                if result == self.XIAOAI_ASR_TIMEOUT:
                    logger.debug(
                        "XiaoAI native ASR ended without speech (native timeout), retrying",
                        module=self.LOG_MODULE,
                    )
                    continue
                return result
            except asyncio.TimeoutError:
                logger.info("XiaoAI native ASR hit outer wait timeout", module=self.LOG_MODULE)
                return None
            finally:
                self._xiaoai_asr_future = None

        return None

    def consume_xiaoai_recognize_result(
        self,
        dialog_id: str,
        text: str,
        is_final,
        is_vad_begin,
    ) -> bool:
        """Consume XiaoAI native ASR events while the backend is waiting."""
        if not (
            self.active
            and self.uses_xiaoai_asr()
            and self._xiaoai_asr_future
        ):
            return False

        normalized_text = text.strip() if isinstance(text, str) else ""
        if not is_final:
            logger.debug(
                f"Ignoring partial XiaoAI ASR result: {normalized_text}",
                module=self.LOG_MODULE,
            )
            return True

        # Silent wakeup may emit an empty final marker before real speech starts.
        if not normalized_text and is_vad_begin is False:
            logger.debug("Ignoring XiaoAI wake marker for native ASR", module=self.LOG_MODULE)
            return True

        if normalized_text:
            logger.debug(f"XiaoAI native ASR recognized: {normalized_text}", module=self.LOG_MODULE)
            self._resolve_xiaoai_asr_future(normalized_text)
            return True

        logger.debug(
            "XiaoAI native ASR received empty final result",
            module=self.LOG_MODULE,
        )
        self._resolve_xiaoai_asr_future(self.XIAOAI_ASR_TIMEOUT)
        return True

    def _resolve_xiaoai_asr_future(self, text: str):
        """Resolve the pending XiaoAI ASR future on the owner loop."""
        if self._xiaoai_asr_future and not self._xiaoai_asr_future.done():
            self._loop.call_soon_threadsafe(self._xiaoai_asr_future.set_result, text)

    def _cancel_xiaoai_asr_future(self):
        """Cancel any pending XiaoAI ASR future."""
        if self._xiaoai_asr_future and not self._xiaoai_asr_future.done():
            self._loop.call_soon_threadsafe(self._xiaoai_asr_future.cancel)
        self._xiaoai_asr_future = None

    async def _stop_xiaoai_native_listening(self):
        """Exit XiaoAI native listening before playing the goodbye prompt."""
        speaker = get_speaker()
        if not speaker:
            return
        try:
            await speaker.stop_device_audio()
            await speaker.wake_up(awake=False)
            # Give the on-device TTS service a moment to become ready.
            await asyncio.sleep(0.5)
        except Exception as exc:
            logger.debug(
                f"Failed to stop XiaoAI native listening: {exc}",
                module=self.LOG_MODULE,
            )

    # ---- Recording control (physical mute/unmute via remote arecord) ----

    async def _stop_recording(self):
        """Kill the remote arecord process so the mic doesn't pick up TTS."""
        try:
            await open_xiaoai_server.stop_recording()
            logger.debug("Recording stopped", module=self.LOG_MODULE)
        except Exception as exc:
            logger.debug(f"stop_recording error: {exc}", module=self.LOG_MODULE)

    async def _start_recording(self):
        """Restart the remote arecord process to resume mic input."""
        try:
            await open_xiaoai_server.start_recording()
            logger.debug("Recording started", module=self.LOG_MODULE)
        except Exception as exc:
            logger.debug(f"start_recording error: {exc}", module=self.LOG_MODULE)

    # ---- TTS ----

    def _make_mood_updater(
        self,
        state_box: dict,
        streamed_flag: list[bool],
        supports_streaming: bool,
    ):
        """Apply dynamic Hub System One TTS 3.0 emotion instructions before the 1st clause.

        Delegates to SessionProsodyTracker so physical acoustic envelope (`volume`/`speed`) and
        multi-turn gentle continuity are cleanly preserved while semantic emotion stays rich.
        Swaps the pre-warmed Doubao Bidi WS asynchronously while LLM TTFT runs (0ms TTFA cost).
        """
        tracker = getattr(self, "_prosody_tracker", None) or SessionProsodyTracker()

        def _on_mood(mood: str, instructions: list[str]) -> None:
            if streamed_flag[0] or not instructions:
                return
            old_prosody = state_box.get("prosody") or {}
            old_ins = list(old_prosody.get("instructions") or [])
            merged = tracker.apply_semantic_mood(old_prosody, mood, list(instructions))
            if not merged:
                return
            state_box["prosody"] = merged
            new_ins = list(merged.get("instructions") or [])
            logger.info(
                f"🎭 动态语义语气: mood={mood} -> instructions={new_ins} (vol={merged.get('volume', 1.0):.2f}, speed={merged.get('speed', 1.0):.2f})",
                module=self.LOG_MODULE,
            )
            if supports_streaming and hasattr(self.backend, "build_bidi_tts_session"):
                old_bs = state_box.get("bidi_session")
                if old_bs is not None and getattr(old_bs, "instructions", None) == new_ins:
                    return
                if old_bs is not None and new_ins == old_ins:
                    return
                new_bs = self.backend.build_bidi_tts_session(prosody=merged)
                if new_bs is not None:
                    new_bs.start_warmup()
                    state_box["bidi_session"] = new_bs
                    if old_bs is not None:
                        try:
                            self._spawn_bg(old_bs.abort())
                        except Exception:
                            pass
        return _on_mood

    async def _play_tts(self, text: str, prosody: dict | None = None) -> bool:
        """Play a single text utterance via TTS (with real-time hardware AEC barge-in)."""
        q: asyncio.Queue[str | None] = asyncio.Queue()
        q.put_nowait(text)
        q.put_nowait(None)
        return await self._play_tts_stream(q, prosody=prosody)

    async def _play_tts_stream(
        self,
        sentence_queue: asyncio.Queue[str | None],
        producer_task: asyncio.Task | None = None,
        bidi_session=None,
        prosody: dict | None = None,
        spoken_chunks: list[str] | None = None,
        reply_progress: ReplyProgress | None = None,
        on_playback_started=None,
    ) -> bool:
        """Play a stream of sentences sequentially under one continuous barge-in session.

        Returns:
            True if playback was interrupted by user speech (barge-in),
            False if playback finished normally.
        """
        self._playback_token = open_xiaoai_server.begin_playback_session()
        barge_in = self._barge_in_enabled()
        barge_mode = self._barge_in_mode() if barge_in else "off"

        stop_monitor = threading.Event()
        barge_in_event = asyncio.Event()
        barge_in_state: dict[str, object] = {"triggered": False, "prefix": None}
        duck_gain_ref: list[float] = [1.0]
        # Unified single audio frame clock aligning input frames, overlap ring, and ReplyProgress
        duplex_clock = DuplexFrameClock(frame_ms=32, input_sample_rate=16000, output_sample_rate=24000)
        playback_started_at: list[float] = [0.0]

        def _mark_playback_started() -> None:
            if duplex_clock.mark_playback_started():
                playback_started_at[0] = time.monotonic()
                if on_playback_started is not None:
                    try:
                        on_playback_started()
                    except Exception:
                        pass

        monitor_thread: threading.Thread | None = None
        kws_ref = None

        if barge_in and barge_mode == "kws":
            from core.ref import get_kws

            self._kws_barge_in_event = barge_in_event
            kws_ref = get_kws()
            if kws_ref:
                if getattr(kws_ref, "stream", None):
                    kws_ref.stream.clear_input()
                kws_ref.resume()
        elif barge_in and barge_mode == "vad":
            barge_cfg = self.config.get_app_config("barge_in", {}) or {}
            vad_thr = float(barge_cfg.get("vad_threshold", 0.55))
            min_rms = float(barge_cfg.get("min_rms", 650.0))
            min_speech_ms = int(barge_cfg.get("min_speech_ms", 320))
            grace_ms = int(barge_cfg.get("grace_ms", 300))
            token_snapshot = self._playback_token
            loop_ref = self._loop

            def _monitor_barge_in():
                from core.services.audio.stream import MyAudio
                from core.services.audio.vad.silero import Silero
                from core.services.protocols.typing import AudioConfig

                # Isolated stateful VAD wrapper sharing ONNX session (zero cross-thread state race)
                isolated_vad = Silero.create_isolated_vad()
                audio = MyAudio.create()
                stream = audio.open(
                    format=AudioConfig.FORMAT,
                    channels=1,
                    rate=16000,
                    input=True,
                    frames_per_buffer=512,
                    start=True,
                )
                try:
                    isolated_vad.reset_states()
                    grace_s = grace_ms / 1000.0
                    from core.services.audio.asr import ASRService

                    floor_ctrl = FloorController(
                        transcribe_fn=ASRService.asr,
                        vad_threshold=vad_thr,
                        min_rms=min_rms,
                        duck_frames=max(5, min_speech_ms // 32),
                        asr_interval_frames=8,
                        silence_recover_frames=10,
                        max_duck_frames=45,
                        pre_roll_frames=12,
                        duck_gain=0.32,
                    )

                    while not stop_monitor.is_set():
                        frame = stream.read(512)
                        if len(frame) != 1024:
                            time.sleep(0.01)
                            continue
                        # Wait until speaker actually emits first PCM chunk + AEC3 transient grace window
                        t_start = playback_started_at[0]
                        if t_start == 0.0 or (time.monotonic() - t_start) < grace_s:
                            duplex_clock.tick_input_frame(frame, is_voiced=False)
                            continue

                        arr = np.frombuffer(frame, dtype=np.int16)
                        rms = float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)))
                        prob = isolated_vad(frame, 16000) or 0.0 if rms >= min_rms else 0.0
                        duplex_clock.tick_input_frame(
                            frame, is_voiced=(rms >= min_rms and prob >= vad_thr)
                        )
                        decision = floor_ctrl.feed_frame(frame, prob, rms)

                        if decision.action == "duck":
                            duck_gain_ref[0] = decision.gain
                            logger.info(
                                f"👂 检测到开口 (vad={prob:.2f}, rms={rms:.0f}, dur={decision.dur_ms}ms)，柔降播报音量等待语义确认",
                                module=self.LOG_MODULE,
                            )
                        elif decision.action == "recover":
                            duck_gain_ref[0] = 1.0
                            logger.info(
                                f"💬 语义门控判定为 {decision.reason} ({decision.text or '非语音'})，恢复原音量不断流",
                                module=self.LOG_MODULE,
                            )
                        elif decision.action == "commit":
                            duck_gain_ref[0] = 0.0
                            logger.info(
                                f"✋ 语义打断确认 ({decision.reason}, dur={decision.dur_ms}ms, text={decision.text!r})",
                                module=self.LOG_MODULE,
                            )
                            barge_in_state["triggered"] = True
                            barge_in_state["prefix"] = decision.prefix_pcm
                            if token_snapshot is not None:
                                open_xiaoai_server.stop_tts_playback(token_snapshot)
                            if loop_ref:
                                loop_ref.call_soon_threadsafe(barge_in_event.set)
                            break
                except Exception as exc:
                    logger.debug(f"Barge-in monitor error: {exc}", module=self.LOG_MODULE)
                finally:
                    duck_gain_ref[0] = 1.0
                    stream.close()
                    audio.terminate()

            monitor_thread = threading.Thread(
                target=_monitor_barge_in, name="barge-in-monitor", daemon=True
            )
            monitor_thread.start()

        last_played_text = ""
        progress = reply_progress or ReplyProgress(sample_rate=24000)

        def _record_sent_clause(chunk_text: str) -> None:
            if not chunk_text:
                return
            progress.add_sentence(chunk_text)
            if spoken_chunks is not None:
                spoken_chunks.append(chunk_text)

        def _finalize_interrupted_spoken() -> None:
            if spoken_chunks is None:
                return
            if bidi_session is not None:
                ws_bytes = int(getattr(bidi_session, "_ws_audio_bytes", 0) or 0)
                if ws_bytes > 0 and progress.pushed_seconds * progress.bytes_per_second < ws_bytes:
                    progress.add_audio_bytes(
                        ws_bytes - int(progress.pushed_seconds * progress.bytes_per_second)
                    )
            if duplex_clock.playback_started:
                played_s = duplex_clock.elapsed_since_playback_start()
                trimmed = progress.spoken_text(played_s)
                spoken_chunks[:] = [trimmed] if trimmed else []
            else:
                spoken_chunks.clear()

        async def _run_playback():
            nonlocal last_played_text
            speaker_voice = self.backend.get_tts_speaker_for_session_key()
            replay_chunks: list = []
            queue_eof_seen = False
            if bidi_session is not None:
                try:
                    used_bidi = await bidi_session.stream_to_player(
                        sentence_queue,
                        playback_token=self._playback_token,
                        barge_in_event=barge_in_event,
                        on_first_audio=_mark_playback_started,
                        on_chunk_sent=_record_sent_clause,
                        on_filler_pushed=progress.add_filler_bytes,
                        gain_provider=lambda: duck_gain_ref[0],
                    )
                    if used_bidi:
                        return
                    replay_chunks = list(getattr(bidi_session, "unplayed_chunks", []) or [])
                    queue_eof_seen = bool(getattr(bidi_session, "eof_seen", False))
                    logger.warning(
                        f"Doubao bidirectional WS TTS unavailable (replay={len(replay_chunks)}, eof={queue_eof_seen}), "
                        "falling back to per-clause HTTP TTS",
                        module=self.LOG_MODULE,
                    )
                except Exception as exc:
                    replay_chunks = list(getattr(bidi_session, "unplayed_chunks", []) or [])
                    queue_eof_seen = bool(getattr(bidi_session, "eof_seen", False))
                    logger.warning(
                        f"Doubao bidirectional WS TTS error ({exc}, replay={len(replay_chunks)}, eof={queue_eof_seen}), "
                        "falling back to HTTP TTS",
                        module=self.LOG_MODULE,
                    )
                    try:
                        await bidi_session.abort()
                    except Exception:
                        pass

            replay_idx = 0
            while True:
                if replay_idx < len(replay_chunks):
                    segment = replay_chunks[replay_idx]
                    replay_idx += 1
                elif queue_eof_seen:
                    break
                else:
                    segment = await sentence_queue.get()
                    if segment is None:
                        break
                if barge_in_state["triggered"]:
                    break
                from core.services.tts.doubao_bidi import (
                    CachedPcmChunk,
                    DynamicBridgeChunk,
                    filler_breathing_gap_bytes,
                )

                if isinstance(segment, CachedPcmChunk):
                    last_played_text = segment.text
                    gap_bytes = filler_breathing_gap_bytes(24000)
                    pcm_with_gap = segment.pcm + (b"\x00" * gap_bytes if gap_bytes > 0 else b"")
                    progress.add_filler_bytes(len(pcm_with_gap))
                    _mark_playback_started()
                    try:
                        await open_xiaoai_server.play_pcm(
                            pcm_with_gap,
                            sample_rate=24000,
                            playback_token=self._playback_token,
                        )
                    except Exception as exc:
                        logger.warning(f"Cached PCM filler fallback failed: {exc}", module=self.LOG_MODULE)
                    continue
                if isinstance(segment, DynamicBridgeChunk):
                    last_played_text = segment.text
                    _mark_playback_started()
                    br_t0 = time.monotonic()
                    ok_br = await self.backend.play_response_with_tts(
                        segment.text,
                        tts_speaker=speaker_voice,
                        playback_token=self._playback_token,
                        prosody=prosody,
                    )
                    if ok_br:
                        progress.add_filler_bytes(
                            int(max(0.1, time.monotonic() - br_t0) * progress.bytes_per_second)
                        )
                        gap_bytes = filler_breathing_gap_bytes(24000)
                        if gap_bytes > 0 and not barge_in_state["triggered"]:
                            progress.add_filler_bytes(gap_bytes)
                            try:
                                await open_xiaoai_server.play_pcm(
                                    b"\x00" * gap_bytes,
                                    sample_rate=24000,
                                    playback_token=self._playback_token,
                                )
                            except Exception:
                                pass
                    continue
                last_played_text = segment
                _record_sent_clause(segment)
                _mark_playback_started()
                seg_t0 = time.monotonic()
                ok = await self.backend.play_response_with_tts(
                    segment,
                    tts_speaker=speaker_voice,
                    playback_token=self._playback_token,
                    prosody=prosody,
                )
                if ok:
                    progress.add_audio_bytes(int(max(0.1, time.monotonic() - seg_t0) * progress.bytes_per_second))
                    progress.end_sentence()
                if not ok and not barge_in_state["triggered"]:
                    logger.warning(
                        "TTS playback reported failure, retrying once",
                        module=self.LOG_MODULE,
                    )
                    await asyncio.sleep(0.3)
                    ok = await self.backend.play_response_with_tts(
                        segment,
                        tts_speaker=speaker_voice,
                        playback_token=self._playback_token,
                        prosody=prosody,
                    )
                if not ok and not barge_in_state["triggered"]:
                    logger.error(
                        "TTS playback failed after retry",
                        module=self.LOG_MODULE,
                    )

        tts_task = asyncio.create_task(_run_playback())
        barge_waiter = asyncio.create_task(barge_in_event.wait()) if barge_in else None
        try:
            if barge_waiter is not None:
                done, _ = await asyncio.wait(
                    {tts_task, barge_waiter},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if barge_waiter in done and (
                    barge_in_state["triggered"] or barge_mode == "kws"
                ):
                    barge_in_state["triggered"] = True
                    if producer_task is not None and not producer_task.done():
                        producer_task.cancel()
                    try:
                        await open_xiaoai_server.stop_playing()
                    except Exception:
                        pass
                    if not tts_task.done():
                        tts_task.cancel()
                        try:
                            await tts_task
                        except (asyncio.CancelledError, Exception):
                            pass
                    if barge_in_state["prefix"]:
                        self._pending_speech_prefix = barge_in_state["prefix"]  # type: ignore[assignment]
                    _finalize_interrupted_spoken()
                    return True
                # Playback finished naturally: preserve any trailing overlap speech (~300-480ms tail)
                barge_waiter.cancel()
                try:
                    await barge_waiter
                except asyncio.CancelledError:
                    pass
                await tts_task
                if not self._pending_speech_prefix:
                    tail_pcm = duplex_clock.extract_tail_overlap_pcm()
                    if tail_pcm:
                        self._pending_speech_prefix = tail_pcm
                        logger.info(
                            f"🔗 捕获播报尾音重叠语音 ({len(tail_pcm) // 32}ms)，无损衔接至下一轮",
                            module=self.LOG_MODULE,
                        )
            else:
                await tts_task
            return False
        except Exception as exc:
            if barge_in_state["triggered"]:
                self._pending_speech_prefix = barge_in_state["prefix"]  # type: ignore[assignment]
                return True
            logger.error(
                f"TTS playback error: {exc}",
                module=self.LOG_MODULE,
            )
            speaker = get_speaker()
            if speaker and last_played_text:
                await speaker.play(text=last_played_text)
            return False
        finally:
            stop_monitor.set()
            self._kws_barge_in_event = None
            if kws_ref is not None:
                kws_ref.pause()
                if getattr(kws_ref, "stream", None):
                    kws_ref.stream.clear_input()
            if monitor_thread is not None:
                await asyncio.to_thread(monitor_thread.join, 0.5)
                try:
                    from core.services.audio.vad.silero import Silero

                    Silero.model.reset_states()
                except Exception:
                    pass
            if barge_waiter is not None and not barge_waiter.done():
                barge_waiter.cancel()
            self._playback_token = None

    async def _play_notify(self):
        """Play the listening-ready notification sound via PCM buffer."""
        if not _NOTIFY_PCM:
            return
        speaker = get_speaker()
        if speaker:
            try:
                await speaker.play(buffer=_NOTIFY_PCM)
                # Wait for playback to finish: PCM is int16 at 24000Hz
                duration = len(_NOTIFY_PCM) / (24000 * 2)
                await asyncio.sleep(duration)
            except Exception as exc:
                logger.debug(f"Notify sound error: {exc}", module=self.LOG_MODULE)

    async def _play_send_sound(self, wait: bool = True):
        """Play the send notification while waiting for backend response."""
        if not _SEND_PCM:
            return
        speaker = get_speaker()
        if speaker:
            try:
                await speaker.play(buffer=_SEND_PCM)
                if wait:
                    # 等待播放完成：PCM 为 int16，24000Hz
                    duration = len(_SEND_PCM) / (24000 * 2)
                    await asyncio.sleep(duration)
            except Exception as exc:
                logger.debug(f"Send sound error: {exc}", module=self.LOG_MODULE)

    async def _call_after_wakeup(self, reason: str = "timeout"):
        """Call the user-defined after_wakeup hook with exit reason ('timeout' or 'exit')."""
        after_wakeup = self.config.get_app_config("wakeup.after_wakeup")
        if after_wakeup:
            speaker = get_speaker()
            if speaker:
                try:
                    params = inspect.signature(after_wakeup).parameters
                    kwargs = {
                        "source": self.WAKEUP_SOURCE,
                        "session_key": self.backend._session_key,
                    }
                    if "reason" in params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in params.values()
                    ):
                        kwargs["reason"] = reason
                    await after_wakeup(speaker, **kwargs)
                except Exception as exc:
                    import traceback
                    logger.error(
                        f"after_wakeup hook error: {type(exc).__name__}: {exc}\n"
                        f"{traceback.format_exc()}",
                        module=self.LOG_MODULE,
                    )
