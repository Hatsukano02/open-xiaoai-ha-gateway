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

    async def _conversation_loop(self):
        """Run VAD -> ASR -> backend -> TTS turns until exit."""

        barge_in_init = self._barge_in_enabled()
        if self._pending_initial_text:
            # One-shot wakeup: skip initial beep and go straight to answering.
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
            if result in ("exit", "timeout"):
                if self.uses_xiaoai_asr():
                    await self._stop_xiaoai_native_listening()
                await self._call_after_wakeup(reason=result)
                # Fire-and-forget Hermes-style async memory distillation (0ms UX cost)
                try:
                    from core.services.llm.ocg import OCGClient

                    asyncio.create_task(
                        OCGClient.distill_session(
                            getattr(self.backend, "_session_key", None) or "default"
                        )
                    )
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
        if self._pending_initial_text:
            text = self._pending_initial_text
            self._pending_initial_text = None
            logger.user_speech(text, module=self.LOG_MODULE)
        else:
            prefix = self._pending_speech_prefix
            self._pending_speech_prefix = None
            speech_bytes = await self._wait_for_speech(vad, initial_prefix=prefix)
            if speech_bytes is None:
                return "timeout"

            logger.debug(
                f"Got speech buffer: {len(speech_bytes)} bytes",
                module=self.LOG_MODULE,
            )

            # 2. ASR: convert speech to text
            from core.services.audio.asr import ASRService

            text = ASRService.asr(speech_bytes, sample_rate=16000)
            if not text:
                logger.debug("ASR empty, retrying", module=self.LOG_MODULE)
                return "continue"
            logger.user_speech(text, module=self.LOG_MODULE)

        # 3. Check exit keywords
        for kw in self.exit_keywords:
            if kw in text:
                logger.info(f"Exit keyword: {kw}", module=self.LOG_MODULE)
                return "exit"

        barge_in = self._barge_in_enabled()

        # 3.5 L0 ultra-fast local speaker/media interception (< 10ms, offline capable)
        if bool(self.config.get_app_config("l0.enabled", True)):
            from core.services.l0_router import execute_l0_action, match_l0_command

            l0_action = match_l0_command(text)
            if l0_action is not None:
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
        #    on the very first clause (~1.4s) while later clauses are still generating!
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
        first_chunk_ready = asyncio.Event()
        streamed_any = False

        def _on_sentence(chunk: str) -> None:
            nonlocal streamed_any
            cleaned = (chunk or "").strip()
            if not cleaned:
                return
            streamed_any = True
            sentence_queue.put_nowait(cleaned)
            first_chunk_ready.set()

        supports_streaming = (
            "on_sentence" in inspect.signature(self.backend.send_with_status).parameters
            and not self.uses_xiaoai_asr()
            and self.backend.get_tts_speaker_for_session_key()
            != getattr(self.backend, "XIAOAI_TTS_SPEAKER", "xiaoai")
        )

        async def _run_backend():
            try:
                if supports_streaming:
                    return await self.backend.send_with_status(
                        text, on_sentence=_on_sentence
                    )
                return await self.backend.send_with_status(text)
            finally:
                sentence_queue.put_nowait(None)
                first_chunk_ready.set()

        llm_task = asyncio.create_task(_run_backend())
        if not barge_in:
            await self._stop_recording()
        await self._play_send_sound(wait=False)

        # Wait until EITHER the 1st streamed clause arrives OR the backend finishes (e.g. L1 hit / error)
        await first_chunk_ready.wait()

        if streamed_any:
            interrupted = await self._play_tts_stream(
                sentence_queue, producer_task=llm_task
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

        response, continue_conv = await llm_task
        if response is None:
            await self._handle_empty_response()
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

        interrupted = await self._play_tts(str(response))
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

    async def _wait_for_speech(
        self, vad, initial_prefix: bytes | None = None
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

        self._vad_future = self._loop.create_future()
        recording_frames: list[bytes] = []
        is_recording = False
        # Silence events during the settle window are expected (room echo
        # fading) and must not be treated as the end of an utterance.
        armed = settle <= 0

        original_on_speech = EventManager.on_speech
        original_on_silence = EventManager.on_silence

        def _on_speech_hook(speech_buffer: bytes):
            """Voice detected — save initial buffer, start recording, wait for silence."""
            nonlocal is_recording, armed
            armed = True
            recording_frames.append(speech_buffer)
            is_recording = True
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

        # Tap into VAD's audio stream to record frames while waiting for silence
        _orig_handle_speech = vad._handle_speech_frame
        _orig_handle_silence = vad._handle_silence_frame

        def _recording_speech_frame(frames):
            if is_recording:
                recording_frames.append(bytes(frames))
            _orig_handle_speech(frames)

        def _recording_silence_frame(frames):
            if is_recording:
                recording_frames.append(bytes(frames))
            _orig_handle_silence(frames)

        EventManager.on_speech = _on_speech_hook
        EventManager.on_silence = _on_silence_hook
        vad._handle_speech_frame = _recording_speech_frame
        vad._handle_silence_frame = _recording_silence_frame

        try:
            if initial_prefix:
                # Continuing directly from a barge-in interruption: user is
                # already speaking, so immediately record until silence.
                armed = True
                is_recording = True
                recording_frames.append(initial_prefix)
                vad.resume("silence")
                result = await asyncio.wait_for(
                    self._vad_future, timeout=self.timeout
                )
                return result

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
                    recording_frames.append(settle_speech)
                    vad.resume("silence")
                    result = await asyncio.wait_for(
                        self._vad_future, timeout=self.timeout
                    )
                    return result
                # Phase 2: normal speech capture (fresh start, stale audio
                # cleared by resume()).
                vad.resume("speech")
            else:
                vad.resume("speech")

            result = await asyncio.wait_for(self._vad_future, timeout=self.timeout)
            return result

        except asyncio.TimeoutError:
            logger.debug("VAD timeout, no speech detected", module=self.LOG_MODULE)
            vad.pause()
            return None

        finally:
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

    async def _play_tts(self, text: str) -> bool:
        """Play a single text utterance via TTS (with real-time hardware AEC barge-in)."""
        q: asyncio.Queue[str | None] = asyncio.Queue()
        q.put_nowait(text)
        q.put_nowait(None)
        return await self._play_tts_stream(q)

    async def _play_tts_stream(
        self,
        sentence_queue: asyncio.Queue[str | None],
        producer_task: asyncio.Task | None = None,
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
                    Silero.model.reset_states()
                    pre_buf: deque[bytes] = deque(maxlen=25)
                    started_at = time.monotonic()
                    grace_s = grace_ms / 1000.0
                    needed_frames = max(4, min_speech_ms // 32)
                    speech_hits = 0
                    miss_streak = 0

                    while not stop_monitor.is_set():
                        frame = stream.read(512)
                        if len(frame) != 1024:
                            time.sleep(0.01)
                            continue
                        pre_buf.append(frame)
                        if time.monotonic() - started_at < grace_s:
                            continue

                        arr = np.frombuffer(frame, dtype=np.int16)
                        rms = float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)))
                        if rms < min_rms:
                            miss_streak += 1
                            if miss_streak >= 2:
                                speech_hits = 0
                            continue

                        prob = Silero.vad(frame, 16000) or 0.0
                        if prob >= vad_thr:
                            speech_hits += 1
                            miss_streak = 0
                            if speech_hits >= needed_frames:
                                logger.info(
                                    f"✋ 检测到插话打断 (vad={prob:.2f}, rms={rms:.0f}, dur={speech_hits * 32}ms)",
                                    module=self.LOG_MODULE,
                                )
                                barge_in_state["triggered"] = True
                                barge_in_state["prefix"] = b"".join(pre_buf)
                                if token_snapshot is not None:
                                    open_xiaoai_server.stop_tts_playback(token_snapshot)
                                if loop_ref:
                                    loop_ref.call_soon_threadsafe(barge_in_event.set)
                                break
                        else:
                            miss_streak += 1
                            if miss_streak >= 2:
                                speech_hits = 0
                except Exception as exc:
                    logger.debug(f"Barge-in monitor error: {exc}", module=self.LOG_MODULE)
                finally:
                    stream.close()
                    audio.terminate()

            monitor_thread = threading.Thread(
                target=_monitor_barge_in, name="barge-in-monitor", daemon=True
            )
            monitor_thread.start()

        last_played_text = ""

        async def _run_playback():
            nonlocal last_played_text
            speaker_voice = self.backend.get_tts_speaker_for_session_key()
            while True:
                segment = await sentence_queue.get()
                if segment is None:
                    break
                if barge_in_state["triggered"]:
                    break
                last_played_text = segment
                ok = await self.backend.play_response_with_tts(
                    segment,
                    tts_speaker=speaker_voice,
                    playback_token=self._playback_token,
                )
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
                    return True
                # Playback finished naturally
                barge_waiter.cancel()
                try:
                    await barge_waiter
                except asyncio.CancelledError:
                    pass
                await tts_task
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
