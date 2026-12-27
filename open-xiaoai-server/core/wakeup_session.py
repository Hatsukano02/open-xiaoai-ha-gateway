"""Wakeup session manager.

Dispatches wakeup events (KWS keyword or XiaoAI native ASR) to the Home
Assistant continuous conversation controller.
"""

import asyncio
import re
import time

from core.ref import (
    get_app,
    get_kws,
    get_speaker,
)
from core.ha import HAManager
from core.utils.config import ConfigManager
from core.utils.logger import logger


class WakeupSessionManager:
    """Dispatches wakeup events to the HA conversation controller."""

    def __init__(self):
        self.config = ConfigManager.instance()
        self._ha_controller = None
        self._ha_task: asyncio.Task | None = None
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

    def is_ha_active(self) -> bool:
        """Return True while a custom-wakeword (HA / OCG) conversation is active."""
        return bool(self._ha_controller and self._ha_controller.is_active())

    def _get_loop(self):
        app = get_app()
        if app:
            return app.loop
        from core.xiaoai import XiaoAI
        return XiaoAI.async_loop

    async def _stop_device_playback(self, *, restart_recording: bool = True):
        """Stop all audio playback on the device and optionally restart recording."""
        aec_enabled = bool(self.config.get_app_config("audio_input.aec.enabled", False))
        speaker = get_speaker()
        if speaker:
            await speaker.stop_device_audio()
            extra = self.config.get_app_config("wakeup.extra_stop_command", "") or ""
            if extra:
                try:
                    await speaker.run_shell(extra)
                    logger.info(f"[Wakeup] Extra stop command executed: {extra[:80]}")
                except Exception as exc:
                    logger.debug(
                        f"[Wakeup] Extra stop command failed: {type(exc).__name__}: {exc}"
                    )
            if restart_recording and not aec_enabled:
                import open_xiaoai_server
                await open_xiaoai_server.start_recording()
            return

        import open_xiaoai_server
        await open_xiaoai_server.stop_playing()
        extra = self.config.get_app_config("wakeup.extra_stop_command", "") or ""
        if extra:
            try:
                speaker = get_speaker()
                if speaker:
                    await speaker.run_shell(extra)
                    logger.info(
                        f"[Wakeup] Extra stop command executed: {extra[:80]}"
                    )
            except Exception as exc:
                logger.debug(
                    f"[Wakeup] Extra stop command failed: {type(exc).__name__}: {exc}"
                )
        if restart_recording and not aec_enabled:
            await open_xiaoai_server.start_recording()

    def on_interrupt(self):
        """User said the XiaoAI wake word: interrupt active sessions."""
        logger.info("[Wakeup] XiaoAI wakeup - interrupting active sessions")

        loop = self._get_loop()

        # Stop the HA continuous conversation (cancels VAD + stops TTS stream)
        if self._ha_controller and self._ha_controller.is_active():
            self._ha_controller.stop()
        if self._ha_task and not self._ha_task.done():
            loop.call_soon_threadsafe(self._ha_task.cancel)

        asyncio.run_coroutine_threadsafe(self._stop_device_playback(), loop)

        from core.xiaoai import XiaoAI
        XiaoAI.stop_conversation()

    def on_speech(self, speech_buffer: bytes):
        """Called by VAD when speech is detected."""
        pass

    def on_silence(self):
        """Called by VAD when silence is detected."""
        pass

    def consume_xiaoai_asr_result(
        self,
        dialog_id: str,
        text: str,
        is_final,
        is_vad_begin,
    ) -> bool:
        """Route XiaoAI native ASR results to the active HA controller."""
        if self._ha_controller and self._ha_controller.is_active():
            return self._ha_controller.consume_xiaoai_recognize_result(
                dialog_id=dialog_id,
                text=text,
                is_final=is_final,
                is_vad_begin=is_vad_begin,
            )
        return False

    async def _probe_oneshot_utterance(self, wake_keyword: str) -> str | None:
        """Capture an immediate follow-up utterance right after KWS wakeup (One-Shot).

        If the user keeps speaking right after the wake word (e.g. "你好团子，明天广州下雨吗"),
        captures until silence and returns the cleaned utterance so we skip the wakeup greeting
        and answer in one breath. Returns None if the user pauses after the wake word.
        """
        oneshot_cfg = self.config.get_app_config("oneshot", {}) or {}
        if not bool(oneshot_cfg.get("enabled", True)):
            return None

        probe_ms = int(oneshot_cfg.get("probe_ms", 380))
        min_speech_ms = int(oneshot_cfg.get("min_speech_ms", 160))
        silence_ms = int(
            self.config.get_app_config("vad.min_silence_duration", 380) or 380
        )
        vad_threshold = float(oneshot_cfg.get("vad_threshold", 0.28))
        max_capture_s = float(oneshot_cfg.get("max_capture_seconds", 12.0))

        def _capture_sync() -> bytes | None:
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
                frame_ms = 32
                probe_frames = max(4, probe_ms // frame_ms)
                min_speech_frames = max(3, min_speech_ms // frame_ms)
                end_silence_frames = max(6, silence_ms // frame_ms)
                max_frames = int(max_capture_s * 1000 // frame_ms)

                pre_frames: list[bytes] = []
                speech_frames = 0
                speech_started = False
                silence_frames = 0
                captured: list[bytes] = []
                total_frames = 0
                deadline = time.monotonic() + (probe_ms / 1000.0) + 0.35

                while total_frames < max_frames:
                    if not speech_started and time.monotonic() > deadline:
                        return None
                    frame = stream.read(512)
                    if len(frame) != 1024:
                        time.sleep(0.008)
                        continue
                    total_frames += 1
                    prob = Silero.vad(frame, 16000) or 0.0
                    is_speech = prob >= vad_threshold

                    if not speech_started:
                        pre_frames.append(frame)
                        if len(pre_frames) > 12:
                            pre_frames.pop(0)
                        if is_speech:
                            speech_frames += 1
                            if speech_frames >= min_speech_frames:
                                speech_started = True
                                captured.extend(pre_frames)
                                silence_frames = 0
                        else:
                            speech_frames = 0
                            if total_frames >= probe_frames:
                                return None
                    else:
                        captured.append(frame)
                        if is_speech:
                            silence_frames = 0
                        else:
                            silence_frames += 1
                            if silence_frames >= end_silence_frames:
                                break
                return b"".join(captured) if speech_started and captured else None
            finally:
                stream.close()
                audio.terminate()

        pcm = await asyncio.to_thread(_capture_sync)
        if not pcm:
            return None

        from core.services.audio.asr import ASRService
        from core.services.audio.asr.doubao_stream import DoubaoStreamingASR

        raw_text = await DoubaoStreamingASR.transcribe_pcm(pcm, timeout=4.0)
        if raw_text is None:
            raw_text = await asyncio.to_thread(ASRService.asr, pcm, 16000)
        if not raw_text:
            return None
        cleaned = raw_text.strip()
        # Strip leading wake word / partial tail if duplicated in capture
        keywords = list(self.config.get_app_config("wakeup.keywords", []) or [])
        if wake_keyword and wake_keyword not in keywords:
            keywords.insert(0, wake_keyword)
        for kw in keywords:
            if kw and cleaned.startswith(kw):
                cleaned = cleaned[len(kw):].lstrip("，,。！？!?.、 ")
        # Also strip stray trailing single character of wake word (e.g. "子，...")
        if wake_keyword and len(wake_keyword) >= 2 and cleaned.startswith(wake_keyword[-1]):
            maybe = cleaned[1:].lstrip("，,。！？!?.、 ")
            if len(maybe) >= 2:
                cleaned = maybe
        stripped = re.sub(r"[，,。！？!?.、\s]+", "", cleaned)
        if len(stripped) < 2:
            return None
        logger.info(f"[Wakeup] ⚡ 一句话直达: {cleaned}", module="Wakeup")
        return cleaned

    async def wakeup(self, text, source):
        before_wakeup = self.config.get_app_config("wakeup.before_wakeup")
        kws = get_kws()
        logger.debug(f"[Wakeup] Received wakeup request from {source}: {text}")

        # Reset the routing key and start a fresh HA conversation on each wakeup,
        # so paths that don't call set_ha_agent_id() always use the default agent.
        #
        # 但**不能**在 HA 连续对话进行中重置：音箱原生 ASR 会在对话过程中
        # 照常上报识别结果（小爱自身的语音服务仍在跑），那些事件也会走到
        # 这里。若此时把路由切回默认 agent，后面几轮就会用错的 agent，并且
        # 按新的会话键找不到原来的 conversation_id —— 表现就是"多轮对话
        # 说到一半就丢上下文"。
        ha_conversation_active = self.is_ha_active()
        if ha_conversation_active and source == "kws":
            # Mid-TTS KWS barge-in: user shouted the wake word ("你好辰辰") while
            # the assistant was speaking. Immediately interrupt current TTS playback
            # and keep the conversation alive (with optional one-shot capture).
            logger.info(f"[Wakeup] ✋ 播报中被唤醒词打断: {text}", module="Wakeup")
            if kws:
                kws.pause()
            if self._ha_controller:
                await self._ha_controller.interrupt_tts()
            oneshot_text = None
            try:
                oneshot_text = await self._probe_oneshot_utterance(text)
            except Exception as exc:
                logger.debug(f"[Wakeup] Barge-in one-shot probe error: {exc}")
            if oneshot_text and self._ha_controller:
                self._ha_controller.enqueue_initial_text(oneshot_text)
            elif self._ha_controller:
                # User just said "你好辰辰" to stop speaking and wait for next sentence
                reply = self.config.get_app_config("wakeup.barge_in_reply", "") or ""
                if reply:
                    await HAManager.play_response_with_tts(reply)
            return

        if not ha_conversation_active:
            HAManager.reset_session()

        if kws:
            kws.pause()

        # Quietly abort any lingering native XiaoAI listening session so it cannot
        # hijack the user's command or reply with Xiaomi's native voice.
        if source == "kws":
            speaker = get_speaker()
            if speaker:
                try:
                    self._spawn_bg(speaker.abort_xiaoai())
                except Exception:
                    pass

        oneshot_text = None
        if source == "kws" and not ha_conversation_active:
            try:
                oneshot_text = await self._probe_oneshot_utterance(text)
            except Exception as exc:
                logger.debug(f"[Wakeup] One-shot probe error: {exc}")

        if oneshot_text:
            should_wakeup = "ha"
            await self.reset_all_sessions()
        else:
            # Stop any lingering prior playback BEFORE before_wakeup plays its reply,
            # so reset_all_sessions() never kills the freshly played wakeup reply
            # (nor kills & restarts arecord right as the user begins speaking!).
            if source == "kws" and not ha_conversation_active:
                from core.xiaoai import XiaoAI

                XiaoAI.stop_conversation()
            should_wakeup = await before_wakeup(
                get_speaker(),
                text,
                source,
                get_app(),
            )
            if should_wakeup is not None and source != "kws":
                await self.reset_all_sessions()

        if kws and should_wakeup != "ha":
            kws.resume()
        logger.info(f"[Wakeup] before_wakeup returned: {should_wakeup}")

        if should_wakeup == "ha":
            await self._start_ha_conversation(initial_text=oneshot_text)

    async def _start_ha_conversation(self, initial_text: str | None = None):
        """Start an HA / OCG continuous conversation session.

        Runs independently: VAD -> ASR -> L0/L1/L2 -> TTS.
        KWS is paused during the conversation and resumed when done.
        AirPlay 2 volume is ducked on enter and guaranteed to be restored on exit.
        """
        from core.ha_conversation import HAAssistConversationController
        from core.ref import get_vad

        kws = get_kws()
        vad = get_vad()
        speaker = get_speaker()
        airplay_cfg = self.config.get_app_config("airplay", {}) or {}
        duck_enabled = bool(airplay_cfg.get("duck_enabled", True))
        duck_percent = int(airplay_cfg.get("duck_percent", 20))
        restore_percent = int(airplay_cfg.get("restore_percent", 100))

        if kws:
            kws.pause()
            if getattr(kws, "stream", None):
                kws.stream.clear_input()
        if vad and getattr(vad, "stream", None):
            vad.stream.clear_input()

        if duck_enabled and speaker:
            try:
                await speaker.airplay_duck(duck_percent)
            except Exception as exc:
                logger.debug(f"[Wakeup] airplay_duck error: {exc}")

        try:
            self._ha_controller = HAAssistConversationController(
                initial_text=initial_text
            )
            self._ha_task = asyncio.create_task(self._ha_controller.start())
            await self._ha_task
        except asyncio.CancelledError:
            pass  # interrupted cleanly by on_interrupt
        except Exception as exc:
            logger.error(
                f"[Wakeup] HA conversation failed: {type(exc).__name__}: {exc}",
                module="Wakeup",
            )
        finally:
            self._ha_controller = None
            self._ha_task = None
            if duck_enabled and speaker:
                try:
                    await speaker.airplay_restore(restore_percent)
                except Exception as exc:
                    logger.debug(f"[Wakeup] airplay_restore error: {exc}")
            if kws:
                if getattr(kws, "stream", None):
                    kws.stream.clear_input()
                kws.resume()

    def is_ha_conversation_active(self) -> bool:
        return bool(self._ha_controller and self._ha_controller.is_active())

    async def start_proactive_conversation(
        self,
        text: str,
        *,
        mode: str = "start_conversation",
        open_followup_mic: bool = True,
        followup_timeout: int = 8,
        tts_instructions: list[str] | None = None,
        on_playback_started=None,
    ) -> dict:
        """Start a unified full-duplex proactive speech session under the shared session lifecycle."""
        if self.is_ha_conversation_active():
            return {"ok": False, "reason": "conversation_active"}

        from core.ha_conversation import HAAssistConversationController
        from core.ref import get_vad

        kws = get_kws()
        vad = get_vad()
        speaker = get_speaker()
        airplay_cfg = self.config.get_app_config("airplay", {}) or {}
        duck_enabled = bool(airplay_cfg.get("duck_enabled", True))
        duck_percent = int(airplay_cfg.get("duck_percent", 20))
        restore_percent = int(airplay_cfg.get("restore_percent", 100))

        if kws:
            kws.pause()
            if getattr(kws, "stream", None):
                kws.stream.clear_input()
        if vad and getattr(vad, "stream", None):
            vad.stream.clear_input()

        if duck_enabled and speaker:
            try:
                await speaker.airplay_duck(duck_percent)
            except Exception as exc:
                logger.debug(f"[Wakeup] proactive airplay_duck error: {exc}")

        try:
            self._ha_controller = HAAssistConversationController()
            self._ha_task = asyncio.create_task(
                self._ha_controller.start_proactive(
                    text,
                    mode=mode,
                    open_followup_mic=open_followup_mic,
                    followup_timeout=followup_timeout,
                    tts_instructions=tts_instructions,
                    on_playback_started=on_playback_started,
                )
            )
            return await self._ha_task
        except asyncio.CancelledError:
            return {"ok": True, "cancelled": True}
        except Exception as exc:
            logger.error(
                f"[Wakeup] Proactive conversation failed: {type(exc).__name__}: {exc}",
                module="Wakeup",
            )
            return {"ok": False, "reason": str(exc)}
        finally:
            self._ha_controller = None
            self._ha_task = None
            if duck_enabled and speaker:
                try:
                    await speaker.airplay_restore(restore_percent)
                except Exception as exc:
                    logger.debug(f"[Wakeup] proactive airplay_restore error: {exc}")
            if kws:
                if getattr(kws, "stream", None):
                    kws.stream.clear_input()
                kws.resume()

    async def reset_all_sessions(self):
        """Reset all active sessions before starting a new one."""
        from core.xiaoai import XiaoAI

        # Stop XiaoAI continuous conversation
        XiaoAI.stop_conversation()

        # Stop the HA continuous conversation (also stops its TTS stream)
        if self._ha_controller and self._ha_controller.is_active():
            self._ha_controller.stop()

        # Stop all audio playback on the device
        await self._stop_device_playback()

        logger.debug("[Wakeup] All sessions reset")


EventManager = WakeupSessionManager()
