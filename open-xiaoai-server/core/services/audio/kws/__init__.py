import asyncio
from collections import deque
import os
import threading
import time

import numpy as np

from core.ref import get_app, get_xiaoai, set_kws
from core.services.audio.kws.sherpa import SherpaOnnx
from core.services.audio.stream import MyAudio
from core.services.audio.vad.silero import Silero
from core.services.protocols.typing import AudioConfig
from core.utils.config import ConfigManager
from core.utils.logger import logger
from core.wakeup_session import EventManager


class _KWS:
    def __init__(self):
        set_kws(self)
        self.config_manager = ConfigManager.instance()
        self.vad_threshold = 0.10
        
        # VAD 状态变量
        self.vad_active = False
        self.vad_speech_frames = 0  # 语音帧计数
        self.vad_silence_frames = 0  # 静音帧计数
        self.vad_min_silence_frames = 15  # 静默超过该帧数则判定为说完
        self.vad_start_time = time.time()
        self._active_peak_vad = 0.0
        self._active_peak_rms = 0.0
        self.asr_verify_enabled = True
        self.asr_verify_min_rms = 18.0
        self.asr_verify_max_frames = 82  # ~2.6s @ 32ms
        self._active_raw_frames: list[bytes] = []
        # 320ms (10 x 32ms) 预录环形缓冲：防止远场轻声首字（如“哎/诶”）起音延迟被 Silero VAD 切掉
        self.vad_preroll_frames = 10
        self._preroll: deque[bytes] = deque(maxlen=self.vad_preroll_frames)
        self._raw_preroll: deque[bytes] = deque(maxlen=self.vad_preroll_frames)
        
        # 设置帧大小为 512 以兼容 Silero VAD
        self.frame_size = 512
        self.sample_rate = 16000
        self.frame_duration_ms = (self.frame_size * 1000) / self.sample_rate  # 32ms per frame

        self.apply_runtime_config()
        self.config_manager.add_reload_listener(self._on_config_reload)

    def apply_runtime_config(self):
        """同步最新 KWS 相关配置。"""
        vad_config = self.config_manager.get_app_config("vad", {})
        # KWS uses its own VAD threshold (defaults to the shared vad.threshold).
        # It may be set more aggressively than the conversation VAD threshold
        # so distant wake words still trigger without flooding the ASR path
        # with noise-triggered utterances.
        kws_config = self.config_manager.get_app_config("kws", {})
        self.vad_threshold = kws_config.get(
            "vad_threshold", vad_config.get("threshold", 0.10)
        )
        min_silence_ms = kws_config.get("min_silence_duration", 480)
        self.vad_min_silence_frames = int(min_silence_ms / self.frame_duration_ms)
        preroll_ms = kws_config.get("preroll_ms", 320)
        new_preroll_frames = max(0, int(round(preroll_ms / self.frame_duration_ms)))
        if new_preroll_frames != self.vad_preroll_frames:
            self.vad_preroll_frames = new_preroll_frames
            self._preroll = deque(self._preroll, maxlen=self.vad_preroll_frames)
            self._raw_preroll = deque(self._raw_preroll, maxlen=self.vad_preroll_frames)

        # Single-AGC audio pipeline: upstream `aec.py` already normalizes microphone audio
        # to target_peak=18000 (16x max gain). Keep KWS input gain at 1.0 by default so loud
        # speech is NEVER double-amplified into digital clipping.
        try:
            gain = float(
                self.config_manager.get_app_config("audio_input.gain", 1.0)
            )
        except (TypeError, ValueError):
            gain = 1.0
        self.input_gain = max(1.0, min(gain, 4.0))
        self.asr_verify_enabled = bool(kws_config.get("asr_verify_enabled", True))

    def _on_config_reload(self, *_args):
        """配置重载后刷新运行时参数。"""
        self.apply_runtime_config()

    def _apply_input_gain(self, frames: bytes) -> bytes:
        """Apply optional peak-safe KWS gain (passthrough at default 1.0 to avoid double-AGC clipping)."""
        if self.input_gain <= 1.01:
            return frames
        audio_array = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
        if audio_array.size == 0:
            return frames
        gain = self.input_gain
        peak = float(np.max(np.abs(audio_array)))
        if peak > 0.0 and peak * gain > 28000.0:
            gain = max(1.0, 28000.0 / peak)
        boosted = np.clip(audio_array * gain, -32768, 32767).astype(np.int16)
        return boosted.tobytes()

    def start(self):
        self.audio = MyAudio.create()
        self.stream = self.audio.open(
            format=AudioConfig.FORMAT,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=AudioConfig.FRAME_SIZE,
            start=True,
        )

        # 启动 KWS 服务
        self.paused = False
        self.thread = threading.Thread(target=self._detection_loop, daemon=True)
        self.thread.start()
        config = ConfigManager.instance()
        keywords_score = config.get_app_config("kws.keywords_score", 2.0)
        keywords_threshold = config.get_app_config("kws.keywords_threshold", 0.2)
        min_silence_ms = config.get_app_config("kws.min_silence_duration", 480)
        logger.kws_event("关键词唤醒服务启动", f"关键词:[score:{keywords_score}, threshold:{keywords_threshold}], VAD:[threshold:{self.vad_threshold}, min_silence:{min_silence_ms}ms]")

    def get_file_path(self, file_name: str):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(current_dir, "../../../models", file_name)

    def pause(self):
        self.paused = True
        self._preroll.clear()
        self._raw_preroll.clear()
        self._active_raw_frames.clear()

    def resume(self):
        self._preroll.clear()
        self._raw_preroll.clear()
        self._active_raw_frames.clear()
        self.paused = False

    def _try_stage2_asr_verify(self, raw_frames: list[bytes], peak_vad: float, peak_rms: float) -> str | None:
        """Stage-2 cascade wakeup verifier using already-loaded local Paraformer-int8 (~22ms, 0 extra RAM)."""
        if not self.asr_verify_enabled or not raw_frames:
            return None
        if peak_rms < self.asr_verify_min_rms:
            return None
        # Only inspect short utterances (0.28s..2.6s); skip long ambient/TV monologues
        n_frames = len(raw_frames)
        if n_frames < 9 or n_frames > self.asr_verify_max_frames:
            return None
        try:
            from core.services.audio.asr import ASRService
            from core.services.audio.kws.keywords import match_wakeword_text

            pcm_raw = b"".join(raw_frames)
            arr = np.frombuffer(pcm_raw, dtype=np.int16).astype(np.float32)
            clip_rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
            if clip_rms < 8.0:
                return None
            # Peak-safe clip normalization lifts faint cross-room speech (rms=25..150) cleanly
            gain = min(14.0, max(1.0, 2500.0 / clip_rms))
            norm_pcm = np.clip(arr * gain, -32768, 32767).astype(np.int16).tobytes()

            t0 = time.monotonic()
            asr_text = (ASRService.asr(norm_pcm, self.sample_rate) or "").strip()
            dt_ms = (time.monotonic() - t0) * 1000.0
            if not asr_text:
                return None

            keywords = self.config_manager.get_app_config("wakeup.keywords", []) or []
            matched = match_wakeword_text(asr_text, keywords)
            if matched:
                logger.info(
                    f"🔥 两阶段补盲唤醒: {matched} (asr={asr_text!r}, vad={peak_vad:.2f}, rms={peak_rms:.0f}, {dt_ms:.0f}ms)",
                    module="KWS",
                )
                return matched
            logger.info(
                f"👂 远场短语未命中唤醒 (vad={peak_vad:.2f}, rms={peak_rms:.0f}, dur={n_frames * 32}ms, asr={asr_text!r})",
                module="KWS",
            )
            return None
        except Exception as exc:
            logger.debug(f"Stage-2 KWS ASR verify skipped: {exc}", module="KWS")
            return None

    def _detection_loop(self):
        SherpaOnnx.start()
        self.stream.start_stream()
        while True:
            # 读取缓冲区音频数据
            raw_frames = self.stream.read(self.frame_size)
            if len(raw_frames) != self.frame_size * 2:
                time.sleep(0.01)
                continue

            if not raw_frames or self.paused:
                time.sleep(0.01)
                continue

            # Measure raw physical RMS before KWS gain for wakeup observability
            raw_arr = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32)
            raw_rms = float(np.sqrt(np.mean(raw_arr * raw_arr))) if raw_arr.size else 0.0

            # Apply the KWS-only noise-gated AGC before VAD/KWS processing.
            frames = self._apply_input_gain(raw_frames)

            # 先进行 VAD 检测
            speech_prob = Silero.vad(frames, self.sample_rate) or 0
            is_speech = speech_prob >= self.vad_threshold
            
            if is_speech:
                # 检测到语音，立即激活
                result = None
                if not self.vad_active:
                    self.vad_active = True
                    self.vad_start_time = time.time()
                    self._active_peak_vad = float(speech_prob)
                    self._active_peak_rms = float(raw_rms)
                    self._active_raw_frames = list(self._raw_preroll)
                    self._raw_preroll.clear()
                    logger.debug("检测到语音，开始 KWS 检测", module="KWS")
                    # 先补送预录音频，保留弱起音/清辅音首字
                    while self._preroll:
                        pf = self._preroll.popleft()
                        result = SherpaOnnx.kws(pf)
                        if result:
                            self._preroll.clear()
                            break
                else:
                    if speech_prob > self._active_peak_vad:
                        self._active_peak_vad = float(speech_prob)
                    if raw_rms > self._active_peak_rms:
                        self._active_peak_rms = float(raw_rms)

                if len(self._active_raw_frames) <= self.asr_verify_max_frames + 1:
                    self._active_raw_frames.append(raw_frames)
                self.vad_silence_frames = 0
                
                # 只在有语音时才进行 KWS 检测
                if not result:
                    result = SherpaOnnx.kws(frames)
                if result:
                    logger.wakeup(
                        result,
                        speech_prob=max(float(speech_prob), self._active_peak_vad),
                        rms=max(float(raw_rms), self._active_peak_rms),
                        module="KWS",
                    )
                    self.paused = True
                    self.on_message(result)
                    # 唤醒后重置状态
                    self.vad_active = False
                    self.vad_silence_frames = 0
                    self._active_peak_vad = 0.0
                    self._active_peak_rms = 0.0
                    self._preroll.clear()
                    self._raw_preroll.clear()
                    self._active_raw_frames.clear()
                    
            else:
                # 静音处理
                if self.vad_active:
                    self.vad_silence_frames += 1
                    
                    # 在激活状态下，允许一定的静音间隙
                    if self.vad_silence_frames <= self.vad_min_silence_frames:
                        if len(self._active_raw_frames) <= self.asr_verify_max_frames + 1:
                            self._active_raw_frames.append(raw_frames)
                        # 继续将音频送入 KWS，允许短暂的静音
                        result = SherpaOnnx.kws(frames)
                        if result:
                            logger.wakeup(
                                result,
                                speech_prob=max(float(speech_prob), self._active_peak_vad),
                                rms=max(float(raw_rms), self._active_peak_rms),
                                module="KWS",
                            )
                            self.paused = True
                            self.on_message(result)
                            self.vad_active = False
                            self.vad_silence_frames = 0
                            self._active_peak_vad = 0.0
                            self._active_peak_rms = 0.0
                            self._preroll.clear()
                            self._raw_preroll.clear()
                            self._active_raw_frames.clear()
                    else:
                        # 静音超过阈值，Stage 1 流式 KWS 未命中 -> 尝试 Stage 2 常驻 Paraformer 补盲核验
                        captured = self._active_raw_frames
                        peak_vad = self._active_peak_vad
                        peak_rms = self._active_peak_rms
                        self.vad_active = False
                        self.vad_silence_frames = 0
                        self._active_peak_vad = 0.0
                        self._active_peak_rms = 0.0
                        self._active_raw_frames = []
                        SherpaOnnx.reset()

                        matched = self._try_stage2_asr_verify(captured, peak_vad, peak_rms)
                        if matched:
                            self.paused = True
                            self.on_message(matched)
                            self._preroll.clear()
                            self._raw_preroll.clear()
                        elif self.vad_preroll_frames > 0:
                            self._preroll.append(frames)
                            self._raw_preroll.append(raw_frames)
                elif self.vad_preroll_frames > 0:
                    self._preroll.append(frames)
                    self._raw_preroll.append(raw_frames)

    def on_message(self, text: str):
        loop = get_app().loop if get_app() else get_xiaoai().async_loop
        logger.debug(f"[KWS] Dispatch wakeup event: {text}")
        future = asyncio.run_coroutine_threadsafe(
            EventManager.wakeup(text, "kws"),
            loop,
        )

        def _log_result(done_future):
            try:
                done_future.result()
            except Exception as exc:
                logger.error(f"[KWS] Wakeup dispatch failed: {type(exc).__name__}: {exc}")

        future.add_done_callback(_log_result)


KWS = _KWS()
