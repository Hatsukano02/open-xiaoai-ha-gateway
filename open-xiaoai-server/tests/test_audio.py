"""Audio pipeline unit tests: stream cursor, AEC, Smart Turn, prosody, KWS gate."""

import asyncio
import importlib.util
import unittest
from unittest import mock

import numpy as np

from tests._helpers import ROOT, patched_env

from core.ha_conversation import (
    HAAssistConversationController,
    _compute_utterance_prosody,
    _trim_pcm_trailing_silence,
    is_backchannel_utterance,
)
from core.services.audio.aec import FRAME as AEC_FRAME
from core.services.audio.aec import RATE as AEC_RATE
from core.services.audio.aec import AudioInputAECProcessor, SpeexEchoCanceller
from core.services.audio.smart_turn import SmartTurnDetector, extract_whisper_log_mel
from core.services.audio.stream import MyStream
from core.services.audio.vad import _VAD


class AudioPipelineTest(unittest.TestCase):
    def test_stream_read_clear_and_stop_reset_cursor(self):
        frame = 512
        frame_bytes = frame * 2
        stream = MyStream(
            rate=16000, channels=1, format=8, input=True, frames_per_buffer=frame, start=True
        )
        stream.input(b"\x11" * (frame_bytes * 3))
        self.assertEqual(frame_bytes, len(stream.read(frame)))
        self.assertEqual(frame_bytes, len(stream.read(frame)))
        self.assertEqual(2 * frame_bytes, stream._read_offset)

        # clear_input resets cursor so fresh audio is read from byte 0
        stream.clear_input()
        self.assertEqual(0, stream._read_offset)
        fresh = b"\x22" * frame_bytes
        stream.input(fresh)
        self.assertEqual(fresh, stream.read(frame))

        stream.stop_stream()
        self.assertEqual(0, stream._read_offset)
        self.assertEqual(0, len(stream.input_bytes))

    def test_aec_modes_unaligned_chunks_and_4ch_zero_clipping(self):
        # 1. Mono passthrough
        mono = AudioInputAECProcessor(mode="mono")
        payload = np.arange(-100, 100, dtype="<i2").tobytes()
        self.assertEqual(payload, mono.process(payload))
        self.assertFalse(mono.enabled)
        mono.close()

        # 2. oh2p_2ch unaligned chunk framing
        proc2 = AudioInputAECProcessor(mode="oh2p_2ch", max_gain=4.0)
        try:
            pair = np.zeros((10 * AEC_FRAME, 2), dtype="<i2")
            pair[:, 0] = 500
            raw = pair.tobytes()
            combined = b"".join(proc2.process(raw[i : i + 137]) for i in range(0, len(raw), 137))
            self.assertEqual(len(combined), 10 * AEC_FRAME * 2)
            self.assertEqual(proc2.frames_processed, 10)
        finally:
            proc2.close()

        # 3. oh2p_raw_4ch S32_LE extraction (>>12 mic, >>16 ref) avoids clipping
        proc4 = AudioInputAECProcessor(mode="oh2p_raw_4ch", max_gain=4.0)
        try:
            n = 4 * AEC_FRAME
            ch = np.zeros((n, 4), dtype="<i4")
            t = np.arange(n, dtype=np.float64) / AEC_RATE
            ch[:, 0] = (np.sin(2 * np.pi * 440 * t) * (24000 << 10)).astype("<i4")
            ch[:, 3] = (np.sin(2 * np.pi * 440 * t) * (20000 << 16)).astype("<i4")
            out = proc4.process(ch.tobytes())
            self.assertEqual(len(out), n * 2)
            self.assertEqual(proc4.clipped_mic_samples, 0)
        finally:
            proc4.close()

        # 4. Playback hangover prevents AGC gain surge during brief 150ms inter-clause TTS pauses
        proc_h = AudioInputAECProcessor(mode="oh2p_2ch", max_gain=16.0)
        try:
            rng = np.random.default_rng(7)
            active = np.zeros((30 * AEC_FRAME, 2), dtype="<i2")
            active[:, 1] = (rng.standard_normal(30 * AEC_FRAME) * 400).astype("<i2")
            active[:, 0] = (active[:, 1] * 0.3).astype("<i2")
            proc_h.process(active.tobytes())
            self.assertLessEqual(proc_h.gain, 1.55)

            pause = np.zeros((15 * AEC_FRAME, 2), dtype="<i2")
            pause[:, 0] = (rng.standard_normal(15 * AEC_FRAME) * 100).astype("<i2")
            proc_h.process(pause.tobytes())
            self.assertLessEqual(proc_h.gain, 1.55, "AGC must not surge during 150ms inter-clause pause")
        finally:
            proc_h.close()

    def test_aec_real_speexdsp_cancels_simulated_echo(self):
        rng = np.random.default_rng(42)
        total_samples = 250 * AEC_FRAME
        ref = (rng.standard_normal(total_samples) * 9000.0).clip(-30000, 30000).astype(np.int16)
        mic_f = np.zeros(total_samples, dtype=np.float32)
        mic_f[40:] += 0.50 * ref[:-40]
        mic_f[64:] += 0.15 * ref[:-64]
        mic = np.clip(mic_f, -32768, 32767).astype(np.int16)

        echo = SpeexEchoCanceller(sample_rate=AEC_RATE, frame_size=AEC_FRAME, filter_length=3200)
        try:
            out = np.concatenate(
                [echo.process_frame(mic[i : i + AEC_FRAME], ref[i : i + AEC_FRAME]) for i in range(0, total_samples, AEC_FRAME)]
            ).astype(np.float64)
        finally:
            echo.close()

        tail_mic = mic[total_samples // 2 :].astype(np.float64)
        tail_out = out[total_samples // 2 :]
        erle_db = 10.0 * np.log10(float(np.mean(tail_mic**2)) / max(float(np.mean(tail_out**2)), 1e-6))
        self.assertGreater(erle_db, 10.0, f"ERLE too low: {erle_db:.2f} dB")

    def test_smart_turn_log_mel_and_onnx_inference(self):
        rng = np.random.default_rng(1)
        wave = (rng.standard_normal(16000 * 2) * 0.4).astype(np.float32)
        feat_loud = extract_whisper_log_mel(wave)
        feat_quiet = extract_whisper_log_mel(wave * 0.12)
        self.assertEqual(feat_loud.shape, (1, 80, 800))
        self.assertEqual(feat_loud.dtype, np.float32)
        # do_normalize=True ensures far-field quiet speech matches normal volume features
        self.assertLess(float(np.max(np.abs(feat_loud - feat_quiet))), 1e-2)
        if SmartTurnDetector.is_available():
            pcm = (np.random.randn(16000 * 2) * 500).astype(np.int16).tobytes()
            prob = SmartTurnDetector.predict_pcm(pcm)
            self.assertIsNotNone(prob)
            self.assertTrue(0.0 <= prob <= 1.0)

    def test_smart_turn_vad_pause_and_thinking_patience_state_machine(self):
        class _DummyStream:
            def clear_input(self): pass
            def start_stream(self): pass
            def stop_stream(self): pass

        def _make_vad():
            v = object.__new__(_VAD)
            v.sample_rate = 16000
            v.frame_size = 512
            v.min_speech_duration = 220
            v.min_silence_duration = 520
            v.paused = True
            v.speech_count = 0
            v.silence_count = 0
            v.speech_frames = []
            v.silence_frames = []
            v.target = None
            v.stream = _DummyStream()
            return v

        async def _run():
            ctrl = HAAssistConversationController()
            ctrl.active = True
            ctrl._loop = asyncio.get_running_loop()

            # Case A: SmartTurn complete (0.95) MUST pause VAD so it never races barge-in Silero
            v1 = _make_vad()
            with mock.patch.object(SmartTurnDetector, "is_available", return_value=True), \
                 mock.patch.object(SmartTurnDetector, "predict_pcm", return_value=0.95):
                task = asyncio.create_task(ctrl._wait_for_speech(v1, initial_prefix=b"\x01\x02" * 8000))
                await asyncio.sleep(0.02)
                for _ in range(10):
                    v1._handle_silence_frame(b"\x00" * 1024)
                res = await asyncio.wait_for(task, timeout=2.0)
                self.assertGreater(len(res), 16000)
                self.assertTrue(v1.paused, "VAD must be paused after SmartTurn finishes")

            # Case B: SmartTurn thinking pause (0.20) MUST reset silence_count & preserve list type
            v2 = _make_vad()
            calls = [0]

            def _fake_predict(_pcm):
                calls[0] += 1
                return 0.20 if calls[0] == 1 else 0.92

            with mock.patch.object(SmartTurnDetector, "is_available", return_value=True), \
                 mock.patch.object(SmartTurnDetector, "predict_pcm", side_effect=_fake_predict):
                task2 = asyncio.create_task(ctrl._wait_for_speech(v2, initial_prefix=b"\x01\x02" * 8000))
                await asyncio.sleep(0.02)
                for _ in range(10):
                    v2._handle_silence_frame(b"\x00" * 1024)
                await asyncio.sleep(0.05)
                self.assertFalse(task2.done(), "Mid-thought pause must NOT cut user off on 1st check")
                self.assertLessEqual(v2.silence_count, 512)
                self.assertIsInstance(v2.silence_frames, list)
                # Next 10 silence frames -> 2nd check returns 0.92 -> finishes cleanly
                for _ in range(10):
                    v2._handle_silence_frame(b"\x00" * 1024)
                await asyncio.wait_for(task2, timeout=2.0)
                self.assertTrue(v2.paused)

        asyncio.run(_run())

    def test_pcm_trailing_silence_prosody_and_backchannel(self):
        # 500ms active + 1000ms silence @ 24kHz -> 580ms (tail_ms=80)
        active = (np.ones(12000, dtype="<i2") * 2000).tobytes()
        silence = np.zeros(24000, dtype="<i2").tobytes()
        self.assertEqual(
            len(_trim_pcm_trailing_silence(active + silence, sample_rate=24000, tail_ms=80)),
            (12000 + 1920) * 2,
        )

        # Physical acoustic entrainment: soft_voice & quiet_night use audible [soft]/[gentle]
        # (NEVER [whispering] + vol=0.72), compensate for upstream AEC AGC, and NEVER map loud speech to cheerful!
        soft_pcm = (np.ones(16000 * 2, dtype=np.int16) * 300).tobytes()
        p_night = _compute_utterance_prosody(soft_pcm, "帮我把灯关了吧", {"is_quiet_night": True})
        self.assertEqual(p_night["mode"], "soft_voice")
        self.assertLess(p_night["speed"], 1.0)
        self.assertGreaterEqual(p_night["volume"], 0.84)
        self.assertEqual(p_night["instructions"], ["[soft]", "[gentle]"])

        normal_pcm = (np.ones(16000 * 2, dtype=np.int16) * 4000).tobytes()
        p_night_normal = _compute_utterance_prosody(normal_pcm, "床头灯不够暗", {"is_quiet_night": True})
        self.assertEqual(p_night_normal["mode"], "quiet_night")
        self.assertGreaterEqual(p_night_normal["volume"], 0.88)
        self.assertNotIn("[whispering]", p_night_normal["instructions"])

        p_whisper = _compute_utterance_prosody(soft_pcm, "小声问一下", {"is_quiet_night": False})
        self.assertEqual(p_whisper["mode"], "soft_voice")

        # AGC-compensated physical softness: AEC pegged at 16x + conv_gain 1.5x -> post-AGC rms=2400 is actually soft!
        agc_soft_pcm = (np.ones(16000 * 2, dtype=np.int16) * 2400).tobytes()
        p_agc_soft = _compute_utterance_prosody(
            agc_soft_pcm, "小声问一下", {"is_quiet_night": False}, aec_gain=16.0, conv_gain=1.5
        )
        self.assertIsNotNone(p_agc_soft)
        self.assertEqual(p_agc_soft["mode"], "soft_voice")

        # Normal speech under AEC gain=3.0x -> physical_rms=1000 -> no soft override
        p_agc_normal = _compute_utterance_prosody(
            normal_pcm, "开一下灯", {"is_quiet_night": False}, aec_gain=3.0, conv_gain=1.5
        )
        self.assertIsNone(p_agc_normal)

        loud_complaint_pcm = (np.ones(16000, dtype=np.int16) * 8000).tobytes()
        p_loud = _compute_utterance_prosody(
            loud_complaint_pcm, "啊没有调到50我听着声音还是很大", {"is_quiet_night": False}
        )
        self.assertIsNone(p_loud)

        # Backchannel vs genuine barge-in
        for bc in ("嗯", "嗯嗯", "哦哦", "哈哈", "真的吗", "ok"):
            self.assertTrue(is_backchannel_utterance(bc), bc)
        for cut in ("停", "等一下", "不是的", "把客厅灯关了"):
            self.assertFalse(is_backchannel_utterance(cut), cut)

    def test_wakeup_keyword_generation_gate(self):
        spec = importlib.util.spec_from_file_location(
            "kws_keywords_for_test", ROOT / "core/services/audio/kws/keywords.py"
        )
        keywords = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(keywords)

        with patched_env(HA_ENABLE="1"):
            self.assertEqual(keywords.should_generate_keywords(), (True, ""))
        with patched_env(HA_ENABLE="0"):
            should_run, reason = keywords.should_generate_keywords()
            self.assertFalse(should_run)
            self.assertIn("HA_ENABLE", reason)

        # Single-AGC anti-clipping invariant: upstream aec.py owns AGC (target_peak=18000),
        # KWS defaults to 1.0 passthrough so loud speech is never double-amplified into clipping.
        from core.services.audio.aec import AudioInputAECProcessor
        from core.services.audio.kws import KWS

        aec_def = AudioInputAECProcessor(mode="mono")
        self.assertEqual(aec_def.target_peak, 18000.0)
        KWS.input_gain = 1.0
        loud_voice = (np.ones(512, dtype=np.int16) * 12000).tobytes()
        self.assertEqual(KWS._apply_input_gain(loud_voice), loud_voice)
        # Even if explicit KWS gain > 1.0 is configured, peak limiter prevents clipping > 28000
        KWS.input_gain = 3.0
        out_limited = np.frombuffer(KWS._apply_input_gain(loud_voice), dtype=np.int16)
        self.assertLessEqual(int(np.max(np.abs(out_limited))), 28001)
        KWS.input_gain = 1.0

        # Stage-2 local Paraformer pinyin prefix matcher: recovers far-field homophones, rejects TV/noise
        kws = ["你好辰辰", "哎辰辰", "诶辰辰", "在吗辰辰", "来辰辰"]
        self.assertEqual(keywords.match_wakeword_text("hey 陈晨", kws), "哎辰辰")
        self.assertEqual(keywords.match_wakeword_text("喂陈春", kws), "哎辰辰")
        self.assertEqual(keywords.match_wakeword_text("喂陈深", kws), "哎辰辰")
        self.assertEqual(keywords.match_wakeword_text("爱陈晨", kws), "哎辰辰")
        self.assertEqual(keywords.match_wakeword_text("哎城城", kws), "哎辰辰")
        self.assertEqual(keywords.match_wakeword_text("你好晨晨", kws), "你好辰辰")
        self.assertIsNone(keywords.match_wakeword_text("哎呀明天早上八点还要开会呢", kws))
        self.assertIsNone(keywords.match_wakeword_text("刚才陈先生打电话说爱吃橙子", kws))
        self.assertIsNone(keywords.match_wakeword_text("我觉得这个问题其实挺正常的啊", kws))

    def test_doubao_asr_sauc_codec_and_rms_normalization(self):
        import gzip
        import json
        import struct
        from core.services.audio.asr.doubao_stream import (
            _build_init_payload,
            _make_header,
            normalize_pcm_chunk,
            parse_sauc_response,
        )

        # 1. Binary SAUC v3 response decoding (gzipped JSON with positive/last seq)
        body = gzip.compress(json.dumps({"result": {"text": "把工作灯关了吧。"}}).encode("utf-8"))
        frame = _make_header(0x09, 0x03, 0x01, 0x01) + struct.pack(">iI", -5, len(body)) + body
        parsed = parse_sauc_response(frame)
        self.assertTrue(parsed["is_last"])
        self.assertEqual(parsed["msg"]["result"]["text"], "把工作灯关了吧。")

        # 2. Gentle RMS normalization lifts quiet speech without amplifying silence or clipping loud speech
        silence = (np.ones(1600, dtype=np.int16) * 20).tobytes()
        self.assertEqual(normalize_pcm_chunk(silence), silence)

        quiet = (np.ones(1600, dtype=np.int16) * 400).tobytes()
        boosted = np.frombuffer(normalize_pcm_chunk(quiet), dtype=np.int16)
        self.assertGreater(float(np.sqrt(np.mean(boosted.astype(np.float32) ** 2))), 800.0)

        loud = (np.ones(1600, dtype=np.int16) * 4000).tobytes()
        self.assertEqual(normalize_pcm_chunk(loud), loud)

        # 3. Dialog context payload construction
        init = _build_init_payload(dialog_ctx=[{"speaker": "user", "text": "DeepSeek V4.1 Flash"}])
        self.assertIn("corpus", init["request"])
        self.assertIn("DeepSeek V4.1 Flash", init["request"]["corpus"]["context"])


if __name__ == "__main__":
    unittest.main()
