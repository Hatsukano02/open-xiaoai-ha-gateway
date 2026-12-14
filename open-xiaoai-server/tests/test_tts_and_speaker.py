"""Unit tests for Doubao TTS cache/v3 routing and AirPlay 2 speaker ducking."""

import asyncio
import os
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import tests._helpers  # noqa: F401 - ensures project root on sys.path

from core.ha import HAManager
from core.services.tts.cache import TTSCache
from core.services.tts.doubao import DoubaoTTS


class TTSAndSpeakerTest(unittest.TestCase):
    def test_tts_cache_gating_lru_and_playback_bypass(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = TTSCache(cache_dir=tmp, max_chars=20, max_bytes=1024 * 1024)
            self.assertIsNone(cache.get("来了", speaker="v1"))

            pcm = b"\x01\x02" * 500
            self.assertIsNotNone(cache.put("来了", speaker="v1", pcm=pcm))
            self.assertEqual(cache.get("来了", speaker="v1"), pcm)
            self.assertIsNone(cache.get("来了", speaker="v2"))
            self.assertIsNone(cache.put("这是一段超过二十个字的动态长回复，不应该写入缓存", speaker="v1", pcm=pcm))

            # Cache hit plays PCM directly without hitting Doubao API
            fake_native = types.SimpleNamespace(
                play_pcm=mock.AsyncMock(return_value=None),
                tts_stream_play=mock.AsyncMock(side_effect=AssertionError("unexpected API call")),
                tts_play=mock.AsyncMock(side_effect=AssertionError("unexpected API call")),
            )
            saved_cache = HAManager._tts_cache
            try:
                HAManager._tts_cache = cache
                with mock.patch.dict(sys.modules, {"open_xiaoai_server": fake_native}), mock.patch.object(
                    HAManager, "_get_tts_cache", return_value=cache
                ):
                    ok = asyncio.run(HAManager.play_response_with_tts("来了", tts_speaker="v1", playback_token=99))
                self.assertTrue(ok)
                fake_native.play_pcm.assert_awaited_once_with(pcm, sample_rate=24000, playback_token=99)
            finally:
                HAManager._tts_cache = saved_cache

            # LRU eviction when size exceeds max_bytes
            big_pcm = b"\x00\x01" * (300 * 1024)
            p1 = cache.put("第一句", speaker="v1", pcm=big_pcm)
            os.utime(p1, (time.time() - 100, time.time() - 100))
            p2 = cache.put("第二句", speaker="v1", pcm=big_pcm)
            self.assertFalse(p1.exists())
            self.assertTrue(p2.exists())

    def test_doubao_tts3_resource_id_routing(self):
        self.assertEqual(DoubaoTTS._detect_resource_id("multi_female_tuanzi_v3_uranus_bigtts"), "seed-tts-3.0")
        self.assertEqual(DoubaoTTS._detect_resource_id("zh_female_vv_uranus_bigtts"), "seed-tts-2.0")
        self.assertIn("multi_female_tuanzi_v3_uranus_bigtts", DoubaoTTS.list_voices_by_version("3.0"))

    def test_airplay_duck_and_restore_rpc(self):
        with mock.patch.dict(sys.modules, {"open_xiaoai_server": types.SimpleNamespace()}):
            from core.services.speaker import SpeakerManager

            fake_xiaoai = types.SimpleNamespace(
                call_remote=mock.AsyncMock(return_value='{"ok": true, "applied": true, "percent": 20}')
            )
            with mock.patch("core.services.speaker.get_xiaoai", return_value=fake_xiaoai):
                speaker = SpeakerManager()
                self.assertTrue(asyncio.run(speaker.airplay_duck(20)))
                self.assertTrue(asyncio.run(speaker.airplay_restore(100)))
                fake_xiaoai.call_remote.assert_any_await("airplay_duck", {"percent": 20}, timeout=3000)
                self.assertEqual(fake_xiaoai.call_remote.await_count, 2)


if __name__ == "__main__":
    unittest.main()
