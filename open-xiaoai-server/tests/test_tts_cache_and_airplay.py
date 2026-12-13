"""Tests for Doubao TTS disk LRU cache and structured AirPlay 2 ducking."""

import asyncio
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.ha import HAManager
from core.services.tts.cache import TTSCache


class TTSCacheTest(unittest.TestCase):
    def test_put_get_and_max_chars_gating(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = TTSCache(cache_dir=tmp, max_chars=20)
            self.assertIsNone(cache.get("来了", speaker="v1"))
            self.assertEqual(cache.misses, 1)

            pcm = b"\x01\x02" * 500
            saved = cache.put("来了", speaker="v1", pcm=pcm)
            self.assertIsNotNone(saved)
            self.assertTrue(saved.is_file())

            hit = cache.get("来了", speaker="v1")
            self.assertEqual(hit, pcm)
            self.assertEqual(cache.hits, 1)

            # Different speaker must not collide
            self.assertIsNone(cache.get("来了", speaker="v2"))

            # Long text bypasses cache
            long_text = "这是一段超过二十个字的动态长回复，不应该写入本地缓存目录里"
            self.assertFalse(cache.is_cacheable(long_text))
            self.assertIsNone(cache.put(long_text, speaker="v1", pcm=pcm))

    def test_lru_eviction_by_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = TTSCache(cache_dir=tmp, max_chars=48, max_bytes=1024 * 1024)
            # 600KB each -> 2 files exceed 1MB limit and evict oldest
            big_pcm = b"\x00\x01" * (300 * 1024)
            p1 = cache.put("第一句", speaker="v1", pcm=big_pcm)
            self.assertIsNotNone(p1)
            # Ensure p1 has older mtime
            old_ts = time.time() - 100
            os.utime(p1, (old_ts, old_ts))

            p2 = cache.put("第二句", speaker="v1", pcm=big_pcm)
            self.assertIsNotNone(p2)
            self.assertFalse(p1.exists(), "Oldest cache file should be evicted")
            self.assertTrue(p2.exists(), "Newest cache file should remain")

    def test_ha_manager_plays_from_cache_without_doubao_api_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = TTSCache(cache_dir=tmp, max_chars=48)
            pcm = b"\x10\x20" * 240
            cache.put("已打开客厅灯", speaker="zh_female_shuangkuaisisi_moon_bigtts", pcm=pcm)

            fake_native = types.SimpleNamespace(
                play_pcm=mock.AsyncMock(return_value=None),
                tts_stream_play=mock.AsyncMock(side_effect=AssertionError("Should not call Doubao on cache hit")),
                tts_play=mock.AsyncMock(side_effect=AssertionError("Should not call Doubao on cache hit")),
            )

            saved_cache = HAManager._tts_cache
            try:
                HAManager._tts_cache = cache
                with mock.patch.dict(sys.modules, {"open_xiaoai_server": fake_native}), mock.patch.object(
                    HAManager, "_get_tts_cache", return_value=cache
                ):
                    ok = asyncio.run(
                        HAManager.play_response_with_tts(
                            "已打开客厅灯",
                            tts_speaker="zh_female_shuangkuaisisi_moon_bigtts",
                            playback_token=99,
                        )
                    )
                self.assertTrue(ok)
                fake_native.play_pcm.assert_awaited_once_with(
                    pcm, sample_rate=24000, playback_token=99
                )
            finally:
                HAManager._tts_cache = saved_cache


class AirPlayDuckingTest(unittest.TestCase):
    def test_structured_rpc_airplay_duck_and_restore(self):
        fake_native = types.SimpleNamespace()
        with mock.patch.dict(sys.modules, {"open_xiaoai_server": fake_native}):
            from core.services.speaker import SpeakerManager

            speaker = SpeakerManager()
            fake_xiaoai = types.SimpleNamespace(
                call_remote=mock.AsyncMock(
                    return_value='{"ok": true, "applied": true, "percent": 20}'
                )
            )
            with mock.patch("core.services.speaker.get_xiaoai", return_value=fake_xiaoai):
                ok = asyncio.run(speaker.airplay_duck(20))
                self.assertTrue(ok)
                fake_xiaoai.call_remote.assert_awaited_once_with(
                    "airplay_duck", {"percent": 20}, timeout=3000
                )

                ok_restore = asyncio.run(speaker.airplay_restore(100))
                self.assertTrue(ok_restore)
                self.assertEqual(fake_xiaoai.call_remote.await_count, 2)


class DoubaoTTS3RoutingTest(unittest.TestCase):
    def test_detects_tts3_resource_id_for_tuanzi_and_v3_voices(self):
        from core.services.tts.doubao import DoubaoTTS

        self.assertEqual(
            DoubaoTTS._detect_resource_id("multi_female_tuanzi_v3_uranus_bigtts"),
            "seed-tts-3.0",
        )
        self.assertEqual(
            DoubaoTTS._detect_resource_id("multi_male_custom_v3_uranus_bigtts"),
            "seed-tts-3.0",
        )
        self.assertEqual(
            DoubaoTTS._detect_resource_id("zh_female_vv_uranus_bigtts"),
            "seed-tts-2.0",
        )
        self.assertIn(
            "multi_female_tuanzi_v3_uranus_bigtts",
            DoubaoTTS.list_voices_by_version("3.0"),
        )


class ConversationLatencyOptimizationTest(unittest.TestCase):
    def test_trim_pcm_trailing_silence(self):
        import struct
        from core.ha_conversation import _trim_pcm_trailing_silence

        # 500ms active tone + 1000ms trailing silence at 24kHz
        active = struct.pack("<" + "h" * 12000, *([2000] * 12000))
        silence = struct.pack("<" + "h" * 24000, *([0] * 24000))
        trimmed = _trim_pcm_trailing_silence(active + silence, sample_rate=24000, tail_ms=80)
        # Expect 500ms + 80ms = 580ms = 13920 samples = 27840 bytes
        self.assertEqual(len(trimmed), (12000 + 1920) * 2)


if __name__ == "__main__":
    unittest.main()
