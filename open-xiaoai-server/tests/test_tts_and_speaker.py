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

    def test_bidi_tts_inline_cached_pcm_filler_bypasses_ws_buffering(self):
        import base64
        import json
        from core.services.tts.doubao_bidi import CachedPcmChunk, DoubaoBidiSession

        pushed: list[bytes] = []
        sent_ws_json: list[dict] = []
        first_audio_called = [0]
        filler_reported_bytes: list[int] = []

        class _FakePlayer:
            def __init__(self, sample_rate, playback_token):
                self.closed = False
                self.finished = False

            async def push(self, data: bytes):
                pushed.append(data)

            def close_input(self):
                self.closed = True

            async def finish(self):
                self.finished = True

        class _FakeWS:
            closed = False

            def __init__(self):
                self._incoming = asyncio.Queue()

            async def send_json(self, obj):
                sent_ws_json.append(obj)
                if obj.get("event") == "text":
                    await self._incoming.put(
                        types.SimpleNamespace(
                            type=1,  # aiohttp.WSMsgType.TEXT
                            data=json.dumps({"event": "audio", "audio": base64.b64encode(b"\xAA\xBB" * 50).decode()}),
                        )
                    )
                elif obj.get("event") == "close":
                    await self._incoming.put(
                        types.SimpleNamespace(type=1, data=json.dumps({"event": "final"}))
                    )

            async def receive(self):
                return await self._incoming.get()

            async def close(self):
                self.closed = True

        async def _run():
            sess = DoubaoBidiSession(api_key="k", speaker="multi_female_tuanzi_v3_uranus_bigtts")
            sess._ws = _FakeWS()
            sess._ready_ok = True
            sess._ready_event.set()
            sess._connect_task = asyncio.create_task(asyncio.sleep(0))

            q: asyncio.Queue = asyncio.Queue()
            filler_pcm = b"\x11\x22" * 100
            q.put_nowait(CachedPcmChunk(text="嗯，我想想", pcm=filler_pcm))
            q.put_nowait("正文回复。")
            q.put_nowait(None)

            barge = asyncio.Event()
            fake_native = types.SimpleNamespace(PcmStreamPlayer=_FakePlayer)
            with mock.patch.dict(sys.modules, {"open_xiaoai_server": fake_native}):
                ok = await sess.stream_to_player(
                    q,
                    playback_token=7,
                    barge_in_event=barge,
                    on_first_audio=lambda: first_audio_called.__setitem__(0, first_audio_called[0] + 1),
                    on_filler_pushed=filler_reported_bytes.append,
                )
            return ok

        ok = asyncio.run(_run())
        self.assertTrue(ok)
        self.assertEqual(first_audio_called[0], 1)
        # Cached filler PCM pushed first, followed by 1150ms (55,200B) acoustic breathing silence,
        # then live WS PCM — and ReplyProgress accounts for both filler + breathing gap bytes!
        expected_gap = 55200
        self.assertEqual(pushed[0], b"\x11\x22" * 100)
        gap_pcm = b"".join(pushed[1:-1])
        self.assertEqual(len(gap_pcm), expected_gap)
        self.assertEqual(gap_pcm, b"\x00" * expected_gap)
        self.assertEqual(pushed[-1], b"\xAA\xBB" * 50)
        self.assertEqual(filler_reported_bytes, [len(b"\x11\x22" * 100) + expected_gap])
        ws_texts = [m["content"] for m in sent_ws_json if m.get("event") == "text"]
        self.assertEqual(ws_texts, ["正文回复。"])


if __name__ == "__main__":
    unittest.main()
