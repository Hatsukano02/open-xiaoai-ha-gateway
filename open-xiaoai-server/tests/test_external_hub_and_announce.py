"""Regression tests for ExternalHubClient, Bearer auth, and /api/announce arbitration."""

from __future__ import annotations

from datetime import datetime
import json
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from aiohttp.test_utils import AioHTTPTestCase

from core.services.api_server import APIServer, is_in_quiet_hours
from core.services.external_hub import ExternalHubClient


class TestQuietHoursAndAuth(unittest.TestCase):
    def test_quiet_hours_cross_midnight(self):
        with patch.dict(os.environ, {"ANNOUNCE_QUIET_START": "23:30", "ANNOUNCE_QUIET_END": "07:30"}):
            self.assertTrue(is_in_quiet_hours(datetime(2026, 12, 19, 23, 45)))
            self.assertTrue(is_in_quiet_hours(datetime(2026, 12, 20, 2, 10)))
            self.assertFalse(is_in_quiet_hours(datetime(2026, 12, 20, 8, 0)))
            self.assertFalse(is_in_quiet_hours(datetime(2026, 12, 19, 16, 30)))


class TestAPIServerAuthAndAnnounce(AioHTTPTestCase):
    async def get_application(self):
        self._env_patch = patch.dict(
            os.environ,
            {
                "VOICE_IPC_TOKEN": "test-secret-token",
                "ANNOUNCE_QUIET_START": "23:30",
                "ANNOUNCE_QUIET_END": "07:30",
            },
        )
        self._env_patch.start()
        self.server = APIServer(host="127.0.0.1", port=0)
        return self.server.app

    async def tearDownAsync(self):
        self._env_patch.stop()
        await super().tearDownAsync()

    async def test_health_open_and_announce_requires_bearer(self):
        resp_h = await self.client.get("/api/health")
        self.assertEqual(resp_h.status, 200)

        resp_noauth = await self.client.post("/api/announce", json={"text": "hello"})
        self.assertEqual(resp_noauth.status, 401)

        with patch("core.services.api_server.is_in_quiet_hours", return_value=True):
            resp_quiet = await self.client.post(
                "/api/announce",
                json={"text": "深夜提醒", "priority": "normal", "job_id": "job-1"},
                headers={"Authorization": "Bearer test-secret-token"},
            )
            self.assertEqual(resp_quiet.status, 202)
            body = await resp_quiet.json()
            self.assertTrue(body["queued"])
            self.assertEqual(body["deferred_reason"], "quiet_hours")

            resp_q = await self.client.get(
                "/api/announce/queue",
                headers={"Authorization": "Bearer test-secret-token"},
            )
            qbody = await resp_q.json()
            self.assertEqual(len(qbody["queue"]), 1)
            self.assertEqual(qbody["queue"][0]["job_id"], "job-1")


class TestExternalHubClient(unittest.IsolatedAsyncioTestCase):
    async def test_chat_stream_parses_ndjson_events(self):
        ndjson_lines = [
            json.dumps({"type": "filler", "tools": ["calendar_control"]}).encode() + b"\n",
            json.dumps({"type": "clause", "text": "明天下午两点半有日程。"}).encode() + b"\n",
            json.dumps({"type": "done", "reply": "明天下午两点半有日程。", "continue_conversation": False, "track": "cloud_magpie"}).encode() + b"\n",
        ]

        class _FakeContent:
            def __aiter__(self):
                self._it = iter(ndjson_lines)
                return self

            async def __anext__(self):
                try:
                    return next(self._it)
                except StopIteration:
                    raise StopAsyncIteration

        fake_resp = MagicMock()
        fake_resp.status = 200
        fake_resp.content = _FakeContent()

        class _Ctx:
            async def __aenter__(self):
                return fake_resp

            async def __aexit__(self, *args):
                return False

        fake_session = MagicMock()
        fake_session.post = MagicMock(return_value=_Ctx())

        fillers, clauses = [], []
        with patch.dict(os.environ, {"HUB_BASE_URL": "http://127.0.0.1:9100", "HUB_API_TOKEN": "tok"}), \
             patch.object(ExternalHubClient, "_get_session", new=AsyncMock(return_value=fake_session)):
            reply = await ExternalHubClient.chat_stream(
                "明天有什么日程",
                session_key="default",
                on_tool_start=lambda t: fillers.append(t),
                on_sentence=lambda c: clauses.append(c),
            )
        self.assertEqual(reply, "明天下午两点半有日程。")
        self.assertEqual(fillers, [["calendar_control"]])
        self.assertEqual(clauses, ["明天下午两点半有日程。"])
        self.assertTrue(ExternalHubClient.last_should_end)
        self.assertEqual(ExternalHubClient.last_track, "cloud_magpie")

    async def test_rule_prompt_only_appended_for_legacy_ha_agent(self):
        from core.ha import HAManager

        orig_mode, orig_rule = HAManager._l2_mode, HAManager._rule_prompt
        try:
            HAManager._rule_prompt = "注意：不要返回markdown"
            for mode, expect_suffix in [("external_hub", False), ("ocg_direct", False), ("ha_agent", True)]:
                HAManager._l2_mode = mode
                with patch.object(HAManager, "process", new_callable=AsyncMock, return_value=("ok", True)) as mp:
                    await HAManager.send_with_status("测试句")
                    sent = mp.call_args.args[0]
                    self.assertEqual("不要返回markdown" in sent, expect_suffix, msg=f"mode={mode}")
        finally:
            HAManager._l2_mode, HAManager._rule_prompt = orig_mode, orig_rule

    async def test_wait_for_speech_separates_idle_timeout_from_unbounded_speech(self):
        import asyncio
        from core.ha import HAManager
        from core.ha_conversation import HAAssistConversationController
        from core.wakeup_session import EventManager

        class _VAD:
            sample_rate = 16000
            min_speech_duration = 250
            speech_frames = []
            def resume(self, t): pass
            def pause(self): pass
            def _handle_speech_frame(self, f): pass
            def _handle_silence_frame(self, f): pass

        ctrl = object.__new__(HAAssistConversationController)
        ctrl.config, ctrl.backend, ctrl.active = None, HAManager, True
        ctrl._vad_future = ctrl._xiaoai_asr_future = ctrl._playback_token = None
        ctrl._pending_initial_text = ctrl._pending_speech_prefix = ctrl._kws_barge_in_event = ctrl._spec_bundle = None
        ctrl._speech_generation = 0
        ctrl._loop = asyncio.get_running_loop()
        ctrl._cfg = lambda k, d=None: 0.0 if k in ("listen_settle_seconds", "max_speech_seconds") else d

        vad = _VAD()
        with patch.object(HAAssistConversationController, "timeout", new=0.12), patch("core.ha_conversation.max", side_effect=lambda *a: a[1]):
            # 1) Pure silence exceeds idle_timeout -> None
            self.assertIsNone(await ctrl._wait_for_speech(vad))

            # 2) Speech starts before idle_timeout and runs well past idle_timeout -> full PCM preserved
            async def _speak():
                await asyncio.sleep(0.04)
                EventManager.on_speech(b"hello-")
                await asyncio.sleep(0.22)
                vad._handle_speech_frame(b"world")
                EventManager.on_silence()

            t = asyncio.create_task(_speak())
            self.assertEqual(await ctrl._wait_for_speech(vad), b"hello-world")
            await t

    def test_floor_controller_duck_recover_and_semantic_commit(self):
        from core.services.audio.floor_controller import FloorController, is_backchannel_utterance

        # Backchannel coverage includes '好嘞' / '哈哈对对对' / '咳咳' but NEVER '不对' / '等等'
        self.assertTrue(is_backchannel_utterance("哦，好嘞。"))
        self.assertTrue(is_backchannel_utterance("哈哈，对对对"))
        self.assertTrue(is_backchannel_utterance("咳咳"))
        self.assertFalse(is_backchannel_utterance("不对，关客厅灯"))
        self.assertFalse(is_backchannel_utterance("等等，别说了"))

        frame = b"\x10\x00" * 512

        # 1) Backchannel '哦好嘞' -> ducks at 160ms, recovers cleanly on silence without interrupting
        fc_bc = FloorController(transcribe_fn=lambda _pcm, _sr: "哦，好嘞。", duck_frames=5, asr_interval_frames=8, silence_recover_frames=6)
        actions = []
        for _ in range(7):
            actions.append(fc_bc.feed_frame(frame, 0.9, 1500.0).action)
        self.assertIn("duck", actions)
        self.assertEqual(fc_bc.state, FloorController.ATTENTIVE_DUCK)
        rec = None
        for _ in range(6):
            rec = fc_bc.feed_frame(frame, 0.05, 50.0)
        self.assertEqual(rec.action, "recover")
        self.assertEqual(rec.reason, "recovered_backchannel")
        self.assertEqual(fc_bc.state, FloorController.SPEAKING)

        # 2) Substantive barge-in -> ducks at 160ms, commits on first rolling check with full pre-roll PCM
        fc_bi = FloorController(transcribe_fn=lambda _pcm, _sr: "先帮我把灯关掉", duck_frames=5, asr_interval_frames=8)
        for _ in range(5):
            d = fc_bi.feed_frame(frame, 0.9, 1800.0)
        self.assertEqual(d.action, "duck")
        commit = None
        for _ in range(8):
            commit = fc_bi.feed_frame(frame, 0.9, 1800.0)
        self.assertEqual(commit.action, "commit")
        self.assertEqual(commit.reason, "floor_take")
        self.assertTrue(len(commit.prefix_pcm or b"") >= 13 * 1024)

        # 3) Continuous non-speech noise ceiling -> recovers cleanly (never stuck ducked)
        fc_noise = FloorController(transcribe_fn=lambda _pcm, _sr: "", duck_frames=5, asr_interval_frames=8, max_duck_frames=20)
        for _ in range(25):
            d = fc_noise.feed_frame(frame, 0.85, 1200.0)
            if d.action == "recover":
                break
        self.assertEqual(d.action, "recover")
        self.assertEqual(d.reason, "recovered_noise_ceiling")
        self.assertEqual(fc_noise.state, FloorController.SPEAKING)

    def test_thinking_filler_category_pools_and_no_consecutive_repeat(self):
        from core.ha import HAManager

        class _FakeCache:
            def get(self, text, **_kw):
                return f"pcm:{text}".encode("utf-8")

        HAManager._filler_bags.clear()
        HAManager._last_filler_phrase = ""
        cache = _FakeCache()

        # Verify tool-category routing
        p_cal, _ = HAManager._pick_cached_filler(["calendar_control"], cache, "spk")
        self.assertIn(p_cal, HAManager.THINKING_FILLER_POOLS["calendar"])
        p_w, _ = HAManager._pick_cached_filler(["get_weather"], cache, "spk")
        self.assertIn(p_w, HAManager.THINKING_FILLER_POOLS["weather"])
        p_s, _ = HAManager._pick_cached_filler(["web_search"], cache, "spk")
        self.assertIn(p_s, HAManager.THINKING_FILLER_POOLS["search"])
        p_m, _ = HAManager._pick_cached_filler(["recall_memory"], cache, "spk")
        self.assertIn(p_m, HAManager.THINKING_FILLER_POOLS["memory"])
        p_h, _ = HAManager._pick_cached_filler(["homeassistant__GetLiveContext"], cache, "spk")
        self.assertIn(p_h, HAManager.THINKING_FILLER_POOLS["home"])

        # Verify zero consecutive duplicates across 12 picks in same category
        prev = ""
        for _ in range(12):
            phrase, _ = HAManager._pick_cached_filler(["web_search"], cache, "spk")
            self.assertNotEqual(phrase, prev)
            prev = phrase

    async def test_proactive_start_conversation_and_barge_in_modes(self):
        from core.ha_conversation import HAAssistConversationController

        # 1) mode="start_conversation" (uninterrupted) -> opens follow-up mic with 8s timeout
        ctrl1 = HAAssistConversationController()
        played1: list[str] = []
        loop_calls1: list[tuple[bool, int | None]] = []

        async def _play1(q, **_kw):
            while True:
                item = await q.get()
                if item is None:
                    break
                played1.append(item)
            return False

        async def _loop1(*, skip_initial_cue=False):
            loop_calls1.append((skip_initial_cue, ctrl1._next_turn_timeout))

        ctrl1._barge_in_enabled = lambda: True  # type: ignore[method-assign]
        ctrl1._play_tts_stream = _play1  # type: ignore[method-assign]
        ctrl1._conversation_loop = _loop1  # type: ignore[method-assign]
        res1 = await ctrl1.start_proactive("提醒你该给绿植浇水啦", mode="start_conversation", followup_timeout=8)
        self.assertTrue(res1["ok"])
        self.assertTrue(res1["entered_followup"])
        self.assertEqual(played1, ["提醒你该给绿植浇水啦"])
        self.assertEqual(loop_calls1, [(True, 8)])
        self.assertFalse(ctrl1.is_active())

        # 2) mode="announce" (uninterrupted) -> plays and exits without opening follow-up mic
        ctrl2 = HAAssistConversationController()
        loop_calls2: list[bool] = []
        ctrl2._barge_in_enabled = lambda: True  # type: ignore[method-assign]
        ctrl2._play_tts_stream = _play1  # type: ignore[method-assign]

        async def _loop2(*, skip_initial_cue=False):
            loop_calls2.append(skip_initial_cue)

        ctrl2._conversation_loop = _loop2  # type: ignore[method-assign]
        res2 = await ctrl2.start_proactive("单向通知消息", mode="announce")
        self.assertTrue(res2["ok"])
        self.assertFalse(res2["entered_followup"])
        self.assertEqual(loop_calls2, [])

        # 3) mode="announce" interrupted mid-playback -> seamlessly enters conversation loop
        ctrl3 = HAAssistConversationController()
        loop_calls3: list[bool] = []

        async def _play_interrupted(q, **_kw):
            return True

        async def _loop3(*, skip_initial_cue=False):
            loop_calls3.append(skip_initial_cue)

        ctrl3._barge_in_enabled = lambda: True  # type: ignore[method-assign]
        ctrl3._play_tts_stream = _play_interrupted  # type: ignore[method-assign]
        ctrl3._conversation_loop = _loop3  # type: ignore[method-assign]
        res3 = await ctrl3.start_proactive("提醒你开会啦", mode="announce")
        self.assertTrue(res3["ok"])
        self.assertTrue(res3["interrupted"])
        self.assertTrue(res3["entered_followup"])
        self.assertEqual(loop_calls3, [True])

    def test_tts_v3_instructions_and_prosody_use_bracket_tags(self) -> None:
        from unittest import mock
        import numpy as np
        from core.ha import HAManager
        from core.ha_conversation import _compute_utterance_prosody

        with mock.patch.dict(os.environ, {"DOUBAO_TTS_INSTRUCTIONS": "[warm],[relaxed]"}, clear=False):
            _, _, _, _, ins = HAManager._resolve_tts_runtime_params(tts_speaker="multi_female_tuanzi_v3_uranus_bigtts")
        self.assertEqual(ins, ["[warm]", "[relaxed]"])

        quiet_pcm = (np.ones(16000, dtype=np.int16) * 200).tobytes()
        night = _compute_utterance_prosody(quiet_pcm, "晚安", {"is_quiet_night": True})
        self.assertIsNotNone(night)
        assert night is not None
        self.assertTrue(all(t.startswith("[") and t.endswith("]") for t in night["instructions"]))

    async def test_bidi_ws_error_fallback_replays_without_deadlock_and_refreshes_stale_ws(self) -> None:
        import asyncio
        import time as _time
        import aiohttp
        from unittest import mock
        from core.ha_conversation import HAAssistConversationController
        from core.services.tts.doubao_bidi import CachedPcmChunk, DoubaoBidiSession

        class _ErrWS:
            closed = False
            def __init__(self) -> None:
                self.sent: list[dict] = []
                self._err_sent = False
            async def send_json(self, obj: dict) -> None:
                self.sent.append(obj)
            async def receive(self):
                if not self._err_sent:
                    self._err_sent = True
                    return mock.Mock(
                        type=aiohttp.WSMsgType.TEXT,
                        data=json.dumps({"event": "error", "error": {"code": "internal_error"}}),
                    )
                return mock.Mock(type=aiohttp.WSMsgType.CLOSED)
            async def close(self) -> None:
                self.closed = True

        # 1) Regression for 2026-12-20 11:21:07: cached filler + WS internal_error after EOF
        #    must replay the unplayed reply via HTTP TTS and NEVER deadlock on sentence_queue.get()!
        sess = DoubaoBidiSession(api_key="k", speaker="multi_female_tuanzi_v3_uranus_bigtts")
        sess._ws = _ErrWS()
        sess._ready_ok = True
        sess._ready_at = _time.monotonic()
        sess._ready_event.set()
        sess._connect_task = asyncio.create_task(asyncio.sleep(0))

        q: asyncio.Queue = asyncio.Queue()
        q.put_nowait(CachedPcmChunk(text="我看一下家里设备", pcm=b"\x01\x00" * 400))
        q.put_nowait("调好啦，卧室空调风速开到最大了。")
        q.put_nowait(None)

        ctrl = HAAssistConversationController()
        ctrl._barge_in_enabled = lambda: False  # type: ignore[method-assign]
        http_replayed: list[str] = []

        class _FakeBackend:
            @staticmethod
            def get_tts_speaker_for_session_key():
                return "multi_female_tuanzi_v3_uranus_bigtts"
            @staticmethod
            async def play_response_with_tts(text, **_kw):
                http_replayed.append(text)
                return True

        ctrl.backend = _FakeBackend()  # type: ignore[assignment]

        class _FakePlayer:
            def __init__(self, **_kw): pass
            async def push(self, _pcm): pass
            def close_input(self): pass
            async def finish(self): pass

        import open_xiaoai_server
        with mock.patch.object(open_xiaoai_server, "PcmStreamPlayer", _FakePlayer):
            interrupted = await asyncio.wait_for(
                ctrl._play_tts_stream(q, bidi_session=sess),
                timeout=2.0,
            )

        self.assertFalse(interrupted)
        self.assertEqual(http_replayed, ["调好啦，卧室空调风速开到最大了。"])
        self.assertTrue(sess.eof_seen)

        # 2) Stale pre-warmed WS (> max_idle_before_first_text_s) refreshes cleanly before 1st text
        sess2 = DoubaoBidiSession(api_key="k", speaker="multi_female_tuanzi_v3_uranus_bigtts")
        old_ws = _ErrWS()
        sess2._ws = old_ws
        sess2._ready_ok = True
        sess2._ready_at = _time.monotonic() - 10.0
        sess2._ready_event.set()
        sess2._connect_task = asyncio.create_task(asyncio.sleep(0))
        reconnected = []

        async def _fake_reconnect():
            reconnected.append(True)
            sess2._ws = _ErrWS()
            sess2._ready_ok = True
            sess2._ready_at = _time.monotonic()
            sess2._ready_event.set()

        sess2._connect_and_init = _fake_reconnect  # type: ignore[method-assign]
        ok = await sess2.ensure_fresh_ready()
        self.assertTrue(ok)
        self.assertTrue(old_ws.closed)
        self.assertEqual(reconnected, [True])


if __name__ == "__main__":
    unittest.main()
