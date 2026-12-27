"""Regression tests for ExternalHubClient, Bearer auth, and /api/announce arbitration."""

from __future__ import annotations

from datetime import datetime
import json
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from aiohttp.test_utils import AioHTTPTestCase

import tests._helpers  # noqa: F401 - ensures project root & dev-host native shim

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

    async def test_health_open_announce_sync_refusal_and_speaker_control_contract(self):
        from core.services.speaker import CommandResult, SpeakerManager

        resp_h = await self.client.get("/api/health")
        self.assertEqual(resp_h.status, 200)

        resp_noauth = await self.client.post("/api/announce", json={"text": "hello"})
        self.assertEqual(resp_noauth.status, 401)

        hdrs = {"Authorization": "Bearer test-secret-token"}

        # 1) Speaker disconnected -> explicit HTTP 503 (never fake 202)
        with patch("core.services.api_server.get_speaker", return_value=None):
            resp_disc = await self.client.post("/api/announce", json={"text": "提醒"}, headers=hdrs)
            self.assertEqual(resp_disc.status, 503)
            self.assertFalse((await resp_disc.json())["ok"])

        # 2) Quiet hours -> explicit HTTP 409 refusal (no write-only black-hole queue)
        fake_spk = SpeakerManager()
        shell_log: list[str] = []
        vol_box = [80]

        async def _fake_run_shell(cmd: str, timeout: int = 10000):
            shell_log.append(cmd)
            if "player_get_play_status" in cmd or "volume_get" in cmd:
                return CommandResult(json.dumps({"info": json.dumps({"volume": vol_box[0]})}), "", 0)
            if cmd.startswith("mphelper volume_set "):
                target = int(cmd.split()[-1])
                if target == 99:
                    return CommandResult('{"code": 1, "msg": "hardware err"}', "", 0)
                vol_box[0] = target
                return CommandResult('{"code": 0}', "", 0)
            return CommandResult('{"code": 0}', "", 0)

        fake_spk.run_shell = _fake_run_shell  # type: ignore[method-assign]

        with patch("core.services.api_server.get_speaker", return_value=fake_spk), \
             patch("core.services.api_server.is_in_quiet_hours", return_value=True):
            resp_quiet = await self.client.post(
                "/api/announce",
                json={"text": "深夜提醒", "priority": "normal", "job_id": "job-1"},
                headers=hdrs,
            )
            self.assertEqual(resp_quiet.status, 409)
            body = await resp_quiet.json()
            self.assertFalse(body["ok"])
            self.assertEqual(body["status"], "quiet_hours")

        # 3) Playback accepted -> synchronous handshake returns HTTP 200 ok=True
        async def _fake_start_proactive(text, **kw):
            cb = kw.get("on_playback_started")
            if cb:
                cb()
            return {"ok": True}

        with patch("core.services.api_server.get_speaker", return_value=fake_spk), \
             patch("core.services.api_server.is_in_quiet_hours", return_value=False), \
             patch("core.wakeup_session.EventManager.is_ha_conversation_active", return_value=False), \
             patch("core.wakeup_session.EventManager.start_proactive_conversation", side_effect=_fake_start_proactive):
            resp_ok = await self.client.post(
                "/api/announce",
                json={"text": "客厅温度偏低", "priority": "normal", "job_id": "job-2"},
                headers=hdrs,
            )
            self.assertEqual(resp_ok.status, 200)
            b_ok = await resp_ok.json()
            self.assertTrue(b_ok["ok"])
            self.assertEqual(b_ok["status"], "playing")

        # 4) Synchronous closed-loop /api/speaker/state & /api/speaker/control contract
        with patch("core.services.api_server.get_speaker", return_value=fake_spk):
            r_state = await self.client.get("/api/speaker/state", headers=hdrs)
            self.assertEqual(r_state.status, 200)
            self.assertEqual((await r_state.json())["volume"], 80)

            r_set = await self.client.post(
                "/api/speaker/control", json={"action": "volume_set", "value": 50}, headers=hdrs
            )
            self.assertEqual(r_set.status, 200)
            b_set = await r_set.json()
            self.assertTrue(b_set["ok"])
            self.assertEqual(b_set["before_volume"], 80)
            self.assertEqual(b_set["after_volume"], 50)

            r_down = await self.client.post(
                "/api/speaker/control", json={"action": "volume_down", "value": 20}, headers=hdrs
            )
            self.assertEqual(r_down.status, 200)
            b_down = await r_down.json()
            self.assertEqual(b_down["before_volume"], 50)
            self.assertEqual(b_down["after_volume"], 30)

            # Missing value on volume_set -> HTTP 400 (never silently defaults!)
            r_bad = await self.client.post(
                "/api/speaker/control", json={"action": "volume_set", "value": None}, headers=hdrs
            )
            self.assertEqual(r_bad.status, 400)
            self.assertFalse((await r_bad.json())["ok"])

            # Non-zero JSON code from mphelper -> HTTP 502 ok=False
            r_fail = await self.client.post(
                "/api/speaker/control", json={"action": "volume_set", "value": 99}, headers=hdrs
            )
            self.assertEqual(r_fail.status, 502)
            self.assertFalse((await r_fail.json())["ok"])


class TestExternalHubClient(unittest.IsolatedAsyncioTestCase):
    async def test_chat_stream_parses_ndjson_events(self):
        ndjson_lines = [
            json.dumps({"type": "tts_mood", "mood": "gentle", "instructions": ["[soft]", "[gentle]"]}).encode() + b"\n",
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

        fillers, clauses, moods = [], [], []
        with patch.dict(os.environ, {"HUB_BASE_URL": "http://127.0.0.1:9100", "HUB_API_TOKEN": "tok"}), \
             patch.object(ExternalHubClient, "_get_session", new=AsyncMock(return_value=fake_session)):
            reply = await ExternalHubClient.chat_stream(
                "明天有什么日程",
                session_key="default",
                on_tool_start=lambda t: fillers.append(t),
                on_sentence=lambda c: clauses.append(c),
                on_mood=lambda m, ins: moods.append((m, ins)),
                upstream_ms=1120.4,
            )
        self.assertEqual(reply, "明天下午两点半有日程。")
        self.assertEqual(fake_session.post.call_args.kwargs["json"]["upstream_ms"], 1120.4)
        self.assertEqual(moods, [("gentle", ["[soft]", "[gentle]"])])
        self.assertEqual(ExternalHubClient.last_tts_mood, "gentle")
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
        HAManager._recent_filler_phrases.clear()
        cache = _FakeCache()
        for cat, pool in HAManager.THINKING_FILLER_POOLS.items():
            self.assertGreaterEqual(len(pool), 5, f"pool {cat} should have >=5 phrases")

        # Verify fine-grained tool-action & alias routing across all 12 pools
        p_cal, _ = HAManager._pick_cached_filler(["calendar_control"], cache, "spk")
        self.assertIn(p_cal, HAManager.THINKING_FILLER_POOLS["cal_read"])
        p_cal_w, _ = HAManager._pick_cached_filler([], cache, "spk", category="cal_write")
        self.assertIn(p_cal_w, HAManager.THINKING_FILLER_POOLS["cal_write"])
        p_cal_alias, _ = HAManager._pick_cached_filler([], cache, "spk", category="calendar")
        self.assertIn(p_cal_alias, HAManager.THINKING_FILLER_POOLS["cal_read"])
        p_w, _ = HAManager._pick_cached_filler(["get_weather"], cache, "spk")
        self.assertIn(p_w, HAManager.THINKING_FILLER_POOLS["weather"])
        p_s, _ = HAManager._pick_cached_filler(["web_search"], cache, "spk")
        self.assertIn(p_s, HAManager.THINKING_FILLER_POOLS["search"])
        p_mr, _ = HAManager._pick_cached_filler(["recall_memory"], cache, "spk")
        self.assertIn(p_mr, HAManager.THINKING_FILLER_POOLS["mem_recall"])
        p_ms, _ = HAManager._pick_cached_filler(["save_memory"], cache, "spk")
        self.assertIn(p_ms, HAManager.THINKING_FILLER_POOLS["mem_save"])
        p_h, _ = HAManager._pick_cached_filler(["homeassistant__GetLiveContext"], cache, "spk")
        self.assertIn(p_h, HAManager.THINKING_FILLER_POOLS["home_query"])
        p_l, _ = HAManager._pick_cached_filler(["light__HassLightSet"], cache, "spk")
        self.assertIn(p_l, HAManager.THINKING_FILLER_POOLS["light_adjust"])
        p_l_alias, _ = HAManager._pick_cached_filler([], cache, "spk", category="home_light")
        self.assertIn(p_l_alias, HAManager.THINKING_FILLER_POOLS["light_adjust"])
        p_ac, _ = HAManager._pick_cached_filler(["climate__HassClimateSetTemperature"], cache, "spk")
        self.assertIn(p_ac, HAManager.THINKING_FILLER_POOLS["ac_adjust"])
        p_ac_alias, _ = HAManager._pick_cached_filler([], cache, "spk", category="home_ac")
        self.assertIn(p_ac_alias, HAManager.THINKING_FILLER_POOLS["ac_adjust"])
        for sub_cat in (
            "light_on", "light_off", "light_dim", "light_color", "light_adjust",
            "ac_on", "ac_off", "ac_heat", "ac_cool", "ac_temp_up", "ac_temp_down", "ac_wind_swing", "ac_adjust",
        ):
            p_sub, _ = HAManager._pick_cached_filler([], cache, "spk", category=sub_cat)
            self.assertIn(p_sub, HAManager.THINKING_FILLER_POOLS[sub_cat])
        p_act, _ = HAManager._pick_cached_filler(["intent__HassTurnOff"], cache, "spk")
        self.assertIn(p_act, HAManager.THINKING_FILLER_POOLS["home_act"])
        p_setup, _ = HAManager._pick_cached_filler(["dispatch_hub_task"], cache, "spk")
        self.assertIn(p_setup, HAManager.THINKING_FILLER_POOLS["setup"])
        p_setup_cat, _ = HAManager._pick_cached_filler([], cache, "spk", category="setup")
        self.assertIn(p_setup_cat, HAManager.THINKING_FILLER_POOLS["setup"])
        p_cat, _ = HAManager._pick_cached_filler([], cache, "spk", category="home_act")
        self.assertIn(p_cat, HAManager.THINKING_FILLER_POOLS["home_act"])
        self.assertNotIn("让我想一下", HAManager.THINKING_FILLER_POOLS["general"])
        self.assertNotIn("等下哈", HAManager.THINKING_FILLER_PHRASES)
        self.assertNotIn("我看下天气预报", HAManager.THINKING_FILLER_PHRASES)
        # Guard against waiting words ("等/稍等") or lookup phrasing inside the 17 action pools
        self.assertEqual(len(HAManager.ACT_FILLER_CATEGORIES), 17)
        for act_cat in HAManager.ACT_FILLER_CATEGORIES:
            pool = HAManager.THINKING_FILLER_POOLS[act_cat]
            self.assertEqual(len(pool), len(set(pool)), f"duplicate phrase in {act_cat}")
            for p in pool:
                self.assertNotIn("等", p, f"Action pool {act_cat} must never make user wait: {p!r}")
                self.assertNotIn("看下灯光", p)
                self.assertNotIn("看下空调", p)

        # Guard against verb anomalies, ticket-jargon, servile tone, or stiff phrasing
        all_cached_speech = (*HAManager.THINKING_FILLER_PHRASES, *HAManager.WAKEUP_ACK_PHRASES)
        for banned in (
            "翻下天气", "翻下安排", "上网翻一下", "琢磨一下", "处理下", "配一下", "配好",
            "存进备忘", "理一下头绪", "瞄一眼", "看屋里", "看下屋里", "看一眼屋里", "看看屋里",
            "操作下", "光色", "明暗", "核对", "退下", "检查下空调", "安排上",
        ):
            self.assertFalse(
                any(banned in p for p in all_cached_speech),
                f"Banned awkward phrase fragment {banned!r} found in cached speech pools",
            )

        # Verify Layer-1 vs Layer-2 deterministic ack deduplication
        self.assertEqual(
            HAManager.strip_redundant_ack_prefix("好，工作灯开回来了。", "light_on", "好，我帮你把灯打开"),
            "工作灯开回来了。",
        )
        self.assertEqual(
            HAManager.strip_redundant_ack_prefix("好嘞，卧室工作灯已关。", "light_off", "行，我这就去关灯"),
            "卧室工作灯已关。",
        )
        self.assertEqual(
            HAManager.strip_redundant_ack_prefix("行，已经帮你把床头灯关掉了。", "light_off", "没问题，把灯关了"),
            "已经帮你把床头灯关掉了。",
        )
        self.assertEqual(
            HAManager.strip_redundant_ack_prefix("OK，卧室空调调到25度了。", "ac_temp_down", "好，我把温度调低点"),
            "卧室空调调到25度了。",
        )
        self.assertEqual(
            HAManager.strip_redundant_ack_prefix("好，关了。", "light_off", "好嘞，这就给你关灯"),
            "关了。",
        )
        # Layer-2 completion markers MUST be preserved untouched
        for keep in (
            "好了，空调调到25度了。",
            "好啦，工作灯调到最暖的2700K了。",
            "OK了，空调调好了，已经调到25度。",
            "搞定，工作灯开回来了。",
            "行了，定在明天八点十分。",
            "开好了，制热28度。",
            "工作灯调到最暖的2700K了。",
            "卧室空调这会儿离线了，没调成功。",
            "好的。",
            "好暖和呀，这下舒服了。",
        ):
            self.assertEqual(
                HAManager.strip_redundant_ack_prefix(keep, "ac_adjust", "好，我帮你调下空调"),
                keep,
            )
        # Non-action (query) filler: only strip exact same-root opener
        self.assertEqual(
            HAManager.strip_redundant_ack_prefix("嗯，我记得蓝湖柏每周三浇水。", "mem_recall", "嗯，让我想想"),
            "我记得蓝湖柏每周三浇水。",
        )
        self.assertEqual(
            HAManager.strip_redundant_ack_prefix("嗯，这个问题挺有意思的。", "search", "稍等，我帮你查查"),
            "嗯，这个问题挺有意思的。",
        )

        # Verify zero repeats within 2 consecutive turns across 18 picks in same category
        HAManager._filler_bags.clear()
        HAManager._last_filler_phrase = ""
        HAManager._recent_filler_phrases.clear()
        drawn = [HAManager._pick_cached_filler(["web_search"], cache, "spk")[0] for _ in range(18)]
        self.assertEqual(len(set(drawn[:6])), 6)
        for i in range(1, len(drawn)):
            self.assertNotEqual(drawn[i], drawn[i - 1])
            if i >= 2:
                self.assertNotEqual(drawn[i], drawn[i - 2])

    async def test_process_via_external_hub_dedups_ack_only_when_filler_was_pushed(self):
        from core.ha import HAManager
        from core.services.tts.doubao_bidi import CachedPcmChunk

        class _FakeCache:
            def get(self, text, **_kw):
                return f"pcm:{text}".encode("utf-8")

        # Case 1: Action filler pushed -> first clause drops redundant "好，", Layer-2 tail stays intact
        emitted_with_filler: list = []

        async def _fake_stream_with_filler(text, *, session_key="default", on_tool_start=None, on_sentence=None, **_kw):
            if on_tool_start:
                on_tool_start(["intent__HassTurnOn"], "light_on")
            if on_sentence:
                on_sentence("好，工作灯开回来了。")
                on_sentence("好，剩下的也弄完了。")  # 2nd clause never touched
            return "好，工作灯开回来了。"

        with patch.object(HAManager, "_get_tts_cache", return_value=_FakeCache()), \
             patch.object(HAManager, "_resolve_tts_runtime_params", return_value=("k", "spk", 1.0, 1.0, None)), \
             patch.object(ExternalHubClient, "chat_stream", side_effect=_fake_stream_with_filler):
            await HAManager._process_via_external_hub("打开灯", on_sentence=emitted_with_filler.append)

        self.assertIsInstance(emitted_with_filler[0], CachedPcmChunk)
        self.assertEqual(emitted_with_filler[1], "工作灯开回来了。")
        self.assertEqual(emitted_with_filler[2], "好，剩下的也弄完了。")

        # Case 2: No filler pushed -> first clause keeps "好，工作灯开回来了。" untouched
        emitted_no_filler: list = []

        async def _fake_stream_no_filler(text, *, session_key="default", on_tool_start=None, on_sentence=None, **_kw):
            if on_sentence:
                on_sentence("好，工作灯开回来了。")
            return "好，工作灯开回来了。"

        with patch.object(ExternalHubClient, "chat_stream", side_effect=_fake_stream_no_filler):
            await HAManager._process_via_external_hub("打开灯", on_sentence=emitted_no_filler.append)

        self.assertEqual(emitted_no_filler, ["好，工作灯开回来了。"])

        # Case 3: Dynamic 4B bridge event -> emits DynamicBridgeChunk & still dedups fallback Layer-1 ack
        from core.services.tts.doubao_bidi import DynamicBridgeChunk

        emitted_bridge: list = []

        async def _fake_stream_with_bridge(text, *, session_key="default", on_bridge=None, on_sentence=None, **_kw):
            if on_bridge:
                on_bridge("好，给你调到24度")
            if on_sentence:
                on_sentence("嗯，调到24度了。")
            return "嗯，调到24度了。"

        with patch.object(ExternalHubClient, "chat_stream", side_effect=_fake_stream_with_bridge):
            await HAManager._process_via_external_hub("调到24度", on_sentence=emitted_bridge.append)

        self.assertIsInstance(emitted_bridge[0], DynamicBridgeChunk)
        self.assertEqual(emitted_bridge[0].text, "好，给你调到24度")
        self.assertEqual(emitted_bridge[1], "调到24度了。")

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

    async def test_dynamic_tts_mood_swaps_prewarmed_ws_and_respects_quiet_night(self):
        import asyncio
        from core.ha_conversation import HAAssistConversationController

        class _FakeBidi:
            def __init__(self, instructions):
                self.instructions = list(instructions or [])
                self.warmed = False
                self.aborted = False
            def start_warmup(self):
                self.warmed = True
            async def abort(self):
                self.aborted = True

        created: list[_FakeBidi] = []

        class _FakeBackend:
            @staticmethod
            def build_bidi_tts_session(prosody=None):
                b = _FakeBidi((prosody or {}).get("instructions"))
                created.append(b)
                return b

        ctrl = object.__new__(HAAssistConversationController)
        ctrl.backend = _FakeBackend()  # type: ignore[assignment]

        # 1) Normal turn: Hub tts_mood swaps pre-warmed WS before 1st clause arrives
        old_bs = _FakeBidi(["[warm]", "[relaxed]"])
        box = {"prosody": None, "bidi_session": old_bs}
        streamed = [False]
        cb = ctrl._make_mood_updater(box, streamed, supports_streaming=True)
        cb("gentle", ["[soft]", "[gentle]"])
        await asyncio.sleep(0)
        self.assertTrue(old_bs.aborted)
        self.assertIs(box["bidi_session"], created[-1])
        self.assertTrue(created[-1].warmed)
        self.assertEqual(box["prosody"]["instructions"], ["[soft]", "[gentle]"])

        # 2) Quiet-night / soft_voice acoustic entrainment caps cheerful -> warm (never loud/jarring) and preserves audible gentle envelope
        qn_bs = _FakeBidi(["[soft]", "[gentle]"])
        qn_box = {
            "prosody": {"mode": "quiet_night", "volume": 0.90, "speed": 0.96, "acoustic_soft": True, "instructions": ["[soft]", "[gentle]"]},
            "bidi_session": qn_bs,
        }
        cb_qn = ctrl._make_mood_updater(qn_box, [False], supports_streaming=True)
        cb_qn("cheerful", ["[cheerful]", "[warm]"])
        await asyncio.sleep(0)
        self.assertEqual(qn_box["prosody"]["instructions"], ["[warm]", "[relaxed]"])
        self.assertAlmostEqual(qn_box["prosody"]["volume"], 0.90, places=2)
        self.assertNotIn("[whispering]", qn_box["prosody"]["instructions"])

        # 3) After 1st clause is already streamed, late mood event is ignored cleanly
        late_bs = _FakeBidi(["[warm]", "[relaxed]"])
        late_box = {"prosody": None, "bidi_session": late_bs}
        cb_late = ctrl._make_mood_updater(late_box, [True], supports_streaming=True)
        cb_late("cheerful", ["[cheerful]", "[warm]"])
        await asyncio.sleep(0)
        self.assertFalse(late_bs.aborted)

    def test_wakeup_act_pools_and_session_prosody_continuity(self) -> None:
        import numpy as np
        from core.ha import HAManager
        from core.ha_conversation import SessionProsodyTracker

        # 1) Adjacency-pair wakeup ack matching ("在吗辰辰" -> presence pool, NEVER "怎么啦？"/"干嘛呀？"/"咋啦？")
        self.assertEqual(HAManager.classify_wakeup_act("在吗辰辰"), "presence")
        self.assertEqual(HAManager.classify_wakeup_act("你好辰辰"), "greeting")
        self.assertEqual(HAManager.classify_wakeup_act("来辰辰"), "summon")
        self.assertEqual(HAManager.classify_wakeup_act("诶辰辰"), "call")
        self.assertEqual(HAManager.classify_wakeup_act("哎辰辰"), "call")
        self.assertEqual(HAManager.classify_wakeup_act("辰辰辰辰"), "call")

        HAManager._wakeup_bags.clear()
        HAManager._recent_wakeup_phrases.clear()
        presence_picks = [HAManager.pick_wakeup_reply("在吗辰辰") for _ in range(8)]
        for p in presence_picks:
            self.assertIn(p, HAManager.WAKEUP_ACT_POOLS["presence"])
            self.assertNotIn("怎么", p)
            self.assertNotIn("干嘛", p)
            self.assertNotIn("咋啦", p)
        # Anti-repeat: no two consecutive presence acks are identical
        for i in range(1, len(presence_picks)):
            self.assertNotEqual(presence_picks[i], presence_picks[i - 1])

        summon_pick = HAManager.pick_wakeup_reply("来辰辰")
        self.assertIn(summon_pick, HAManager.WAKEUP_ACT_POOLS["summon"])
        greet_pick = HAManager.pick_wakeup_reply("你好辰辰")
        self.assertIn(greet_pick, HAManager.WAKEUP_ACT_POOLS["greeting"])

        # 2) SessionProsodyTracker: smooth continuity across light toggle & closing "好的"/"拜拜"
        tracker = SessionProsodyTracker()
        normal_pcm = (np.ones(16000, dtype=np.int16) * 4000).tobytes()

        # Turn 1: quiet night (lights off at 00:53) -> gentle audible voice (vol=0.90, [soft],[gentle])
        p1 = tracker.begin_turn(normal_pcm, "你这不是最低", {"is_quiet_night": True})
        self.assertIsNotNone(p1)
        assert p1 is not None
        self.assertAlmostEqual(p1["volume"], 0.90, places=2)
        self.assertEqual(p1["instructions"], ["[soft]", "[gentle]"])
        tracker.commit_turn(p1)

        # Turn 2: light just turned back ON (is_quiet_night=False) + short neutral closing "好的。"
        # Volume glides smoothly (0.95, NOT snap to 1.00!) and carries gentle tone on closing turn!
        p2 = tracker.begin_turn(normal_pcm, "好的。", {"is_quiet_night": False})
        self.assertIsNotNone(p2)
        assert p2 is not None
        self.assertAlmostEqual(p2["volume"], 0.95, places=2)
        self.assertEqual(p2["instructions"], ["[soft]", "[gentle]"])
        p2_after_warm = tracker.apply_semantic_mood(p2, "warm", ["[warm]", "[relaxed]"])
        self.assertEqual(p2_after_warm["instructions"], ["[soft]", "[gentle]"])
        tracker.commit_turn(p2_after_warm)

        # Turn 3: user shifts to playful banter in a normal room -> cheerful expressiveness works immediately!
        p3 = tracker.begin_turn(normal_pcm, "哈哈你也太逗了", {"is_quiet_night": False})
        p3_cheer = tracker.apply_semantic_mood(p3, "cheerful", ["[cheerful]", "[warm]"])
        self.assertEqual(p3_cheer["instructions"], ["[cheerful]", "[warm]"])
        tracker.commit_turn(p3_cheer)
        self.assertEqual(tracker.gentle_carry_turns, 0)

    def test_reply_progress_slices_exact_heard_text_for_cjk_and_bilingual_barge_in(self):
        from core.services.audio.reply_progress import ReplyProgress

        # 1) Per-sentence exact boundaries (HTTP fallback / cached filler)
        rp = ReplyProgress(sample_rate=24000)
        rp.add_sentence("今天广州晴天，")
        rp.add_audio_bytes(24000 * 2 * 2)  # 2.0s
        rp.end_sentence()
        rp.add_sentence("下午最高十八度，晚上降温记得加件外套。")
        rp.add_audio_bytes(24000 * 2 * 4)  # 4.0s (total 6.0s)
        rp.end_sentence()
        self.assertEqual(rp.spoken_text(0.0), "")
        self.assertEqual(rp.spoken_text(2.0), "今天广州晴天，")
        mid = rp.spoken_text(4.0)
        self.assertTrue(mid.startswith("今天广州晴天，下午最高"))
        self.assertNotIn("外套", mid)
        self.assertEqual(rp.spoken_text(10.0), "今天广州晴天，下午最高十八度，晚上降温记得加件外套。")

        # 2) Continuous bidirectional WS (no sentence_ends; 6s PCM across 3 clauses, interrupted at 1.5s)
        rp_ws = ReplyProgress(sample_rate=24000)
        rp_ws.add_sentence("客厅现在十六度。")
        rp_ws.add_sentence("湿度百分之五十五。")
        rp_ws.add_sentence("三盏植物灯都亮着呢。")
        rp_ws.add_audio_bytes(24000 * 2 * 6)  # 6.0s total pushed to buffer
        heard = rp_ws.spoken_text(1.5)
        self.assertTrue(heard.startswith("客厅现在"))
        self.assertNotIn("植物灯", heard)

        # 3) Bilingual ASCII word protection (never cut 'HomeAssistant' into 'HomeAss')
        rp_en = ReplyProgress(sample_rate=24000)
        rp_en.add_sentence("正在连接 HomeAssistant 接口")
        rp_en.add_audio_bytes(24000 * 2 * 4)
        rp_en.end_sentence()
        cut = rp_en.spoken_text(2.0)
        self.assertNotIn("HomeAss", cut)

        # 4) Cached filler isolation: filler PCM offsets timeline without polluting spoken_text
        rp_fill = ReplyProgress(sample_rate=24000)
        rp_fill.add_filler_bytes(24000 * 2 * 1)  # 1.0s cached filler ("稍等一下")
        rp_fill.add_sentence("明早最低四度，")
        rp_fill.add_sentence("后天回暖到八度。")
        rp_fill.add_audio_bytes(24000 * 2 * 4)  # 4.0s real reply PCM
        self.assertEqual(rp_fill.spoken_text(0.8), "")  # interrupted during filler -> 0 reply text heard
        mid_after_filler = rp_fill.spoken_text(3.0)  # 2.0s into actual 4.0s reply
        self.assertIn("明早最低四度", mid_after_filler)
        self.assertNotIn("八度", mid_after_filler)

    async def test_unified_atmosphere_passthrough_l0_delegation_and_kws_symmetry(self):
        from pathlib import Path
        from core.ha_conversation import _get_live_room_atmosphere
        from core.services.l0_router import match_l0_command
        from core.services.audio.kws.keywords import expand_homophone_keywords

        # 1) ExternalHubClient has NO legacy speaker_action side-channel
        self.assertFalse(hasattr(ExternalHubClient, "_exec_speaker_action"))

        # 2) /v1/voice/context caches Hub WorldState atmosphere directly (zero dead tools.py cache)
        fake_resp = MagicMock()
        fake_resp.status = 200
        fake_resp.json = AsyncMock(return_value={
            "ok": True,
            "dialog_ctx": [{"user": "晚安", "assistant": "晚安呀"}],
            "atmosphere": {"hour": 2, "is_late_night": True, "is_quiet_night": True, "bedroom_lights_off": True},
        })

        class _Ctx:
            async def __aenter__(self): return fake_resp
            async def __aexit__(self, *a): return False

        fake_sess = MagicMock()
        fake_sess.get = MagicMock(return_value=_Ctx())
        with patch.dict(os.environ, {"HUB_BASE_URL": "http://127.0.0.1:9100"}), \
             patch.object(ExternalHubClient, "_get_session", new=AsyncMock(return_value=fake_sess)):
            ctx = await ExternalHubClient.get_recent_dialog_context("voice_main", limit=4)
            self.assertEqual(len(ctx), 1)
            atmo = _get_live_room_atmosphere()
            self.assertTrue(atmo["is_quiet_night"])
            self.assertTrue(atmo["bedroom_lights_off"])

        # 3) When Hub is active (include_volume=False), L0 only intercepts audio floor interrupts, NOT volume
        self.assertIsNone(match_l0_command("音量调到50", include_volume=False))
        self.assertIsNone(match_l0_command("声音小一点", include_volume=False))
        self.assertEqual(match_l0_command("停一下", include_volume=False).kind, "pause")
        self.assertEqual(match_l0_command("静音", include_volume=False).kind, "mute")
        self.assertEqual(match_l0_command("音量调到50", include_volume=True).kind, "volume_set")

        # 4) Symmetric KWS expansion for 哎辰辰 / 诶辰辰 covers 爱晨晨 & 哎晨晨
        tokens_p = Path(__file__).resolve().parents[1] / "core/models/tokens.txt"
        if tokens_p.is_file():
            expanded = [v for v, _tag, _s in expand_homophone_keywords(["哎辰辰", "诶辰辰"], str(tokens_p))]
            self.assertIn("爱晨晨", expanded)
            self.assertIn("哎晨晨", expanded)
            self.assertIn("爱陈陈", expanded)

    async def test_duplex_frame_clock_overlap_and_silent_turn_action_protocol(self):
        from core.services.audio.duplex_clock import DuplexFrameClock

        # 1) DuplexFrameClock: single frame_id timeline + lossless tail-overlap extraction
        clock = DuplexFrameClock(frame_ms=32, overlap_ring_frames=20)
        self.assertTrue(clock.mark_playback_started())
        self.assertFalse(clock.mark_playback_started())  # idempotent rising edge
        quiet_frame = b"\x00\x00" * 512
        voiced_frame = b"\x10\x01" * 512
        for _ in range(12):
            clock.tick_input_frame(quiet_frame, is_voiced=False)
        self.assertIsNone(clock.extract_tail_overlap_pcm())
        # User starts speaking in the last 4 frames (~128ms) of playback tail
        for _ in range(4):
            clock.tick_input_frame(voiced_frame, is_voiced=True)
        overlap = clock.extract_tail_overlap_pcm(window_ms=480, min_voiced_frames=2, pre_roll_frames=3)
        self.assertIsNotNone(overlap)
        assert overlap is not None
        # 3 pre-roll quiet frames + 4 voiced frames = 7 frames = 7168 bytes
        self.assertEqual(len(overlap), 7 * 1024)
        self.assertGreaterEqual(clock.elapsed_since_playback_start(), 0.0)

        # 2) ExternalHubClient.chat_stream: TurnAction SILENCE & LISTEN return "" with last_error_kind=None
        async def _iter_lines(lines):
            for ln in lines:
                yield (ln + "\n").encode("utf-8")

        for act, ext_t in (("silence", None), ("listen", 10)):
            ev_lines = [
                json.dumps({"type": "turn_action", "action": act, **({"extend_timeout_s": ext_t} if ext_t else {})}),
                json.dumps({"type": "done", "track": f"duplex_{act}", "turn_action": act, "reply": "", "continue_conversation": True, **({"extend_timeout_s": ext_t} if ext_t else {})}),
            ]
            fake_resp = MagicMock()
            fake_resp.status = 200
            fake_resp.content = _iter_lines(ev_lines)

            class _Ctx:
                async def __aenter__(self): return fake_resp
                async def __aexit__(self, *a): return False

            fake_sess = MagicMock()
            fake_sess.post = MagicMock(return_value=_Ctx())
            with patch.dict(os.environ, {"HUB_BASE_URL": "http://127.0.0.1:9100"}), \
                 patch.object(ExternalHubClient, "_get_session", new=AsyncMock(return_value=fake_sess)):
                reply = await ExternalHubClient.chat_stream("测试", session_key="s_dup")
                self.assertEqual(reply, "")
                self.assertIsNone(ExternalHubClient.last_error_kind)
                self.assertEqual(ExternalHubClient.last_turn_action, act)
                self.assertEqual(ExternalHubClient.last_extend_timeout_s, ext_t)


if __name__ == "__main__":
    unittest.main()
