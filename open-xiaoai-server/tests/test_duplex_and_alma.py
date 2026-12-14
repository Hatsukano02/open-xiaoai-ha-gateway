"""Unit tests for exp/duplex-alma-10x Phase A & Phase B features."""

import asyncio
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

from aiohttp import web
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.ha import looks_like_home_intent
from core.ha_conversation import _compute_utterance_prosody, is_backchannel_utterance
from core.services.audio.smart_turn import SmartTurnDetector, extract_whisper_log_mel
from core.services.llm.memory import LocalMemoryStore, reset_memory_store
from core.services.llm.ocg import OCGClient
from core.services.llm.tools import _compute_room_atmosphere


class PhaseADuplexAndProsodyTest(unittest.TestCase):
    def test_smart_l1_home_intent_prefilter(self):
        # Smart home utterances should still hit L1 fast path
        self.assertTrue(looks_like_home_intent("打开客厅灯"))
        self.assertTrue(looks_like_home_intent("把卧室工作灯色温调到最低"))
        self.assertTrue(looks_like_home_intent("客厅温度多少"))
        self.assertTrue(looks_like_home_intent("空调调到26度"))
        # Pure conversational / calendar / weather utterances skip L1 round-trip
        self.assertFalse(looks_like_home_intent("刚才吃了一点锌镁片助眠"))
        self.assertFalse(looks_like_home_intent("今天好累呀"))
        self.assertFalse(looks_like_home_intent("明天上午有什么会"))
        self.assertFalse(looks_like_home_intent("广州明天会下雨吗"))

    def test_backchannel_vs_genuine_interruption_classifier(self):
        for bc in ("嗯", "嗯嗯", "哦哦", "对呀", "哈哈", "真的吗", "行吧", "ok"):
            self.assertTrue(is_backchannel_utterance(bc), f"expected backchannel: {bc}")
        for cut in ("停", "等一下", "不是的", "把客厅灯关了", "不对你听我说"):
            self.assertFalse(is_backchannel_utterance(cut), f"expected barge-in: {cut}")

    def test_acoustic_prosodic_entrainment(self):
        # Soft midnight whisper (RMS ~300) -> quiet_night soft slow tone
        soft_pcm = (np.ones(16000 * 2, dtype=np.int16) * 300).tobytes()
        p_night = _compute_utterance_prosody(
            soft_pcm, "帮我把灯关了吧", {"is_quiet_night": True, "is_late_night": True}
        )
        self.assertIsNotNone(p_night)
        self.assertEqual(p_night["mode"], "quiet_night")
        self.assertLess(p_night["speed"], 1.0)
        self.assertLess(p_night["volume"], 0.85)

        # Brisk daytime excited speech -> brisk_lively
        loud_pcm = (np.ones(16000, dtype=np.int16) * 2000).tobytes()
        p_day = _compute_utterance_prosody(
            loud_pcm, "哇你快看我刚买的新东西", {"is_quiet_night": False, "is_late_night": False}
        )
        self.assertIsNotNone(p_day)
        self.assertEqual(p_day["mode"], "brisk_lively")
        self.assertGreater(p_day["speed"], 1.0)

    def test_room_atmosphere_snapshot(self):
        parsed = [
            ("卧室", "床头灯", "light.bedside", "off", "", "", "", "", "", "", ""),
            ("客厅", "条形植物灯", "light.plant1", "on", "", "", "", "", "", "", ""),
            ("客厅", "温度计", "sensor.temp", "23.4", "temperature", "°C", "", "", "", "", ""),
            ("客厅", "湿度计", "sensor.hum", "84", "humidity", "%", "", "", "", "", ""),
        ]
        atmo = _compute_room_atmosphere(parsed)
        self.assertEqual(atmo["bedroom_lights_on"], 0)
        self.assertEqual(atmo["living_lights_on"], 1)
        self.assertAlmostEqual(atmo["temp_c"], 23.4)
        self.assertAlmostEqual(atmo["humidity_pct"], 84.0)
        self.assertIn("广州偏潮湿", atmo["summary"])


class PhaseBSmartTurnAndAlmaMemoryTest(unittest.TestCase):
    def test_whisper_log_mel_shape_and_smart_turn_inference(self):
        audio = np.zeros(16000 * 2, dtype=np.float32)
        feat = extract_whisper_log_mel(audio)
        self.assertEqual(feat.shape, (1, 80, 800))
        self.assertEqual(feat.dtype, np.float32)

        if SmartTurnDetector.is_available():
            pcm = (np.random.randn(16000 * 2) * 500).astype(np.int16).tobytes()
            prob = SmartTurnDetector.predict_pcm(pcm)
            self.assertIsNotNone(prob)
            self.assertGreaterEqual(prob, 0.0)
            self.assertLessEqual(prob, 1.0)

    def test_alma_open_loops_idioculture_and_shared_third_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalMemoryStore(memory_dir=tmp)
            ref = datetime(2026, 12, 14, 10, 0, tzinfo=timezone(timedelta(hours=8)))

            # 1. Open loops lifecycle: add -> active -> mention auto-transitions -> expired pruned
            r1 = store.add_open_loop(
                "龟背竹新盆", "新花盆预计周三前到货", window_days=5, now=ref
            )
            self.assertTrue(r1["ok"])
            active = store.get_active_open_loops(today="2026-12-16")
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0]["topic"], "龟背竹新盆")

            # Once assistant naturally mentions topic, loop becomes 'mentioned' (never nags twice!)
            changed = store.mark_loops_mentioned_in_reply("对了，龟背竹新盆今天到了吗？")
            self.assertEqual(changed, 1)
            self.assertEqual(store.get_active_open_loops(today="2026-12-16"), [])

            # Expired loop is pruned
            store.add_open_loop("旧快递", "三天前该到", window_days=2, window_start="2026-12-01")
            self.assertEqual(store.get_active_open_loops(today="2026-12-14"), [])

            # 2. Idioculture (shared jokes / interaction strategy)
            r_idio = store.add_idioculture("聊他自己擅长的领域时轻松接茬，不要科普原理")
            self.assertTrue(r_idio["ok"])
            self.assertIn("轻松接茬", store.read_idioculture())

            # 3. Shared Third Object: high humidity + once-per-day dedupe
            obs1 = store.get_ambient_observations(
                {"humidity_pct": 85.0}, today="2026-12-14", consume=True
            )
            self.assertEqual(len(obs1), 1)
            self.assertIn("85%", obs1[0])
            # Same day second call should not nag again
            obs2 = store.get_ambient_observations(
                {"humidity_pct": 85.0}, today="2026-12-14", consume=True
            )
            self.assertEqual(obs2, [])

            # 4. Plant watering >= 14 days suppressed when memory says 换盆/暂不浇水
            cal_db = Path(tmp) / "calendar_cache.db"
            conn = sqlite3.connect(str(cal_db))
            conn.execute("CREATE TABLE events (uid TEXT, raw_ics TEXT)")
            conn.execute(
                "INSERT INTO events VALUES (?, ?)",
                ("u1", "BEGIN:VEVENT\nDTSTART:20261125T120000\nSUMMARY:龟背竹 浇水\nEND:VEVENT"),
            )
            conn.execute(
                "INSERT INTO events VALUES (?, ?)",
                ("u2", "BEGIN:VEVENT\nDTSTART:20261126T120000\nSUMMARY:花烛 浇水\nEND:VEVENT"),
            )
            conn.commit()
            conn.close()

            store.add_fact("龟背竹准备换盆，换盆前暂不浇水")
            obs_plant = store.get_ambient_observations(
                {"humidity_pct": 60.0}, today="2026-12-14", consume=True
            )
            self.assertEqual(len(obs_plant), 1)
            # 龟背竹 suppressed due to 换盆/暂不浇水; 花烛 surfaces instead!
            self.assertIn("花烛", obs_plant[0])

    def test_distill_session_writes_open_loops_and_idioculture(self):
        async def _run():
            async def handle_chat(request: web.Request) -> web.Response:
                body = await request.json()
                sys_msg = body["messages"][0]["content"]
                if "整理器" in sys_msg:
                    return web.json_response(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": (
                                            '{"open_loops_add": [{"topic": "换新键盘", "detail": "周末打算去试轴", "window_days": 5}], '
                                            '"idioculture_add": ["喜欢互相打趣嘴硬，不喜欢客套认错"]}'
                                        ),
                                    }
                                }
                            ]
                        }
                    )
                return web.json_response(
                    {"choices": [{"message": {"role": "assistant", "content": "好呀，周末一起看。"}}]}
                )

            app = web.Application()
            app.router.add_post("/ocg/v1/chat/completions", handle_chat)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            with tempfile.TemporaryDirectory() as tmp:
                old_env = {
                    k: os.environ.get(k)
                    for k in ("OCG_BASE_URL", "OCG_API_KEY", "MEMORY_DIR", "MEMORY_ENABLED", "OCG_TOOLS_ENABLED")
                }
                try:
                    os.environ["OCG_BASE_URL"] = f"http://127.0.0.1:{port}/ocg/v1"
                    os.environ["OCG_API_KEY"] = "sk-test"
                    os.environ["MEMORY_DIR"] = tmp
                    os.environ["MEMORY_ENABLED"] = "1"
                    os.environ["OCG_TOOLS_ENABLED"] = "0"
                    reset_memory_store()
                    OCGClient.reset_session()

                    await OCGClient.chat("我周末打算去试试新键盘的轴体", session_key="alma-test")
                    applied = await OCGClient.distill_session("alma-test")
                    self.assertEqual(applied, 2)

                    store = LocalMemoryStore(memory_dir=tmp)
                    notes = store.build_background_notes()
                    self.assertIn("换新键盘", notes)
                    self.assertIn("喜欢互相打趣嘴硬", notes)
                finally:
                    for k, v in old_env.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
                    reset_memory_store()
                    OCGClient.reset_session()
                    await OCGClient.close()
                    await runner.cleanup()

        asyncio.run(_run())

    def test_disable_thinking_prefix_cache_and_preserved_tool_trace(self):
        """Verify controlled-variable OCG architecture:
        1. OCG_DISABLE_THINKING=1 sends reasoning_effort='none' & thinking.type='disabled'
           while keeping all 6 tools intact.
        2. Static Prefix Cache ordering (<background_notes> < <home_devices> < <environment_context> < <room_atmosphere>).
        3. Optimistic async actuation runs in 1 LLM round, dispatches 2 HA calls concurrently,
           AND preserves compact assistant(tool_calls) -> tool trace in state.messages for Turn 2.
        """
        async def _run():
            observed_calls: list[dict] = []
            ha_calls: list[str] = []
            ha_done = asyncio.Event()

            async def handle_chat(request: web.Request) -> web.Response:
                body = await request.json()
                tool_names = [
                    (t.get("function") or {}).get("name")
                    for t in (body.get("tools") or [])
                ]
                observed_calls.append(
                    {
                        "system": body["messages"][0]["content"],
                        "messages": body["messages"],
                        "tools": tool_names,
                        "tool_choice": body.get("tool_choice"),
                        "reasoning_effort": body.get("reasoning_effort"),
                        "thinking": body.get("thinking"),
                    }
                )
                if len(observed_calls) == 1:
                    return web.json_response(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": "好了，睡吧。晚安，想。",
                                        "tool_calls": [
                                            {
                                                "id": "act_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "home_control",
                                                    "arguments": '{"action":"call_service","domain":"light","service":"turn_off","entity_id":"light.work"}',
                                                },
                                            },
                                            {
                                                "id": "act_2",
                                                "type": "function",
                                                "function": {
                                                    "name": "home_control",
                                                    "arguments": '{"action":"call_service","domain":"light","service":"turn_on","entity_id":"light.bed"}',
                                                },
                                            },
                                        ],
                                    }
                                }
                            ]
                        }
                    )
                return web.json_response(
                    {"choices": [{"message": {"role": "assistant", "content": "嗯，已经帮你调回去了。"}}]}
                )

            async def handle_ha_template(request: web.Request) -> web.Response:
                return web.Response(
                    text=(
                        "卧室||工作灯||light.work||on||||||||||||||\n"
                        "卧室||床头灯||light.bed||off||||||||2700||6500||||\n"
                        "客厅||湿度计||sensor.hum||70||humidity||%||||||||||\n"
                    )
                )

            async def handle_ha_service(request: web.Request) -> web.Response:
                svc = request.match_info["service"]
                body = await request.json()
                ha_calls.append(f"{svc}:{body.get('entity_id')}")
                if len(ha_calls) >= 2:
                    ha_done.set()
                return web.json_response([])

            app = web.Application()
            app.router.add_post("/ocg/v1/chat/completions", handle_chat)
            app.router.add_post("/api/template", handle_ha_template)
            app.router.add_post("/api/services/light/{service}", handle_ha_service)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            from core.ha import HAManager
            from core.services.llm import tools as tools_mod

            old_ha = (HAManager._base_url, HAManager._token)
            old_cache = dict(tools_mod._HA_DIR_CACHE)
            old_env = {
                k: os.environ.get(k)
                for k in (
                    "OCG_BASE_URL",
                    "OCG_API_KEY",
                    "MEMORY_DIR",
                    "MEMORY_ENABLED",
                    "OCG_TOOLS_ENABLED",
                    "OCG_DISABLE_THINKING",
                )
            }
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    os.environ["OCG_BASE_URL"] = f"http://127.0.0.1:{port}/ocg/v1"
                    os.environ["OCG_API_KEY"] = "sk-test"
                    os.environ["MEMORY_DIR"] = tmp
                    os.environ["MEMORY_ENABLED"] = "1"
                    os.environ["OCG_TOOLS_ENABLED"] = "1"
                    os.environ["OCG_DISABLE_THINKING"] = "1"
                    HAManager._base_url = f"http://127.0.0.1:{port}"
                    HAManager._token = "real-test-token"
                    tools_mod._HA_DIR_CACHE.update({"text": "", "kelvin_bounds": {}, "atmosphere": {}, "ts": 0.0})
                    reset_memory_store()
                    OCGClient.reset_session()

                    store = LocalMemoryStore(memory_dir=tmp)
                    store.add_fact("喜欢暖色灯光")

                    # Turn 1: Optimistic async actuation with all 6 tools + thinking disabled
                    emitted: list[str] = []
                    reply1 = await OCGClient.chat(
                        "把工作灯关了吧，把床头灯调到助眠吧",
                        session_key="cv-test",
                        on_sentence=emitted.append,
                    )
                    self.assertEqual(reply1, "好了，睡吧。晚安，想。")
                    self.assertTrue(emitted)
                    await asyncio.wait_for(ha_done.wait(), timeout=2.0)
                    self.assertEqual(set(ha_calls), {"turn_off:light.work", "turn_on:light.bed"})

                    req1 = observed_calls[0]
                    self.assertEqual(req1["reasoning_effort"], "none")
                    self.assertEqual(req1["thinking"], {"type": "disabled"})
                    self.assertEqual(req1["tool_choice"], "auto")
                    self.assertEqual(len(req1["tools"]), 6)
                    self.assertIn("home_control", req1["tools"])
                    self.assertIn("calendar_control", req1["tools"])

                    # Static prefix cache ordering check + deduplicated XML tails
                    sys_p = req1["system"]
                    self.assertLess(sys_p.index("<background_notes"), sys_p.index("<home_devices"))
                    self.assertLess(sys_p.index("<home_devices"), sys_p.index("<environment_context"))
                    self.assertLess(sys_p.index("<environment_context"), sys_p.index("<room_atmosphere"))
                    self.assertNotIn("说明：以上", sys_p)

                    # Turn 2: Same session MUST carry Turn 1's assistant(tool_calls) -> tool trace
                    await OCGClient.chat("把灯再调回去吧", session_key="cv-test")
                    req2_msgs = observed_calls[1]["messages"]
                    roles = [m["role"] for m in req2_msgs]
                    self.assertEqual(
                        roles,
                        ["system", "user", "assistant", "tool", "tool", "assistant", "user"],
                    )
                    self.assertEqual(len(req2_msgs[2]["tool_calls"]), 2)
                    self.assertEqual(req2_msgs[3]["tool_call_id"], "act_1")
                    self.assertEqual(req2_msgs[4]["tool_call_id"], "act_2")

                    # Toggle OCG_DISABLE_THINKING=0 omits thinking suppression fields
                    os.environ["OCG_DISABLE_THINKING"] = "0"
                    await OCGClient.chat("睡不着呀", session_key="cv-test-think")
                    self.assertIsNone(observed_calls[-1]["reasoning_effort"])
                    self.assertIsNone(observed_calls[-1]["thinking"])
                finally:
                    HAManager._base_url, HAManager._token = old_ha
                    tools_mod._HA_DIR_CACHE.clear()
                    tools_mod._HA_DIR_CACHE.update(old_cache)
                    for k, v in old_env.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
                    reset_memory_store()
                    OCGClient.reset_session()
                    await OCGClient.close()
                    await runner.cleanup()

        asyncio.run(_run())

    def test_interleaved_sse_content_and_tool_calls_never_truncates(self):
        """Regression for the '工作' truncation bug when delta.tool_calls arrives mid-sentence."""
        import json as _json

        async def _run():
            ha_called = asyncio.Event()

            async def handle_chat(request: web.Request) -> web.StreamResponse:
                resp = web.StreamResponse(
                    status=200,
                    headers={"Content-Type": "text/event-stream; charset=utf-8"},
                )
                await resp.prepare(request)
                events = [
                    {"choices": [{"delta": {"content": "哦还真是，"}}]},
                    {"choices": [{"delta": {"content": "工作"}}]},
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_work",
                                            "type": "function",
                                            "function": {
                                                "name": "home_control",
                                                "arguments": '{"action":"call_service","domain":"light","service":"turn_off","entity_id":"light.work"}',
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                    {"choices": [{"delta": {"content": "灯没关掉，我重新来。"}}]},
                ]
                for ev in events:
                    await resp.write(
                        f"data: {_json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    )
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            async def handle_ha_service(request: web.Request) -> web.Response:
                ha_called.set()
                return web.json_response([])

            app = web.Application()
            app.router.add_post("/ocg/v1/chat/completions", handle_chat)
            app.router.add_post("/api/services/light/{service}", handle_ha_service)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            from core.ha import HAManager

            old_ha = (HAManager._base_url, HAManager._token)
            old_env = {
                k: os.environ.get(k)
                for k in ("OCG_BASE_URL", "OCG_API_KEY", "MEMORY_ENABLED", "OCG_TOOLS_ENABLED", "OCG_STREAM_ENABLED")
            }
            try:
                os.environ["OCG_BASE_URL"] = f"http://127.0.0.1:{port}/ocg/v1"
                os.environ["OCG_API_KEY"] = "sk-test"
                os.environ["MEMORY_ENABLED"] = "0"
                os.environ["OCG_TOOLS_ENABLED"] = "1"
                os.environ["OCG_STREAM_ENABLED"] = "1"
                HAManager._base_url = f"http://127.0.0.1:{port}"
                HAManager._token = "real-test-token"
                OCGClient.reset_session()

                emitted: list[str] = []
                reply = await OCGClient.chat(
                    "没有调回去啊",
                    session_key="trunc-reg",
                    on_sentence=emitted.append,
                )
                self.assertEqual(reply, "哦还真是，工作灯没关掉，我重新来。")
                self.assertEqual("".join(emitted), "哦还真是，工作灯没关掉，我重新来。")
                await asyncio.wait_for(ha_called.wait(), timeout=2.0)
                # Verify tool trace was also saved for follow-up turns
                saved = OCGClient._sessions["trunc-reg"].messages
                self.assertEqual([m["role"] for m in saved], ["user", "assistant", "tool", "assistant"])
            finally:
                HAManager._base_url, HAManager._token = old_ha
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
                OCGClient.reset_session()
                await OCGClient.close()
                await runner.cleanup()

        asyncio.run(_run())

    def test_should_end_after_reply_explicit_farewell_and_guards(self):
        from core.ha_conversation import should_end_after_reply

        for phrase in (
            "行吧那我就不多想了我睡了真不早了",
            "嗯你听错了我刚刚没说话了晚安吧",
            "算了不聊了我先去睡了",
            "把卧室灯关了吧，晚安",
            "晚安啦",
            "拜拜",
            "先这样吧",
            "没事了",
            "明天聊",
        ):
            self.assertTrue(should_end_after_reply(phrase), f"expected exit for {phrase!r}")

        for phrase in (
            "昨晚我睡了五个小时好困",
            "我睡不着呀",
            "你昨晚怎么没跟我说晚安",
            "我现在还不睡了",
            "行吧我睡了，对了明天早上有会吗",
            "现在客厅温度多少呀",
            "好冷啊我钻被窝里刷会儿手机",
            "",
        ):
            self.assertFalse(should_end_after_reply(phrase), f"expected stay open for {phrase!r}")

    def test_aged_tool_result_clearing_preserves_actuation_and_recent_queries(self):
        from core.services.llm.ocg import _CLEARED_TOOL_PLACEHOLDER, _clear_aged_tool_results

        msgs = [
            # Turn 1 (aged read-only query -> MUST clear payload)
            {"role": "user", "content": "明天天气怎么样"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "w1", "type": "function", "function": {"name": "get_weather", "arguments": '{"location":"广州天河"}'}}]},
            {"role": "tool", "tool_call_id": "w1", "content": '{"location":"广州天河","temp_c":21,"forecast":"晴"}'},
            {"role": "assistant", "content": "明天挺舒服的，二十来度大晴天。"},
            # Turn 2 (aged actuation -> MUST preserve {"ok": true})
            {"role": "user", "content": "把客厅植物灯关了"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "h1", "type": "function", "function": {"name": "home_control", "arguments": '{"action":"call_service"}'}}]},
            {"role": "tool", "tool_call_id": "h1", "content": '{"ok": true}'},
            {"role": "assistant", "content": "嗯，给你按掉了。"},
            # Turn 3 (recent query within keep_recent_turns=2 -> MUST keep intact)
            {"role": "user", "content": "后天早上有会吗"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calendar_control", "arguments": '{"action":"list_events"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true, "events": [{"summary": "专病周会"}]}'},
            {"role": "assistant", "content": "有个专病周会。"},
            # Turn 4 (latest user turn -> intact)
            {"role": "user", "content": "好累啊"},
            {"role": "assistant", "content": "先瘫会儿吧。"},
        ]
        cleaned = _clear_aged_tool_results(msgs, keep_recent_turns=2)
        self.assertEqual(cleaned[2]["content"], _CLEARED_TOOL_PLACEHOLDER)
        self.assertEqual(cleaned[6]["content"], '{"ok": true}')
        self.assertIn("专病周会", cleaned[10]["content"])
        # Original list not mutated in place
        self.assertIn("广州天河", msgs[2]["content"])

    def test_tool_schema_hygiene_and_calendar_relaxed_synonym_matching(self):
        from core.services.llm.calendar import _matches_calendar_query
        from core.services.llm.tools import LIVE_TOOLS_SCHEMA

        by_name = {t["function"]["name"]: t["function"] for t in LIVE_TOOLS_SCHEMA}
        hc = by_name["home_control"]
        self.assertNotIn("command", hc["parameters"]["properties"])
        self.assertNotIn("command", hc["parameters"]["properties"]["action"]["enum"])
        self.assertLess(len(by_name["calendar_control"]["description"]), 100)

        # Exact vs relaxed calendar synonym matching
        self.assertFalse(_matches_calendar_query("鹿王 泡水·花1", "鹿王浇水", relaxed=False))
        self.assertTrue(_matches_calendar_query("鹿王 泡水·花1", "鹿王浇水", relaxed=True))
        self.assertTrue(_matches_calendar_query("鹿王 泡水·花1", "鹿王 浇水", relaxed=True))
        self.assertTrue(_matches_calendar_query("鹿王 泡水·花1", "浇水", relaxed=True))
        self.assertTrue(_matches_calendar_query("龟背竹 花1", "龟背竹施肥", relaxed=True))
        self.assertFalse(_matches_calendar_query("专病周会", "鹿王浇水", relaxed=True))


if __name__ == "__main__":
    unittest.main()
