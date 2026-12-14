"""Unit tests for OCG client, VPS relay, SSE streaming, prefix cache, and tools."""

import asyncio
import json
from pathlib import Path
import unittest
from unittest import mock

from aiohttp import web

from tests._helpers import isolated_ocg_env, patched_env
from core.ha import HAManager
from core.services.llm import tools as tools_mod
from core.services.llm.memory import LocalMemoryStore
from core.services.llm.ocg import (
    _CLEARED_TOOL_PLACEHOLDER,
    ClauseSplitter,
    OCGClient,
    _clear_aged_tool_results,
    sanitize_for_speech,
)
from core.services.llm.tools import (
    LIVE_TOOLS_SCHEMA,
    _compute_room_atmosphere,
    _match_preset_coords,
    _parse_exa_sse_text,
)


class OCGAndToolsTest(unittest.TestCase):
    def setUp(self):
        self._saved_ha = {
            k: getattr(HAManager, k)
            for k in (
                "_enabled", "_initialized", "_token", "_base_url",
                "_prefer_local_intents", "_local_agent_id", "_l2_mode",
                "_fallback_to_ocg", "_session_key", "_default_agent_id",
                "_agent_id", "last_error_kind",
            )
        }
        self._saved_ha_cache = dict(tools_mod._HA_DIR_CACHE)

    def tearDown(self):
        for k, v in self._saved_ha.items():
            setattr(HAManager, k, v)
        tools_mod._HA_DIR_CACHE.clear()
        tools_mod._HA_DIR_CACHE.update(self._saved_ha_cache)

    def test_ocg_relay_headers_l1_to_l2_escalation_and_standalone_mode(self):
        observed: list[dict] = []

        async def handle_chat(request: web.Request):
            if request.headers.get("X-Relay-Token") != "vps-relay-secret":
                return web.Response(status=403, text="Forbidden")
            body = await request.json()
            observed.append(
                {
                    "auth": request.headers.get("Authorization"),
                    "ua": request.headers.get("User-Agent"),
                    "session": request.headers.get("x-opencode-session"),
                    "model": body.get("model"),
                    "messages": body.get("messages"),
                }
            )
            return web.json_response(
                {"choices": [{"message": {"content": f"**第{len(observed)}轮**：收到。"}}]}
            )

        async def handle_models(request: web.Request):
            if request.headers.get("X-Relay-Token") != "vps-relay-secret":
                return web.Response(status=403, text="Forbidden")
            return web.json_response({"data": [{"id": "glm-5.3-flash"}]})

        async def _run():
            async with isolated_ocg_env(
                [("POST", "/ocg/v1/chat/completions", handle_chat), ("GET", "/ocg/v1/models", handle_models)],
                OCG_MODEL="glm-5.3-flash",
                OCG_RELAY_TOKEN="vps-relay-secret",
                OCG_USER_AGENT="ha-xiaoai-gateway/1.0",
            ) as (base_url, _):
                ok, _ms, detail = await OCGClient.health_check()
                self.assertTrue(ok, detail)

                HAManager._enabled = True
                HAManager._initialized = True
                HAManager._base_url = base_url
                HAManager._token = "real-ha-token"
                HAManager._prefer_local_intents = True
                HAManager._local_agent_id = "conversation.home_assistant"
                HAManager._l2_mode = "ocg_direct"
                HAManager._fallback_to_ocg = True
                HAManager._session_key = "room-main"

                async def fake_ha(text, agent_id, conversation_id):
                    if "打开客厅灯" in text:
                        return 200, {"response": {"response_type": "action_done", "speech": {"plain": {"speech": "已打开客厅灯"}}}, "continue_conversation": False}
                    return 200, {"response": {"response_type": "error", "data": {"code": "no_intent_match"}}}

                with mock.patch.object(HAManager, "_request_conversation", new=fake_ha):
                    # L1 hit skips OCG
                    self.assertEqual((await HAManager.process("打开客厅灯"))[0], "已打开客厅灯")
                    self.assertEqual(len(observed), 0)
                    # L1 miss escalates to L2 OCG with stable session & history
                    self.assertEqual(await HAManager.process("给我讲个冷笑话"), ("第1轮：收到。", True))
                    self.assertEqual((await HAManager.process("再来一个"))[0], "第2轮：收到。")

                req1, req2 = observed
                self.assertEqual(req1["auth"], "Bearer sk-test")
                self.assertEqual(req1["ua"], "ha-xiaoai-gateway/1.0")
                self.assertEqual(req1["session"], req2["session"])
                self.assertEqual(len(req2["messages"]), 4)

                # Standalone OCG works even without real HA token
                HAManager._token = "YOUR_LONG_LIVED_ACCESS_TOKEN"
                with mock.patch.object(OCGClient, "chat", new=mock.AsyncMock(return_value="你好，我在呢")) as m_chat:
                    self.assertEqual(await HAManager.process("你好"), ("你好，我在呢", True))
                    m_chat.assert_awaited_once()

        asyncio.run(_run())

    def test_persona_time_injection_and_tool_calling_loop(self):
        self.assertEqual(_match_preset_coords("广州生物岛")[0], "广州国际生物岛")
        self.assertIn(
            "官洲站",
            _parse_exa_sse_text('event: message\ndata: {"result":{"content":[{"type":"text","text":"官洲站位于生物岛"}]}}\n'),
        )

        seen_payloads: list[dict] = []

        async def handle_chat(request: web.Request):
            body = await request.json()
            seen_payloads.append(body)
            if len(seen_payloads) == 1:
                return web.json_response(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_w1",
                                            "type": "function",
                                            "function": {"name": "get_weather", "arguments": '{"location":"广州生物岛"}'},
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                )
            return web.json_response({"choices": [{"message": {"role": "assistant", "content": "生物岛二十度多云。"}}]})

        async def _run():
            async with isolated_ocg_env(
                [("POST", "/ocg/v1/chat/completions", handle_chat)], OCG_TOOLS_ENABLED="1"
            ) as (_, tmp):
                persona = Path(tmp) / "persona.md"
                persona.write_text("你叫辰辰，温柔自然。", encoding="utf-8")
                with patched_env(OCG_SYSTEM_PROMPT_FILE=str(persona)), mock.patch(
                    "core.services.llm.tools.execute_tool_call",
                    new=mock.AsyncMock(return_value='{"location":"广州国际生物岛","temp_c":20}'),
                ) as mock_exec:
                    reply = await OCGClient.chat("生物岛今天冷吗", session_key="test-tools")
                    self.assertEqual(reply, "生物岛二十度多云。")
                    mock_exec.assert_awaited_once()

                sys_msg = seen_payloads[0]["messages"][0]["content"]
                self.assertIn("你叫辰辰", sys_msg)
                self.assertIn("今日日期：", sys_msg)
                self.assertRegex(seen_payloads[0]["messages"][-1]["content"], r"^\[\d{2}:\d{2}\] ")
                self.assertIn('visible_to_user="false"', sys_msg)
                self.assertIn('<tool_result source="system"', seen_payloads[1]["messages"][-1]["content"])

        asyncio.run(_run())

    def test_sse_streaming_clause_split_and_interleaved_tool_calls_never_truncate(self):
        splitter = ClauseSplitter()
        chunks = []
        for tok in ("广州冬天", "不算太冷，", "少浇点水就行！"):
            chunks.extend(splitter.feed(tok))
        chunks.extend(splitter.flush())
        self.assertEqual(chunks, ["广州冬天不算太冷，", "少浇点水就行！"])

        ha_called = asyncio.Event()

        async def handle_stream(request: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream; charset=utf-8"})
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
                await resp.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        async def handle_ha_service(request: web.Request):
            ha_called.set()
            return web.json_response([])

        async def _run():
            async with isolated_ocg_env(
                [
                    ("POST", "/ocg/v1/chat/completions", handle_stream),
                    ("POST", "/api/services/light/{service}", handle_ha_service),
                ],
                OCG_TOOLS_ENABLED="1",
                OCG_STREAM_ENABLED="1",
            ) as (base_url, _):
                HAManager._base_url = base_url
                HAManager._token = "real-test-token"
                emitted: list[str] = []
                reply = await OCGClient.chat("没有调回去啊", session_key="sse-reg", on_sentence=emitted.append)
                self.assertEqual(reply, "哦还真是，工作灯没关掉，我重新来。")
                self.assertEqual("".join(emitted), reply)
                await asyncio.wait_for(ha_called.wait(), timeout=2.0)
                self.assertEqual(
                    [m["role"] for m in OCGClient._sessions["sse-reg"].messages],
                    ["user", "assistant", "tool", "assistant"],
                )

        asyncio.run(_run())

    def test_disable_thinking_prefix_cache_optimistic_actuation_and_trace(self):
        observed: list[dict] = []
        ha_calls: list[str] = []
        ha_done = asyncio.Event()

        async def handle_chat(request: web.Request):
            body = await request.json()
            observed.append(body)
            if len(observed) == 1:
                return web.json_response(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "好了，睡吧。晚安。",
                                    "tool_calls": [
                                        {"id": "act_1", "type": "function", "function": {"name": "home_control", "arguments": '{"action":"call_service","domain":"light","service":"turn_off","entity_id":"light.work"}'}},
                                        {"id": "act_2", "type": "function", "function": {"name": "home_control", "arguments": '{"action":"call_service","domain":"light","service":"turn_on","entity_id":"light.bed"}'}},
                                    ],
                                }
                            }
                        ]
                    }
                )
            return web.json_response({"choices": [{"message": {"role": "assistant", "content": "嗯，调回去了。"}}]})

        async def handle_template(request: web.Request):
            return web.Response(
                text=(
                    "卧室||工作灯||light.work||on||||||||||||||\n"
                    "卧室||床头灯||light.bed||off||||||||2700||6500||||\n"
                    "客厅||湿度计||sensor.hum||84||humidity||%||||||||||\n"
                )
            )

        async def handle_ha_service(request: web.Request):
            body = await request.json()
            ha_calls.append(f"{request.match_info['service']}:{body.get('entity_id')}")
            if len(ha_calls) >= 2:
                ha_done.set()
            return web.json_response([])

        async def _run():
            async with isolated_ocg_env(
                [
                    ("POST", "/ocg/v1/chat/completions", handle_chat),
                    ("POST", "/api/template", handle_template),
                    ("POST", "/api/services/light/{service}", handle_ha_service),
                ],
                MEMORY_ENABLED="1",
                OCG_TOOLS_ENABLED="1",
                OCG_DISABLE_THINKING="1",
            ) as (base_url, tmp):
                HAManager._base_url = base_url
                HAManager._token = "real-test-token"
                tools_mod._HA_DIR_CACHE.update({"text": "", "kelvin_bounds": {}, "atmosphere": {}, "ts": 0.0})
                LocalMemoryStore(memory_dir=tmp).add_fact("喜欢暖色灯光")

                emitted: list[str] = []
                reply1 = await OCGClient.chat("把工作灯关了，开床头灯", session_key="cv", on_sentence=emitted.append)
                self.assertEqual(reply1, "好了，睡吧。晚安。")
                self.assertTrue(emitted)
                await asyncio.wait_for(ha_done.wait(), timeout=2.0)
                self.assertEqual(set(ha_calls), {"turn_off:light.work", "turn_on:light.bed"})

                # Thinking disabled + all 7 tools (incl. end_conversation) + static prefix cache ordering
                req1 = observed[0]
                self.assertEqual(req1["reasoning_effort"], "none")
                self.assertEqual(req1["thinking"], {"type": "disabled"})
                self.assertEqual(len(req1["tools"]), 7)
                sys_p = req1["messages"][0]["content"]
                self.assertLess(sys_p.index("<background_notes"), sys_p.index("<home_devices"))
                self.assertLess(sys_p.index("<home_devices"), sys_p.index("<environment_context"))
                self.assertLess(sys_p.index("<environment_context"), sys_p.index("<room_atmosphere"))
                self.assertNotIn("说明：以上", sys_p)

                # Turn 2 carries preserved assistant(tool_calls) -> tool trace AND byte-identical frozen system prompt
                await OCGClient.chat("把灯再调回去吧", session_key="cv")
                self.assertEqual(
                    observed[1]["messages"][0]["content"],
                    observed[0]["messages"][0]["content"],
                )
                self.assertEqual(
                    [m["role"] for m in observed[1]["messages"]],
                    ["system", "user", "assistant", "tool", "tool", "assistant", "user"],
                )

                # Toggle OCG_DISABLE_THINKING=0 omits thinking suppression fields
                with patched_env(OCG_DISABLE_THINKING="0"):
                    await OCGClient.chat("睡不着呀", session_key="cv-think")
                self.assertNotIn("reasoning_effort", observed[-1])
                self.assertNotIn("thinking", observed[-1])

        asyncio.run(_run())

    def test_tool_result_clearing_schema_hygiene_atmosphere_and_speech_sanitize(self):
        # 1. Aged read-only query cleared; actuation & recent queries preserved
        msgs = [
            {"role": "user", "content": "明天天气"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "w1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "w1", "content": '{"temp_c":21}'},
            {"role": "assistant", "content": "二十一度。"},
            {"role": "user", "content": "关灯"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "h1", "type": "function", "function": {"name": "home_control", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "h1", "content": '{"ok": true}'},
            {"role": "assistant", "content": "关了。"},
            {"role": "user", "content": "明天有会吗"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calendar_control", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"events":[{"summary":"专病周会"}]}'},
            {"role": "assistant", "content": "有专病周会。"},
            {"role": "user", "content": "好累"},
            {"role": "assistant", "content": "歇会儿。"},
        ]
        cleaned = _clear_aged_tool_results(msgs, keep_recent_turns=2)
        self.assertEqual(cleaned[2]["content"], _CLEARED_TOOL_PLACEHOLDER)
        self.assertEqual(cleaned[6]["content"], '{"ok": true}')
        self.assertIn("专病周会", cleaned[10]["content"])
        self.assertIn("21", msgs[2]["content"])

        # 2. Schema hygiene
        by_name = {t["function"]["name"]: t["function"] for t in LIVE_TOOLS_SCHEMA}
        self.assertNotIn("command", by_name["home_control"]["parameters"]["properties"])
        self.assertIn("spoken_reply", by_name["home_control"]["parameters"]["properties"])
        self.assertIn("area", by_name["home_control"]["parameters"]["properties"])
        self.assertIn("end_conversation", by_name)
        self.assertLess(len(by_name["calendar_control"]["description"]), 100)

        # 3. Room atmosphere snapshot (no living-room light count leakage in summary) & markdown stripping
        atmo = _compute_room_atmosphere(
            [
                ("卧室", "床头灯", "light.bedside", "off", "", "", "", "", "", "", ""),
                ("客厅", "条形植物灯", "light.plant1", "on", "", "", "", "", "", "", ""),
                ("客厅", "温度计", "sensor.temp", "23.4", "temperature", "°C", "", "", "", "", ""),
                ("客厅", "湿度计", "sensor.hum", "84", "humidity", "%", "", "", "", "", ""),
            ]
        )
        self.assertEqual(atmo["bedroom_lights_on"], 0)
        self.assertEqual(atmo["living_lights_on"], 1)
        self.assertNotIn("客厅亮着", atmo["summary"])
        self.assertNotIn("23.4", atmo["summary"])

        spoken = sanitize_for_speech("好的！**客厅灯**开了。\n```json\n{}\n```\n看 [文档](https://a.b) 和 `id`。")
        self.assertNotIn("```", spoken)
        self.assertNotIn("**", spoken)
        self.assertIn("客厅灯", spoken)

        # 4. Interrupted streaming turn preserves user's utterance without duplicate commit
        OCGClient.reset_session()
        OCGClient.record_interrupted_turn("int-s", "今晚不健身我一般周二练胸", "哦对")
        OCGClient.record_interrupted_turn("int-s", "今晚不健身我一般周二练胸", "哦对")
        msgs_int = OCGClient._sessions["int-s"].messages
        self.assertEqual(len(msgs_int), 2)
        self.assertEqual(msgs_int[0]["content"], "今晚不健身我一般周二练胸")
        self.assertIn("被打断", msgs_int[1]["content"])
        OCGClient.reset_session()

    def test_async_spoken_reply_end_conversation_and_scoped_get_states(self):
        from core.services.llm import tools as tools_mod

        # 1. Scoped home_control(get_states) filters by entity_id / area / domain
        sample_entities = [
            "[客厅] 条形植物灯 (light.plant1): on",
            "[卧室] 床头灯 (light.bedside): off",
            "[卧室] 工作灯 (light.desk): on",
            "[客厅] 客厅温度计 (sensor.temp): 20.4°C",
        ]

        async def _check_scoped():
            with mock.patch.object(HAManager, "_has_real_ha_token", return_value=True), \
                 mock.patch.object(tools_mod, "_fetch_clean_ha_entities", return_value=(sample_entities, [], {})):
                by_eid = json.loads(await tools_mod._run_home_control(None, {"action": "get_states", "entity_id": "light.bedside"}))
                by_area = json.loads(await tools_mod._run_home_control(None, {"action": "get_states", "area": "卧室"}))
                by_domain = json.loads(await tools_mod._run_home_control(None, {"action": "get_states", "domain": "sensor"}))
                return by_eid, by_area, by_domain

        by_eid, by_area, by_domain = asyncio.run(_check_scoped())
        self.assertEqual(len(by_eid["devices"]), 1)
        self.assertIn("light.bedside", by_eid["devices"][0])
        self.assertEqual(len(by_area["devices"]), 2)
        self.assertTrue(all("[卧室]" in d for d in by_area["devices"]))
        self.assertEqual(len(by_domain["devices"]), 1)
        self.assertIn("sensor.temp", by_domain["devices"][0])

        # 1.5 call_service infers domain from entity_id prefix when model omits `domain`
        posted: list[tuple[str, dict]] = []

        class _FakeHAPostResp:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def text(self):
                return "[]"

        class _FakeHASess:
            def post(self, url, json=None, **_kwargs):
                posted.append((url, json or {}))
                return _FakeHAPostResp()

        async def _check_infer_domain():
            with mock.patch.object(HAManager, "_has_real_ha_token", return_value=True):
                raw = await tools_mod._run_home_control(
                    _FakeHASess(),
                    {
                        "action": "call_service",
                        "entity_id": "light.devcea_cn_857581770_ls2302_s_2_light",
                        "service": "turn_off",
                        "spoken_reply": "关啦。",
                    },
                )
                return json.loads(raw)

        inferred = asyncio.run(_check_infer_domain())
        self.assertTrue(inferred["ok"])
        self.assertTrue(posted[0][0].endswith("/api/services/light/turn_off"))
        self.assertEqual(posted[0][1]["entity_id"], "light.devcea_cn_857581770_ls2302_s_2_light")

        # 2. call_service with inline spoken_reply skips Round 2 & dispatches HA in background
        OCGClient.reset_session()
        bg_executed: list[tuple[str, str]] = []
        emitted: list[str] = []

        async def _fake_exec(_http, name, raw_args):
            bg_executed.append((name, raw_args))
            return '{"ok": true}'

        class _FakeResp:
            def __init__(self, status: int, body: dict):
                self.status = status
                self._body = body
                self.headers = {"Content-Type": "application/json"}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def json(self):
                return self._body

        class _FakeHttp:
            def __init__(self, resps):
                self._resps = list(resps)
                self.calls = []

            def post(self, url, **kwargs):
                self.calls.append((url, kwargs))
                return self._resps.pop(0)

        resp_act = _FakeResp(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_act",
                                    "type": "function",
                                    "function": {
                                        "name": "home_control",
                                        "arguments": json.dumps(
                                            {
                                                "action": "call_service",
                                                "domain": "light",
                                                "service": "turn_off",
                                                "entity_id": "light.desk",
                                                "spoken_reply": "关好啦。",
                                            },
                                            ensure_ascii=False,
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )
        # 3. end_conversation tool sets last_should_end=True and deduplicates spoken reply
        resp_end = _FakeResp(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_end",
                                    "type": "function",
                                    "function": {
                                        "name": "end_conversation",
                                        "arguments": json.dumps(
                                            {"spoken_reply": "行，你去忙吧。"},
                                            ensure_ascii=False,
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )
        fake_http = _FakeHttp([resp_act, resp_end])

        async def _run_turns():
            with patched_env(
                OCG_API_KEY="k",
                OCG_BASE_URL="https://relay.example/v1",
                OCG_STREAM_ENABLED="0",
                OCG_TOOLS_ENABLED="1",
                MEMORY_ENABLED="0",
            ), mock.patch.object(OCGClient, "_get_http_session", return_value=fake_http), \
               mock.patch.object(tools_mod, "execute_tool_call", side_effect=_fake_exec), \
               mock.patch.object(tools_mod, "get_cached_home_directory", return_value="[卧室] 工作灯: light.desk"), \
               mock.patch.object(tools_mod, "get_room_atmosphere", return_value={"summary": "傍晚居家时段"}):
                r1 = await OCGClient.chat("把工作灯关了吧", session_key="s-proto", on_sentence=emitted.append)
                end1 = OCGClient.last_should_end
                await asyncio.sleep(0.02)
                r2 = await OCGClient.chat("不用管了我去放歌了", session_key="s-proto", on_sentence=emitted.append)
                end2 = OCGClient.last_should_end
                ctx = OCGClient.get_recent_dialog_context("s-proto", limit=4)
                return r1, end1, r2, end2, ctx

        r1, end1, r2, end2, ctx = asyncio.run(_run_turns())
        self.assertEqual(r1, "关好啦。")
        self.assertFalse(end1)
        self.assertEqual(len(bg_executed), 1)
        self.assertEqual(bg_executed[0][0], "home_control")
        self.assertEqual(r2, "行，你去忙吧。")
        self.assertTrue(end2)
        self.assertEqual(emitted, ["关好啦。", "行，你去忙吧。"])
        self.assertEqual(len(fake_http.calls), 2)  # 1 request per turn, 0 Round 2!
        self.assertGreaterEqual(len(ctx), 2)
        OCGClient.reset_session()


if __name__ == "__main__":
    unittest.main()
