"""Tests for L0 router, L1 HA local-first intent, and L2 OpenCode Go (OCG) via DMIT VPS relay."""

import asyncio
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.ha import HAManager
from core.services.l0_router import match_l0_command
from core.services.llm.ocg import OCGClient, sanitize_for_speech


class L0RouterTest(unittest.TestCase):
    def test_matches_direct_speaker_and_media_commands(self):
        self.assertEqual(match_l0_command("停一下").kind, "pause")
        self.assertEqual(match_l0_command("闭嘴！").kind, "pause")
        self.assertEqual(match_l0_command("继续播放").kind, "resume")
        self.assertEqual(match_l0_command("声音大一点").kind, "volume_up")
        self.assertEqual(match_l0_command("小点声").kind, "volume_down")
        vol = match_l0_command("音量调到45")
        self.assertIsNotNone(vol)
        self.assertEqual(vol.kind, "volume_set")
        self.assertEqual(vol.value, 45)
        for phrase, expected in (
            ("声音调到五十", 50),
            ("把音量调到三十五", 35),
            ("音量调到十", 10),
            ("声音调到十五", 15),
            ("音量调到一百", 100),
            ("声音调到零", 0),
        ):
            cn_vol = match_l0_command(phrase)
            self.assertIsNotNone(cn_vol, phrase)
            self.assertEqual(cn_vol.kind, "volume_set", phrase)
            self.assertEqual(cn_vol.value, expected, phrase)
        self.assertEqual(match_l0_command("静音").kind, "mute")

    def test_does_not_hijack_smart_home_commands_or_questions(self):
        self.assertIsNone(match_l0_command("打开客厅灯"))
        self.assertIsNone(match_l0_command("把空调声音调小一点"))
        self.assertIsNone(match_l0_command("现在屋里多少度"))
        self.assertIsNone(match_l0_command("今天北京天气怎么样"))


class SanitizeSpeechTest(unittest.TestCase):
    def test_strips_markdown_and_code_blocks(self):
        raw = "好的！**客厅灯**已打开。\n```json\n{\"ok\": true}\n```\n详情见 [文档](https://example.com) 和 `entity_id`。"
        cleaned = sanitize_for_speech(raw)
        self.assertNotIn("```", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertIn("客厅灯", cleaned)
        self.assertIn("文档", cleaned)
        self.assertIn("entity_id", cleaned)


class OCGAndRoutingIntegrationTest(unittest.TestCase):
    def setUp(self):
        self._saved_env = {
            k: os.environ.get(k)
            for k in (
                "OCG_BASE_URL",
                "OCG_API_KEY",
                "OCG_MODEL",
                "OCG_RELAY_TOKEN",
                "OCG_USER_AGENT",
            )
        }
        self._saved_ha = {
            k: getattr(HAManager, k)
            for k in (
                "_enabled",
                "_initialized",
                "_token",
                "_base_url",
                "_prefer_local_intents",
                "_local_agent_id",
                "_l2_mode",
                "_fallback_to_ocg",
                "_session_key",
                "_default_agent_id",
                "_agent_id",
                "last_error_kind",
            )
        }
        OCGClient.reset_session()

    def tearDown(self):
        asyncio.run(OCGClient.close())
        OCGClient.reset_session()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for k, v in self._saved_ha.items():
            setattr(HAManager, k, v)

    def test_ocg_relay_headers_session_stability_and_l1_to_l2_escalation(self):
        """End-to-end test against a real local mock DMIT VPS OCG relay + mock HA L1."""
        observed_requests: list[dict] = []

        async def _run():
            async def handle_chat(request: web.Request):
                # Enforce VPS relay token guard just like our Caddyfile
                if request.headers.get("X-Relay-Token") != "vps-relay-secret":
                    return web.Response(status=403, text="Forbidden")
                body = await request.json()
                observed_requests.append(
                    {
                        "auth": request.headers.get("Authorization"),
                        "ua": request.headers.get("User-Agent"),
                        "session": request.headers.get("x-opencode-session"),
                        "model": body.get("model"),
                        "messages": body.get("messages"),
                    }
                )
                turn_idx = len(observed_requests)
                return web.json_response(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": f"**第{turn_idx}轮回复**：收到你的问题。"
                                }
                            }
                        ]
                    }
                )

            async def handle_models(request: web.Request):
                if request.headers.get("X-Relay-Token") != "vps-relay-secret":
                    return web.Response(status=403, text="Forbidden")
                return web.json_response({"data": [{"id": "deepseek-v4.1-flash"}]})

            app = web.Application()
            app.router.add_post("/ocg/v1/chat/completions", handle_chat)
            app.router.add_get("/ocg/v1/models", handle_models)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            try:
                os.environ["OCG_BASE_URL"] = f"http://127.0.0.1:{port}/ocg/v1"
                os.environ["OCG_API_KEY"] = "sk-ocg-test-key"
                os.environ["OCG_MODEL"] = "deepseek-v4.1-flash"
                os.environ["OCG_RELAY_TOKEN"] = "vps-relay-secret"
                os.environ["OCG_USER_AGENT"] = "ha-xiaoai-gateway/1.0"

                # Health check passes through mock VPS relay
                ok, _ms, detail = await OCGClient.health_check()
                self.assertTrue(ok, detail)

                HAManager._enabled = True
                HAManager._initialized = True
                HAManager._token = "real-ha-token"
                HAManager._prefer_local_intents = True
                HAManager._local_agent_id = "conversation.home_assistant"
                HAManager._l2_mode = "ocg_direct"
                HAManager._fallback_to_ocg = True
                HAManager._session_key = "room-main"

                ha_calls: list[tuple[str, str]] = []

                async def fake_ha_request(text, agent_id, conversation_id):
                    ha_calls.append((agent_id, text))
                    if "打开客厅灯" in text:
                        return 200, {
                            "response": {
                                "response_type": "action_done",
                                "speech": {"plain": {"speech": "已打开客厅灯"}},
                            },
                            "continue_conversation": False,
                        }
                    return 200, {
                        "response": {
                            "response_type": "error",
                            "data": {"code": "no_intent_match"},
                            "speech": {"plain": {"speech": "抱歉，我不明白"}},
                        }
                    }

                with mock.patch.object(
                    HAManager, "_request_conversation", new=fake_ha_request
                ):
                    # 1. L1 local intent hit -> should NOT call OCG at all
                    r1, _ = await HAManager.process("打开客厅灯")
                    self.assertEqual(r1, "已打开客厅灯")
                    self.assertEqual(len(observed_requests), 0)

                    # 2. L1 miss -> escalates cleanly to L2 OCG via mock VPS relay
                    r2, cont2 = await HAManager.process("给我讲个冷笑话")
                    self.assertEqual(r2, "第1轮回复：收到你的问题。")
                    self.assertTrue(cont2)
                    self.assertEqual(len(observed_requests), 1)

                    # 3. Follow-up turn -> reuses identical x-opencode-session and carries history
                    r3, _ = await HAManager.process("再来一个")
                    self.assertEqual(r3, "第2轮回复：收到你的问题。")
                    self.assertEqual(len(observed_requests), 2)

                req1, req2 = observed_requests
                self.assertEqual(req1["auth"], "Bearer sk-ocg-test-key")
                self.assertEqual(req1["ua"], "ha-xiaoai-gateway/1.0")
                self.assertTrue(req1["session"].startswith("xiaoai-"))
                self.assertEqual(req1["session"], req2["session"])
                self.assertEqual(req1["model"], "deepseek-v4.1-flash")
                # Turn 2 messages should include system + turn1 user + turn1 assistant + turn2 user
                self.assertEqual(len(req2["messages"]), 4)
                self.assertEqual(req2["messages"][1]["content"], "给我讲个冷笑话")
                self.assertEqual(req2["messages"][2]["content"], "第1轮回复：收到你的问题。")
                self.assertEqual(req2["messages"][3]["content"], "再来一个")
            finally:
                await OCGClient.close()
                await runner.cleanup()

        asyncio.run(_run())

    def test_standalone_ocg_works_without_ha_token(self):
        """Verify OH2P -> Gateway -> OCG works even before HA is set up."""
        async def _run():
            HAManager._enabled = True
            HAManager._initialized = True
            HAManager._token = "YOUR_LONG_LIVED_ACCESS_TOKEN"
            HAManager._prefer_local_intents = True
            HAManager._l2_mode = "ocg_direct"
            HAManager._fallback_to_ocg = True
            os.environ["OCG_API_KEY"] = "sk-ocg-standalone"

            with mock.patch.object(
                OCGClient, "chat", new=mock.AsyncMock(return_value="你好，我在呢")
            ) as mock_chat:
                reply, cont = await HAManager.process("你好")
                self.assertEqual(reply, "你好，我在呢")
                self.assertTrue(cont)
                mock_chat.assert_awaited_once()

        asyncio.run(_run())

    def test_persona_file_time_injection_and_tool_calling_loop(self):
        """Verify hot-reloaded persona file, Beijing time injection, and tool-call execution."""
        import tempfile
        from pathlib import Path
        from core.services.llm.tools import _match_preset_coords, _parse_exa_sse_text

        self.assertEqual(_match_preset_coords("广州生物岛")[0], "广州国际生物岛")
        self.assertIn(
            "官洲站",
            _parse_exa_sse_text(
                'event: message\ndata: {"result":{"content":[{"type":"text","text":"官洲站位于生物岛"}]}}\n'
            ),
        )
        self.assertEqual(match_l0_command("停").kind, "pause")
        self.assertEqual(match_l0_command("好了").kind, "pause")

        async def _run():
            seen_payloads: list[dict] = []

            async def handle_chat(request: web.Request) -> web.Response:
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
                                                "id": "call_weather_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "get_weather",
                                                    "arguments": '{"location":"广州生物岛"}',
                                                },
                                            }
                                        ],
                                    }
                                }
                            ]
                        }
                    )
                return web.json_response(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "生物岛现在二十度多云，不用带伞。",
                                }
                            }
                        ]
                    }
                )

            app = web.Application()
            app.router.add_post("/ocg/v1/chat/completions", handle_chat)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            with tempfile.TemporaryDirectory() as tmpdir:
                persona = Path(tmpdir) / "persona.md"
                persona.write_text("你叫小团子，温柔自然。", encoding="utf-8")
                try:
                    os.environ["OCG_BASE_URL"] = f"http://127.0.0.1:{port}/ocg/v1"
                    os.environ["OCG_API_KEY"] = "sk-test"
                    os.environ["OCG_SYSTEM_PROMPT_FILE"] = str(persona)
                    os.environ["OCG_TOOLS_ENABLED"] = "1"
                    OCGClient.reset_session()

                    with mock.patch(
                        "core.services.llm.tools.execute_tool_call",
                        new=mock.AsyncMock(return_value='{"location":"广州国际生物岛","temp_c":20}'),
                    ) as mock_exec:
                        reply = await OCGClient.chat("生物岛今天冷吗", session_key="test-tools")
                        self.assertEqual(reply, "生物岛现在二十度多云，不用带伞。")
                        mock_exec.assert_awaited_once()

                    self.assertEqual(len(seen_payloads), 2)
                    sys_msg = seen_payloads[0]["messages"][0]["content"]
                    self.assertIn("你叫小团子", sys_msg)
                    self.assertIn("当前北京时间：", sys_msg)
                    self.assertIn('visible_to_user="false"', sys_msg)
                    self.assertIn("tools", seen_payloads[0])
                    # Second turn includes system-delimited role=tool message
                    tool_msg = seen_payloads[1]["messages"][-1]
                    self.assertEqual(tool_msg["role"], "tool")
                    self.assertIn('<tool_result source="system"', tool_msg["content"])
                finally:
                    os.environ.pop("OCG_SYSTEM_PROMPT_FILE", None)
                    os.environ.pop("OCG_TOOLS_ENABLED", None)
                    await OCGClient.close()
                    await runner.cleanup()

        asyncio.run(_run())

    def test_sse_streaming_clause_splitter_and_tool_calls(self):
        """Verify SSE streaming emits early first clause and supports streamed tool_calls."""
        import json
        from core.services.llm.ocg import ClauseSplitter

        splitter = ClauseSplitter()
        emitted = []
        for tok in ["广州冬天", "不算太冷，", "龟背竹基本", "没啥大问题。", "少浇点水就行！"]:
            emitted.extend(splitter.feed(tok))
        emitted.extend(splitter.flush())
        self.assertEqual(emitted[0], "广州冬天不算太冷，")
        self.assertEqual("".join(emitted), "广州冬天不算太冷，龟背竹基本没啥大问题。少浇点水就行！")

        async def _run():
            call_num = 0

            async def handle_stream(request: web.Request) -> web.StreamResponse:
                nonlocal call_num
                call_num += 1
                body = await request.json()
                self.assertTrue(body.get("stream"))
                resp = web.StreamResponse(
                    status=200, headers={"Content-Type": "text/event-stream"}
                )
                await resp.prepare(request)
                if call_num == 1:
                    chunks = [
                        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "tc_s1", "type": "function", "function": {"name": "get_weather", "arguments": '{"loc'}}]}}]},
                        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'ation":"广州天河"}'}}]}}]},
                    ]
                else:
                    chunks = [
                        {"choices": [{"delta": {"content": "今天挺暖和的，"}}]},
                        {"choices": [{"delta": {"content": "二十二度多云。"}}]},
                        {"choices": [{"delta": {"content": "出门穿件薄外套就行。"}}]},
                    ]
                for c in chunks:
                    await resp.write(f"data: {json.dumps(c, ensure_ascii=False)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp

            app = web.Application()
            app.router.add_post("/ocg/v1/chat/completions", handle_stream)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]

            streamed_clauses: list[str] = []
            tool_started: list[list[str]] = []
            try:
                os.environ["OCG_BASE_URL"] = f"http://127.0.0.1:{port}/ocg/v1"
                os.environ["OCG_API_KEY"] = "sk-test"
                os.environ["OCG_TOOLS_ENABLED"] = "1"
                os.environ["OCG_STREAM_ENABLED"] = "1"
                OCGClient.reset_session()
                with mock.patch(
                    "core.services.llm.tools.execute_tool_call",
                    new=mock.AsyncMock(return_value='{"temp_c":22}'),
                ):
                    reply = await OCGClient.chat(
                        "今天冷不冷",
                        session_key="test-sse",
                        on_tool_start=lambda names: tool_started.append(names),
                        on_sentence=streamed_clauses.append,
                    )
                self.assertEqual(reply, "今天挺暖和的，二十二度多云。出门穿件薄外套就行。")
                self.assertEqual(tool_started, [["get_weather"]])
                self.assertEqual(
                    streamed_clauses,
                    ["今天挺暖和的，", "二十二度多云。", "出门穿件薄外套就行。"],
                )
            finally:
                os.environ.pop("OCG_TOOLS_ENABLED", None)
                os.environ.pop("OCG_STREAM_ENABLED", None)
                await OCGClient.close()
                await runner.cleanup()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
