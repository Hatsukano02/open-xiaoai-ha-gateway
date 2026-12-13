"""Unit tests for Hermes-style local memory persistence (memory.md + SQLite FTS5)."""

import asyncio
from datetime import datetime, timedelta, timezone
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.services.llm.memory import LocalMemoryStore, reset_memory_store
from core.services.llm.ocg import OCGClient


class HermesLocalMemoryStoreTest(unittest.TestCase):
    def test_bounded_hot_memory_dedupe_replace_remove_and_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalMemoryStore(memory_dir=tmp, max_hot_chars=450)
            r1 = store.add_fact("不吃香菜，喜欢清淡粤菜")
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["status"], "added")

            # Duplicate should not create a second bullet
            r_dup = store.add_fact("不吃香菜，喜欢清淡粤菜")
            self.assertTrue(r_dup["ok"])
            self.assertEqual(r_dup["status"], "already_exists")

            # Replace works cleanly
            r_rep = store.replace_fact("清淡粤菜", "不吃香菜，最近偏好清淡粤菜和白切鸡")
            self.assertTrue(r_rep["ok"])
            self.assertIn("白切鸡", store.read_hot_memory())

            # Hard cap fails explicitly rather than silently dropping old facts
            overflow = store.add_fact("很长的测试文本" * 80)
            self.assertFalse(overflow["ok"])
            self.assertIn("上限", overflow["error"])

            # Remove works
            r_rm = store.remove_fact("白切鸡")
            self.assertTrue(r_rm["ok"])
            self.assertEqual(store.read_hot_memory(), "")

    def test_cjk_fts5_recall_is_accurate_and_under_20ms(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalMemoryStore(memory_dir=tmp)
            store.log_turn("s1", "我想买一把静电容机械键盘", "好呀，HHKB 或燃风手感都不错。")
            store.log_turn("s1", "下周三要去上海出差两天", "记下了，记得带充电宝。")
            store.log_turn("s2", "今晚吃什么好", "可以煮个番茄牛腩面。")

            t0 = time.monotonic()
            res = store.recall("机械键盘", limit=3)
            elapsed_ms = (time.monotonic() - t0) * 1000
            self.assertTrue(res["ok"])
            self.assertLess(elapsed_ms, 50.0)
            self.assertEqual(len(res["past_conversations"]), 1)
            self.assertIn("静电容机械键盘", res["past_conversations"][0]["user"])

            # 2-char Chinese word query also matches cleanly
            res2 = store.recall("出差", limit=3)
            self.assertEqual(len(res2["past_conversations"]), 1)
            self.assertIn("上海出差", res2["past_conversations"][0]["user"])

    def test_frozen_snapshot_preserves_prompt_cache_and_distills_after_exit(self):
        async def _run():
            seen_system_prompts: list[str] = []
            call_count = 0

            async def handle_chat(request: web.Request) -> web.Response:
                nonlocal call_count
                call_count += 1
                body = await request.json()
                sys_msg = body["messages"][0]["content"]
                if "整理器" in sys_msg:
                    return web.json_response(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": '{"add": ["下周五要去深圳看海"]}',
                                    }
                                }
                            ]
                        }
                    )
                seen_system_prompts.append(sys_msg)
                return web.json_response(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": f"第{call_count}轮收到啦。",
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

                    store = LocalMemoryStore(memory_dir=tmp)
                    store.add_fact("喜欢喝温热的乌龙茶")

                    # Turn 1 snapshots memory ("乌龙茶")
                    await OCGClient.chat("下周五想去深圳看海", session_key="sess-a")
                    # Mid-session write to disk must NOT mutate active frozen snapshot
                    store.add_fact("中途新增的记忆")
                    await OCGClient.chat("顺便吃顿海鲜", session_key="sess-a")

                    self.assertIn("乌龙茶", seen_system_prompts[0])
                    self.assertIn('visible_to_user="false"', seen_system_prompts[0])
                    self.assertNotIn("中途新增的记忆", seen_system_prompts[1])

                    # Post-session async distillation extracts new durable fact to memory.md
                    applied = await OCGClient.distill_session("sess-a")
                    self.assertEqual(applied, 1)
                    self.assertIn("下周五要去深圳看海", store.read_hot_memory())

                    # Fresh session sees BOTH mid-session & distilled memories!
                    await OCGClient.chat("嗨", session_key="sess-b")
                    self.assertIn("中途新增的记忆", seen_system_prompts[2])
                    self.assertIn("下周五要去深圳看海", seen_system_prompts[2])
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

    def test_recent_turns_cross_session_continuity_and_no_redestill(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalMemoryStore(memory_dir=tmp)
            ref = datetime(2026, 12, 14, 0, 25, tzinfo=timezone(timedelta(hours=8)))
            store.log_turn("old", "半小时前的话", "旧回复", ts="2026-12-13 23:50")
            store.log_turn("prev", "回去喝口水吃镁片", "吃的啥呀", ts="2026-12-14 00:21")
            store.log_turn("prev", "不告诉你", "好嘛不问了", ts="2026-12-14 00:22")

            recent = store.get_recent_turns(within_minutes=15, limit=4, now=ref)
            self.assertEqual(len(recent), 2)
            self.assertEqual(recent[0]["user"], "回去喝口水吃镁片")
            self.assertEqual(recent[1]["user"], "不告诉你")

        async def _run():
            seen_messages: list[list[dict]] = []
            distill_transcripts: list[str] = []

            async def handle_chat(request: web.Request) -> web.Response:
                body = await request.json()
                sys_msg = body["messages"][0]["content"]
                if "整理器" in sys_msg:
                    distill_transcripts.append(body["messages"][1]["content"])
                    return web.json_response(
                        {"choices": [{"message": {"role": "assistant", "content": "{}"}}]}
                    )
                seen_messages.append(body["messages"])
                return web.json_response(
                    {"choices": [{"message": {"role": "assistant", "content": "我刚才明明问了！"}}]}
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
                    for k in (
                        "OCG_BASE_URL",
                        "OCG_API_KEY",
                        "MEMORY_DIR",
                        "MEMORY_ENABLED",
                        "OCG_TOOLS_ENABLED",
                        "SESSION_CONTINUITY_MINUTES",
                    )
                }
                try:
                    os.environ["OCG_BASE_URL"] = f"http://127.0.0.1:{port}/ocg/v1"
                    os.environ["OCG_API_KEY"] = "sk-test"
                    os.environ["MEMORY_DIR"] = tmp
                    os.environ["MEMORY_ENABLED"] = "1"
                    os.environ["OCG_TOOLS_ENABLED"] = "0"
                    os.environ["SESSION_CONTINUITY_MINUTES"] = "15"
                    reset_memory_store()
                    OCGClient.reset_session()

                    store = LocalMemoryStore(memory_dir=tmp)
                    store.log_turn("prev-sess", "回去喝口水", "吃的啥呀")

                    # Fresh session starts cleanly yet inherits the recent turn from 15m window
                    reply = await OCGClient.chat("你刚才怎么不问我吃了啥", session_key="new-sess")
                    self.assertEqual(reply, "我刚才明明问了！")
                    self.assertEqual(len(seen_messages), 1)
                    roles_contents = [(m["role"], m["content"]) for m in seen_messages[0][1:]]
                    self.assertEqual(
                        roles_contents,
                        [
                            ("user", "回去喝口水"),
                            ("assistant", "吃的啥呀"),
                            ("user", "你刚才怎么不问我吃了啥"),
                        ],
                    )

                    # Distill only sees the NEW turn, NOT the seeded previous-session turn
                    await OCGClient.distill_session("new-sess")
                    self.assertEqual(len(distill_transcripts), 1)
                    self.assertIn("你刚才怎么不问我吃了啥", distill_transcripts[0])
                    self.assertNotIn("回去喝口水", distill_transcripts[0])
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


if __name__ == "__main__":
    unittest.main()
