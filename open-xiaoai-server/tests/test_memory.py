"""Unit tests for Hermes/Alma 4-layer local memory & session distillation."""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest

from aiohttp import web

from tests._helpers import isolated_ocg_env
from core.services.llm.memory import LocalMemoryStore
from core.services.llm.ocg import OCGClient


class MemorySystemTest(unittest.TestCase):
    def test_hot_memory_crud_cap_and_cjk_fts5_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalMemoryStore(memory_dir=tmp, max_hot_chars=450)
            self.assertEqual(store.add_fact("不吃香菜，喜欢清淡粤菜")["status"], "added")
            self.assertEqual(store.add_fact("不吃香菜，喜欢清淡粤菜")["status"], "already_exists")
            self.assertTrue(store.replace_fact("清淡粤菜", "不吃香菜，最近偏好白切鸡")["ok"])
            self.assertIn("白切鸡", store.read_hot_memory())
            self.assertFalse(store.add_fact("很长的测试文本" * 80)["ok"])
            self.assertTrue(store.remove_fact("白切鸡")["ok"])
            self.assertEqual(store.read_hot_memory(), "")

            store.log_turn("s1", "我想买一把静电容机械键盘", "HHKB 手感不错。")
            store.log_turn("s1", "下周三要去上海出差两天", "记下了。")
            t0 = time.monotonic()
            res = store.recall("机械键盘", limit=3)
            self.assertLess((time.monotonic() - t0) * 1000, 50.0)
            self.assertEqual(len(res["past_conversations"]), 1)
            self.assertEqual(len(store.recall("出差", limit=3)["past_conversations"]), 1)

    def test_alma_open_loops_idioculture_and_ambient_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalMemoryStore(memory_dir=tmp)
            ref = datetime(2026, 12, 14, 10, 0, tzinfo=timezone(timedelta(hours=8)))

            # Open loops lifecycle: add -> active -> mentioned auto-closes -> expired pruned
            self.assertTrue(store.add_open_loop("龟背竹新盆", "周三前到货", window_days=5, now=ref)["ok"])
            self.assertEqual(len(store.get_active_open_loops(today="2026-12-16")), 1)
            self.assertEqual(store.mark_loops_mentioned_in_reply("对了，龟背竹新盆到了吗？"), 1)
            self.assertEqual(store.get_active_open_loops(today="2026-12-16"), [])
            store.add_open_loop("旧快递", "早该到了", window_days=2, window_start="2026-12-01")
            self.assertEqual(store.get_active_open_loops(today="2026-12-14"), [])

            # Idioculture
            self.assertTrue(store.add_idioculture("聊他擅长的领域时轻松接茬，不要科普")["ok"])
            self.assertIn("轻松接茬", store.read_idioculture())

            # Ambient high-humidity observation: once per day dedupe
            obs1 = store.get_ambient_observations({"humidity_pct": 85.0}, today="2026-12-14", consume=True)
            self.assertEqual(len(obs1), 1)
            self.assertIn("85%", obs1[0])
            self.assertEqual(
                store.get_ambient_observations({"humidity_pct": 85.0}, today="2026-12-14", consume=True), []
            )

            # Plant watering >= 14d suppressed when memory notes 换盆/暂不浇水
            conn = sqlite3.connect(str(Path(tmp) / "calendar_cache.db"))
            conn.execute("CREATE TABLE events (uid TEXT, raw_ics TEXT)")
            conn.executemany(
                "INSERT INTO events VALUES (?, ?)",
                [
                    ("u1", "BEGIN:VEVENT\nDTSTART:20261125T120000\nSUMMARY:龟背竹 浇水\nEND:VEVENT"),
                    ("u2", "BEGIN:VEVENT\nDTSTART:20261126T120000\nSUMMARY:花烛 浇水\nEND:VEVENT"),
                ],
            )
            conn.commit()
            conn.close()
            store.add_fact("龟背竹准备换盆，换盆前暂不浇水")
            obs_plant = store.get_ambient_observations({"humidity_pct": 60.0}, today="2026-12-14", consume=True)
            self.assertEqual(len(obs_plant), 1)
            self.assertIn("花烛", obs_plant[0])

    def test_frozen_snapshot_preserves_cache_and_distills_all_layers(self):
        async def _run():
            seen_sys: list[str] = []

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
                                            '{"add": ["下周五要去深圳看海"], '
                                            '"open_loops_add": [{"topic": "换新键盘", "detail": "周末试轴", "window_days": 5}], '
                                            '"idioculture_add": ["喜欢互相打趣嘴硬"]}'
                                        ),
                                    }
                                }
                            ]
                        }
                    )
                seen_sys.append(sys_msg)
                return web.json_response({"choices": [{"message": {"role": "assistant", "content": "好呀。"}}]})

            async with isolated_ocg_env(
                [("POST", "/ocg/v1/chat/completions", handle_chat)], MEMORY_ENABLED="1"
            ) as (_, tmp):
                store = LocalMemoryStore(memory_dir=tmp)
                store.add_fact("喜欢喝温热的乌龙茶")

                await OCGClient.chat("下周五想去深圳看海，顺便周末试新键盘", session_key="sess-a")
                store.add_fact("中途新增的记忆")
                await OCGClient.chat("顺便吃顿海鲜", session_key="sess-a")

                # Frozen snapshot preserves prompt cache mid-session
                self.assertIn("乌龙茶", seen_sys[0])
                self.assertIn('visible_to_user="false"', seen_sys[0])
                self.assertNotIn("中途新增的记忆", seen_sys[1])

                # Post-session distillation writes facts + open_loops + idioculture
                applied = await OCGClient.distill_session("sess-a")
                self.assertEqual(applied, 3)

                # Fresh session sees mid-session + all distilled layers
                await OCGClient.chat("嗨", session_key="sess-b")
                for kw in ("中途新增的记忆", "下周五要去深圳看海", "换新键盘", "喜欢互相打趣嘴硬"):
                    self.assertIn(kw, seen_sys[2])

        asyncio.run(_run())

    def test_cross_session_continuity_without_redestilling_seeded_turns(self):
        async def _run():
            seen_msgs: list[list[dict]] = []
            distill_inputs: list[str] = []

            async def handle_chat(request: web.Request) -> web.Response:
                body = await request.json()
                if "整理器" in body["messages"][0]["content"]:
                    distill_inputs.append(body["messages"][1]["content"])
                    return web.json_response({"choices": [{"message": {"role": "assistant", "content": "{}"}}]})
                seen_msgs.append(body["messages"])
                return web.json_response({"choices": [{"message": {"role": "assistant", "content": "我刚才问了！"}}]})

            async with isolated_ocg_env(
                [("POST", "/ocg/v1/chat/completions", handle_chat)],
                MEMORY_ENABLED="1",
                SESSION_CONTINUITY_MINUTES="15",
            ) as (_, tmp):
                store = LocalMemoryStore(memory_dir=tmp)
                ref = datetime(2026, 12, 14, 0, 25, tzinfo=timezone(timedelta(hours=8)))
                store.log_turn("old", "半小时前的话", "旧回复", ts="2026-12-13 23:50")
                store.log_turn("prev", "回去喝口水", "吃的啥呀", ts="2026-12-14 00:21")
                self.assertEqual(len(store.get_recent_turns(within_minutes=15, limit=4, now=ref)), 1)

                # Seed a live turn within the current 15m window
                store.log_turn("prev-live", "刚才去倒水了", "倒了冰水吗")
                await OCGClient.chat("你刚才怎么不问我", session_key="new-sess")
                roles_contents = [(m["role"], m["content"]) for m in seen_msgs[0][1:]]
                self.assertEqual(roles_contents[:2], [("user", "刚才去倒水了"), ("assistant", "倒了冰水吗")])
                self.assertEqual(roles_contents[2][0], "user")
                self.assertRegex(roles_contents[2][1], r"^\[\d{2}:\d{2}\] 你刚才怎么不问我$")

                await OCGClient.distill_session("new-sess")
                self.assertIn("你刚才怎么不问我", distill_inputs[0])
                self.assertNotIn("刚才去倒水了", distill_inputs[0])

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
