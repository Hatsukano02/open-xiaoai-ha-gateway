"""Unit tests for L0 router, L1 prefilter, farewell exit, and HA session routing."""

import asyncio
import time
import unittest
from unittest import mock

import tests._helpers  # noqa: F401 - ensures project root on sys.path

from core.ha import HAManager, _is_invalid_agent_error, looks_like_home_intent
from core.ha_conversation import should_end_after_reply
from core.services.l0_router import match_l0_command
from core.utils.config import ConfigManager

INVALID_AGENT_BODY = (
    '{"message":"Message format incorrect: invalid agent ID for '
    "dictionary value @ data['agent_id']\"}"
)


class RoutingAndFarewellTest(unittest.TestCase):
    def test_l0_router_and_home_intent_prefilter(self):
        self.assertEqual(match_l0_command("停一下").kind, "pause")
        self.assertEqual(match_l0_command("闭嘴！").kind, "pause")
        self.assertEqual(match_l0_command("继续播放").kind, "resume")
        self.assertEqual(match_l0_command("声音大一点").kind, "volume_up")
        self.assertEqual(match_l0_command("小点声").kind, "volume_down")
        self.assertEqual(match_l0_command("静音").kind, "mute")
        for phrase, expected in (("音量调到45", 45), ("声音调到五十", 50), ("把音量调到三十五", 35), ("音量调到一百", 100), ("声音调到零", 0)):
            cmd = match_l0_command(phrase)
            self.assertEqual((cmd.kind, cmd.value), ("volume_set", expected), phrase)

        # Smart home & chat must not be hijacked by L0
        for text in ("打开客厅灯", "把空调声音调小一点", "现在屋里多少度", "今天北京天气怎么样"):
            self.assertIsNone(match_l0_command(text), text)

        # Smart L1 prefilter
        for home_q in ("打开客厅灯", "把卧室工作灯色温调到最低", "客厅温度多少", "空调调到26度"):
            self.assertTrue(looks_like_home_intent(home_q), home_q)
        for chat_q in ("刚才吃了一点锌镁片助眠", "今天好累呀", "明天上午有什么会", "广州明天会下雨吗"):
            self.assertFalse(looks_like_home_intent(chat_q), chat_q)

    def test_explicit_farewell_silent_exit_guards(self):
        for phrase in ("算了不聊了我先去睡了", "把卧室灯关了吧，晚安", "晚安啦", "拜拜", "先这样吧", "没事了", "明天聊"):
            self.assertTrue(should_end_after_reply(phrase), phrase)
        for phrase in ("昨晚我睡了五个小时好困", "我睡不着呀", "你昨晚怎么没跟我说晚安", "我现在还不睡了", "行吧我睡了，对了明天早上有会吗", ""):
            self.assertFalse(should_end_after_reply(phrase), phrase)


class HASessionStateTest(unittest.TestCase):
    def setUp(self):
        self._saved = {
            k: getattr(HAManager, k)
            for k in (
                "_enabled", "_initialized", "_token", "_agent_id", "_default_agent_id",
                "_session_key", "_conversation_id", "_conversation_idle_seconds",
                "_conversation_agents", "_prefer_local_intents", "_l2_mode",
                "_fallback_to_ocg", "last_error_kind",
            )
        }
        self._saved["_conversation_ids"] = dict(HAManager._conversation_ids)
        self._saved["_invalid_agent_ids"] = set(HAManager._invalid_agent_ids)

        HAManager._enabled = True
        HAManager._initialized = True
        HAManager._token = "test-token"
        HAManager._conversation_id = ""
        HAManager._conversation_idle_seconds = 600.0
        HAManager._conversation_agents = ["conversation.default", "conversation.routed"]
        HAManager._prefer_local_intents = False
        HAManager._l2_mode = "ha_agent"
        HAManager._fallback_to_ocg = False
        HAManager._conversation_ids = {}
        HAManager._invalid_agent_ids = set()
        HAManager.last_error_kind = None
        HAManager._default_agent_id = HAManager._agent_id = HAManager._session_key = "conversation.default"

    def tearDown(self):
        for k, v in self._saved.items():
            setattr(HAManager, k, v)

    def test_conversation_id_persistence_expiry_and_reload_routing(self):
        # New wakeup resets routed agent back to default without dropping saved conversation_id
        HAManager.set_agent_id("conversation.routed")
        HAManager._remember_conversation_id("conversation.routed", "cid-1")
        HAManager.reset_session()
        self.assertEqual(HAManager.get_session_key(), "conversation.default")
        self.assertEqual(HAManager._resolve_conversation_id("conversation.routed"), "cid-1")

        # Idle timeout expires stale conversation_id
        HAManager._conversation_idle_seconds = 10.0
        HAManager._conversation_ids["conversation.default"] = ("cid-old", time.monotonic() - 60)
        self.assertEqual(HAManager._resolve_conversation_id("conversation.default"), "")

        # Config reload mid-session keeps active routed agent
        HAManager.set_agent_id("conversation.routed")
        HAManager.reload_from_config()
        self.assertEqual(HAManager.get_session_key(), "conversation.routed")
        self.assertEqual(HAManager._default_agent_id, ConfigManager.instance().get_app_config("ha.agent_id", ""))

    def test_invalid_agent_fallback_stale_retry_and_error_classification(self):
        self.assertTrue(_is_invalid_agent_error(400, INVALID_AGENT_BODY))
        self.assertFalse(_is_invalid_agent_error(500, INVALID_AGENT_BODY))

        # 1. Invalid routed agent falls back to default and caches invalid ID
        HAManager.set_agent_id("conversation.gone")
        calls: list[str] = []

        async def fallback_req(text, agent_id, conversation_id):
            calls.append(agent_id)
            if agent_id == "conversation.gone":
                return 400, INVALID_AGENT_BODY
            return 200, {"response": {"speech": {"plain": {"speech": "好的"}}}, "conversation_id": "cid-2", "continue_conversation": True}

        with mock.patch.object(HAManager, "_request_conversation", new=fallback_req):
            reply, cont = asyncio.run(HAManager.process("开灯"))
        self.assertEqual((reply, cont, calls), ("好的", True, ["conversation.gone", "conversation.default"]))
        self.assertIn("conversation.gone", HAManager._invalid_agent_ids)

        # 2. Stale conversation_id is retried cleanly with empty conversation_id
        HAManager._remember_conversation_id("conversation.default", "cid-stale")
        seen_cids: list[str] = []

        async def stale_req(text, agent_id, conversation_id):
            seen_cids.append(conversation_id)
            if conversation_id == "cid-stale":
                return 400, "Conversation not found"
            return 200, {"response": {"speech": {"plain": {"speech": "好的"}}}, "conversation_id": "cid-new"}

        with mock.patch.object(HAManager, "_request_conversation", new=stale_req):
            reply, _ = asyncio.run(HAManager.process("你好"))
        self.assertEqual((reply, seen_cids), ("好的", ["cid-stale", ""]))

        # 3. Error kinds distinguish no_speech vs request_failed
        async def no_speech(text, agent_id, conversation_id):
            return 200, {"response": {}, "conversation_id": "cid-3"}

        async def boom(text, agent_id, conversation_id):
            return 500, "boom"

        with mock.patch.object(HAManager, "_request_conversation", new=no_speech):
            self.assertIsNone(asyncio.run(HAManager.process("你好"))[0])
            self.assertEqual(HAManager.last_error_kind, "no_speech")
        with mock.patch.object(HAManager, "_request_conversation", new=boom):
            self.assertIsNone(asyncio.run(HAManager.process("你好"))[0])
            self.assertEqual(HAManager.last_error_kind, "request_failed")


if __name__ == "__main__":
    unittest.main()
